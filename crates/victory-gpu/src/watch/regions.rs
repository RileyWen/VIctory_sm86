//! Lazy reservation-boundary cache for `watch::ask_once` range coalescing.
//!
//! `GetWriteWatch` fails with `ERROR_INVALID_PARAMETER` whenever a coalesced
//! range crosses two distinct `VirtualAlloc` reservations, hits an unwatchable
//! region (such as `MEM_MAPPED` views or non-`MEM_WRITE_WATCH` private memory),
//! or spans a hole. Without persistent caching, `ask_run_all` repeatedly hits
//! the kernel with failing spans and binary-splits them every submission.
//!
//! Phase B1 upgrades this cache from a full-wipe-on-`mapping_gen()` table to:
//! 1. **Range-scoped invalidation** on `title_memory_remapped`,
//!    `title_memory_unmapping`, `title_memory_freed`, `title_memory_allocated`,
//!    and `title_memory_made_real` (preserving stable `MEM_PRIVATE`
//!    reservations across unrelated texture view remaps).
//! 2. **Unwatchable span learning**: singleton `GetWriteWatch` failures mark
//!    their `VirtualQuery` region as `alloc_base == 0` so future `ask_once`
//!    and guarded `writes()` skip wasted failing kernel calls.
//! 3. **Verified contiguous-region wide merging**: successful `GetWriteWatch`
//!    calls mark their contiguous `MEM_PRIVATE + MEM_COMMIT` region as
//!    `verified_watched`, allowing `group_disjoint_pieces_with_regions` to
//!    coalesce pieces across gaps > 16 MiB inside the same verified region.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

use super::PAGE;

/// Whether `ask_once` uses the reservation-boundary cache (`VICTORY_WATCH_REGIONS=0` disables).
pub(super) fn watch_regions_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WATCH_REGIONS").is_none_or(|v| v != "0"))
}

/// Whether `ask_once` coalesces pieces across gaps larger than `AHEAD_GAP`
/// when both pieces lie inside the same verified contiguous `MEM_PRIVATE + MEM_COMMIT`
/// write-watched region (`VICTORY_WATCH_REGION_WIDE=1` opt-in; default `0`
/// because spanning 16–256 MiB gaps inside a 16 GiB reservation sweeps 7x more
/// unrelated CPU-dirty pages and regresses `GetWriteWatch` by +20 ms/frame).
pub(super) fn watch_region_wide_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WATCH_REGION_WIDE").is_some_and(|v| v == "1"))
}

/// Fast lock-free flag indicating whether `REGIONS` currently holds any cached entries.
static HAS_REGIONS: AtomicBool = AtomicBool::new(false);
/// Monotonic invalidation generation for thread-local `note_watched_span` fast-path filtering.
static REGIONS_GEN: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RegionEntry {
    pub(super) end: usize,
    /// `0` marks an unwatchable region (`MEM_MAPPED`, uncommitted, or a
    /// `MEM_PRIVATE` region whose singleton `GetWriteWatch` failed).
    /// Non-zero is `AllocationBase / PAGE` of a `MEM_PRIVATE + MEM_COMMIT` region.
    pub(super) alloc_base: usize,
    /// `true` once a `GetWriteWatch` call succeeded inside this contiguous region.
    pub(super) verified_watched: bool,
}

pub(super) struct RegionCache {
    /// `region_start_page -> RegionEntry` (sorted, strictly disjoint intervals).
    entries: BTreeMap<usize, RegionEntry>,
    /// Hysteresis compaction watermark (initial 2048, scales 2x up to 8192)
    /// so long open-world roaming stays bounded without full-wipe cliffs.
    compact_at: usize,
}

impl RegionCache {
    const INITIAL_COMPACT_AT: usize = 2048;
    const MAX_COMPACT_AT: usize = 8192;

    const fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            compact_at: Self::INITIAL_COMPACT_AT,
        }
    }

    /// Tiered hysteresis compaction: preserves verified `MEM_PRIVATE + MEM_COMMIT`
    /// watched entries while dropping unverified / unwatchable lazy fragments.
    fn compact_lazy_fragments(&mut self) {
        self.entries.retain(|_, e| e.verified_watched && e.alloc_base != 0);
        if self.entries.len() >= Self::MAX_COMPACT_AT {
            self.entries.clear();
            self.compact_at = Self::INITIAL_COMPACT_AT;
        } else {
            self.compact_at = self
                .entries
                .len()
                .saturating_mul(2)
                .clamp(Self::INITIAL_COMPACT_AT, Self::MAX_COMPACT_AT);
        }
    }

    #[inline]
    pub(super) fn lookup(&self, page: usize) -> Option<(usize, RegionEntry)> {
        let (&start, &entry) = self.entries.range(..=page).next_back()?;
        (page >= start && page < entry.end).then_some((start, entry))
    }

    /// Looks up the cached `alloc_base_page` covering `page`, if any.
    #[inline]
    pub(super) fn alloc_base(&self, page: usize) -> Option<usize> {
        self.lookup(page).map(|(_, e)| e.alloc_base)
    }

    /// Returns `true` when `[first_page, last_page_excl)` is known to lie
    /// wholly inside an unwatchable region (`alloc_base == 0`), allowing
    /// `ask_once` / guarded `writes()` to skip a guaranteed-failing kernel call.
    #[inline]
    pub(super) fn is_unwatchable_span(&self, first_page: usize, last_page_excl: usize) -> bool {
        if first_page >= last_page_excl {
            return false;
        }
        self.lookup(first_page)
            .is_some_and(|(_, e)| e.alloc_base == 0 && e.end >= last_page_excl)
    }

    /// Returns `true` iff `page_a` and `page_b` belong to the exact same
    /// contiguous `MEM_PRIVATE + MEM_COMMIT` region that has already succeeded
    /// in `GetWriteWatch` (guarantees no holes or unwatchable views between them).
    #[cfg(test)]
    #[inline]
    pub(super) fn same_verified_region(&self, page_a: usize, page_b: usize) -> bool {
        let Some((start, entry)) = self.lookup(page_a) else {
            return false;
        };
        entry.alloc_base != 0
            && entry.verified_watched
            && page_b >= start
            && page_b < entry.end
    }

    /// Returns `false` if `page_a` and `page_b` are known to belong to
    /// different reservations (or either lies in an unwatchable region),
    /// telling `group_disjoint_pieces_into` to split the group before calling
    /// `GetWriteWatch`.
    #[cfg(test)]
    #[inline]
    pub(super) fn can_merge(&self, page_a: usize, page_b: usize) -> bool {
        let base_a = self.alloc_base(page_a);
        let base_b = self.alloc_base(page_b);
        if base_a == Some(0) || base_b == Some(0) {
            return false;
        }
        match (base_a, base_b) {
            (Some(a), Some(b)) => a == b,
            _ => true,
        }
    }

    pub(super) fn insert(
        &mut self,
        start_page: usize,
        end_page: usize,
        alloc_base: usize,
        verified_watched: bool,
    ) {
        if start_page >= end_page {
            return;
        }
        // Keep the cache bounded during long roaming via tiered hysteresis compaction
        // (preserving verified watched regions instead of full-wiping at a fixed cap).
        if self.entries.len() >= self.compact_at {
            self.compact_lazy_fragments();
        }
        // Remove any overlapping stale intervals before inserting.
        let remove_from = self
            .entries
            .range(..=start_page)
            .next_back()
            .filter(|&(_, e)| e.end > start_page)
            .map(|(&s, _)| s)
            .unwrap_or(start_page);
        let stale: Vec<usize> = self
            .entries
            .range(remove_from..end_page)
            .map(|(&s, _)| s)
            .collect();
        for s in stale {
            self.entries.remove(&s);
        }
        self.entries.insert(
            start_page,
            RegionEntry {
                end: end_page,
                alloc_base,
                verified_watched: verified_watched && alloc_base != 0,
            },
        );
    }

    /// Removes only entries overlapping `[start_page, end_page)`.
    pub(super) fn invalidate_pages(&mut self, start_page: usize, end_page: usize) {
        if start_page >= end_page || self.entries.is_empty() {
            return;
        }
        let remove_from = self
            .entries
            .range(..=start_page)
            .next_back()
            .filter(|&(_, e)| e.end > start_page)
            .map(|(&s, _)| s)
            .unwrap_or(start_page);
        let stale: Vec<usize> = self
            .entries
            .range(remove_from..end_page)
            .map(|(&s, _)| s)
            .collect();
        for s in stale {
            self.entries.remove(&s);
        }
    }

    /// Removes entries overlapping `[start_page, end_page)` or belonging to
    /// `alloc_base_page` (when non-zero).
    pub(super) fn invalidate_alloc(&mut self, alloc_base_page: usize, start_page: usize, end_page: usize) {
        if self.entries.is_empty() {
            return;
        }
        if start_page < end_page {
            self.invalidate_pages(start_page, end_page);
        }
        if alloc_base_page != 0 {
            self.entries.retain(|_, e| e.alloc_base != alloc_base_page);
        }
    }

    pub(super) fn clear(&mut self) {
        self.entries.clear();
        self.compact_at = Self::INITIAL_COMPACT_AT;
    }
}

static REGIONS: RwLock<RegionCache> = RwLock::new(RegionCache::new());

/// Queries Windows `VirtualQuery` for the region containing `page` and returns
/// `(region_start_page, region_end_page, alloc_base_page)` where
/// `alloc_base_page == 0` when the region is not `MEM_PRIVATE` + `MEM_COMMIT`.
fn query_region(page: usize) -> Option<(usize, usize, usize)> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    let addr = page.checked_mul(PAGE)?;
    // SAFETY: zero-initialized plain POD struct passed to `VirtualQuery`.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: valid out pointer and size.
    let n = unsafe { VirtualQuery(addr as *const _, &mut info, size_of_val(&info)) };
    if n == 0 || info.RegionSize == 0 {
        return None;
    }
    let start_addr = info.BaseAddress as usize;
    let end_addr = start_addr.saturating_add(info.RegionSize);
    let start_page = start_addr / PAGE;
    let end_page = end_addr.div_ceil(PAGE);
    if start_page >= end_page {
        return None;
    }
    let alloc_base_page = if info.State == MEM_COMMIT
        && info.Type == MEM_PRIVATE
        && !info.AllocationBase.is_null()
    {
        (info.AllocationBase as usize / PAGE).max(1)
    } else {
        0
    };
    Some((start_page, end_page, alloc_base_page))
}

/// Runs `f` with a read view of the current reservation cache, or `None` when
/// disabled or empty.
pub(super) fn with_regions<R>(f: impl FnOnce(Option<&RegionCache>) -> R) -> R {
    if !watch_regions_on() || !HAS_REGIONS.load(Ordering::Acquire) {
        return f(None);
    }
    let guard = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    if guard.entries.is_empty() {
        return f(None);
    }
    f(Some(&guard))
}

/// Fast check for `writes()` whether `[first_page, last_page_excl)` is already
/// known unwatchable.
#[inline]
pub(super) fn is_unwatchable_span(first_page: usize, last_page_excl: usize) -> bool {
    if !watch_regions_on() || !HAS_REGIONS.load(Ordering::Acquire) {
        return false;
    }
    let guard = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    guard.is_unwatchable_span(first_page, last_page_excl)
}

/// Invalidates cached region entries overlapping `[at, at + len)`.
/// When `len == 0` (whole-allocation `VirtualFree(at, 0, MEM_RELEASE)`), queries
/// the actual allocation extent via `VirtualQuery` before clearing so stable
/// unrelated reservations stay cached instead of forcing every submission to
/// re-learn boundaries via failing `GetWriteWatch` binary splits.
pub(super) fn invalidate_range(at: usize, len: usize) {
    if !HAS_REGIONS.load(Ordering::Acquire) {
        return;
    }
    if len != 0 {
        let start_page = at / PAGE;
        let end_page = at.saturating_add(len).div_ceil(PAGE);
        let mut guard = REGIONS.write().unwrap_or_else(|e| e.into_inner());
        guard.invalidate_pages(start_page, end_page);
        HAS_REGIONS.store(!guard.entries.is_empty(), Ordering::Release);
        REGIONS_GEN.fetch_add(1, Ordering::Release);
        return;
    }
    if at == 0 {
        let mut guard = REGIONS.write().unwrap_or_else(|e| e.into_inner());
        guard.clear();
        HAS_REGIONS.store(false, Ordering::Release);
        REGIONS_GEN.fetch_add(1, Ordering::Release);
        return;
    }
    let end = super::mapping::allocation_end(at, at);
    let alloc_base_page = (at / PAGE).max(1);
    let (start_page, end_page) = if end > at {
        (at / PAGE, end.div_ceil(PAGE))
    } else if let Some((qs, qe, _)) = query_region(at / PAGE) {
        (qs, qe)
    } else {
        (at / PAGE, (at / PAGE).saturating_add(1))
    };
    let mut guard = REGIONS.write().unwrap_or_else(|e| e.into_inner());
    guard.invalidate_alloc(alloc_base_page, start_page, end_page);
    HAS_REGIONS.store(!guard.entries.is_empty(), Ordering::Release);
    REGIONS_GEN.fetch_add(1, Ordering::Release);
}

/// Records the `VirtualQuery` reservation boundaries of a failed multi-piece
/// `GetWriteWatch` call (endpoints + midpoint) so subsequent submissions split
/// before hitting the kernel.
pub(super) fn note_failed_span(first_page: usize, last_page_excl: usize) {
    if !watch_regions_on() || first_page >= last_page_excl {
        return;
    }
    let gen_before = super::mapping::mapping_gen();
    let ch_before = super::mapping::changes();
    let end_probe = last_page_excl - 1;
    let mid_probe = first_page + (last_page_excl - first_page) / 2;
    let q_first = query_region(first_page);
    let q_last = (end_probe != first_page).then(|| query_region(end_probe)).flatten();
    let q_mid = (mid_probe != first_page && mid_probe != end_probe)
        .then(|| query_region(mid_probe))
        .flatten();
    if q_first.is_none() && q_last.is_none() && q_mid.is_none() {
        return;
    }
    let mut guard = REGIONS.write().unwrap_or_else(|e| e.into_inner());
    if super::mapping::mapping_gen() != gen_before || super::mapping::changes() != ch_before {
        return;
    }
    for q in [q_first, q_mid, q_last].into_iter().flatten() {
        // Preserve `verified_watched` if this exact region was already verified.
        let keep_verified = q.2 != 0
            && guard
                .lookup(q.0)
                .is_some_and(|(s, e)| s == q.0 && e.end == q.1 && e.alloc_base == q.2 && e.verified_watched);
        guard.insert(q.0, q.1, q.2, keep_verified);
    }
    HAS_REGIONS.store(!guard.entries.is_empty(), Ordering::Release);
}

/// Marks a singleton span whose `GetWriteWatch` call failed as unwatchable
/// (`alloc_base == 0`) ONLY when the entire span lies inside a single
/// contiguous `VirtualQuery` region (proving that region itself is not
/// `MEM_WRITE_WATCH`). If the span crossed a region boundary, records the
/// boundaries via [`note_failed_span`] instead.
pub(super) fn note_unwatchable_span(first_page: usize, last_page_excl: usize) {
    if !watch_regions_on() || first_page >= last_page_excl {
        return;
    }
    let gen_before = super::mapping::mapping_gen();
    let ch_before = super::mapping::changes();
    if let Some((qs, qe, _)) = query_region(first_page)
        && qs <= first_page
        && qe >= last_page_excl
    {
        let mut guard = REGIONS.write().unwrap_or_else(|e| e.into_inner());
        if super::mapping::mapping_gen() != gen_before || super::mapping::changes() != ch_before {
            return;
        }
        guard.insert(qs, qe, 0, false);
        HAS_REGIONS.store(!guard.entries.is_empty(), Ordering::Release);
    } else {
        note_failed_span(first_page, last_page_excl);
    }
}

/// Learns the contiguous `MEM_PRIVATE + MEM_COMMIT` region of a successful
/// `GetWriteWatch` span (only queries Windows on first sight of the region).
/// Even when `watch_region_wide_on()` is off, recording `alloc_base` lets
/// `can_merge` split distinct reservations up front before hitting the kernel,
/// while keeping `verified_watched = false` so >16 MiB wide merging stays off.
pub(super) fn note_watched_span(first_page: usize, last_page_excl: usize) {
    if !watch_regions_on() || first_page >= last_page_excl {
        return;
    }
    let region_gen = REGIONS_GEN.load(Ordering::Acquire);
    thread_local! {
        // Small ring of recently confirmed `(start_page, end_page)` spans at `region_gen`,
        // avoiding `REGIONS.read()` + BTreeMap lookups on steady-state `GetWriteWatch` hits.
        static WATCHED_TLS: std::cell::Cell<(u64, [(usize, usize); 8], usize)> =
            const { std::cell::Cell::new((0, [(0, 0); 8], 0)) };
    }
    let tls_hit = WATCHED_TLS.with(|cell| {
        let (g, spans, _) = cell.get();
        if g != region_gen {
            return false;
        }
        spans
            .iter()
            .any(|&(s, e)| s < e && first_page >= s && last_page_excl <= e)
    });
    if tls_hit {
        return;
    }
    let record_tls = |s: usize, e: usize| {
        if s >= e {
            return;
        }
        WATCHED_TLS.with(|cell| {
            let (g, mut spans, mut idx) = cell.get();
            if g != region_gen {
                spans = [(0, 0); 8];
                idx = 0;
            }
            spans[idx & 7] = (s, e);
            cell.set((region_gen, spans, idx.wrapping_add(1)));
        });
    };
    let wide_on = watch_region_wide_on();
    let end_probe = last_page_excl - 1;
    if HAS_REGIONS.load(Ordering::Acquire) {
        let guard = REGIONS.read().unwrap_or_else(|e| e.into_inner());
        let ok = |entry: RegionEntry| entry.alloc_base != 0 && (!wide_on || entry.verified_watched);
        let first_hit = guard.lookup(first_page).filter(|&(_, e)| ok(e));
        if let Some((fs, fe)) = first_hit {
            if last_page_excl <= fe.end {
                record_tls(fs, fe.end);
                return;
            }
            if guard.lookup(end_probe).is_some_and(|(_, e)| ok(e)) {
                record_tls(first_page, last_page_excl);
                return;
            }
        }
    }
    let gen_before = super::mapping::mapping_gen();
    let ch_before = super::mapping::changes();
    let q_first = query_region(first_page).filter(|q| q.2 != 0);
    let q_last = if end_probe != first_page
        && q_first.is_none_or(|q| end_probe < q.0 || end_probe >= q.1)
    {
        query_region(end_probe).filter(|q| q.2 != 0)
    } else {
        None
    };
    if q_first.is_none() && q_last.is_none() {
        return;
    }
    let mut guard = REGIONS.write().unwrap_or_else(|e| e.into_inner());
    if super::mapping::mapping_gen() != gen_before || super::mapping::changes() != ch_before {
        return;
    }
    for (s, e, b) in [q_first, q_last].into_iter().flatten() {
        let verified = wide_on
            || guard
                .lookup(s)
                .is_some_and(|(os, oe)| os == s && oe.end == e && oe.alloc_base == b && oe.verified_watched);
        guard.insert(s, e, b, verified);
        record_tls(s, e);
    }
    HAS_REGIONS.store(!guard.entries.is_empty(), Ordering::Release);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::watch::journal::group_disjoint_pieces_with_regions;

    #[test]
    fn phase_k_region_cache_merges_same_reservation_and_splits_distinct() {
        let mut cache = RegionCache::new();
        // Reservation A: pages 100..200 (alloc_base = 100)
        // Reservation B: pages 200..300 (alloc_base = 200)
        // Unwatched view C: pages 310..320 (alloc_base = 0)
        cache.insert(100, 200, 100, false);
        cache.insert(200, 300, 200, false);
        cache.insert(310, 320, 0, false);

        assert!(cache.can_merge(105, 190));
        assert!(!cache.can_merge(190, 205));
        assert!(!cache.can_merge(290, 312));
        assert!(cache.is_unwatchable_span(312, 315));
        assert!(!cache.is_unwatchable_span(105, 110));
        // Unknown pages fall back conservatively to `true` (normal gap merge).
        assert!(cache.can_merge(105, 900));

        let pieces = [
            (100, 110),
            (120, 130), // same reservation A -> merge with 0
            (205, 215), // distinct reservation B within gap -> MUST split
            (225, 235), // same reservation B -> merge with 2
            (312, 315), // unwatched C -> MUST split
        ];
        let mut groups = Vec::new();
        group_disjoint_pieces_with_regions(&pieces, 256, Some(&cache), &mut groups);
        assert_eq!(groups, vec![(0, 2), (2, 4), (4, 5)]);

        // Without cache, all 5 pieces within gap 256 coalesce into 1 group.
        group_disjoint_pieces_with_regions(&pieces, 256, None, &mut groups);
        assert_eq!(groups, vec![(0, 5)]);
    }

    #[test]
    fn phase_b1_region_cache_range_invalidation_and_wide_verified_merge() {
        let mut cache = RegionCache::new();
        // Verified watched region A: pages 1000..4000 (187.5 MiB)
        // Unrelated region B: pages 8000..9000
        cache.insert(1000, 4000, 1000, true);
        cache.insert(8000, 9000, 8000, true);

        // With default `VICTORY_WATCH_REGION_WIDE=0`, pieces separated by > 16 MiB
        // stay split to avoid sweeping unrelated CPU-dirty pages.
        let pieces = [(1010, 1020), (2100, 2110), (8010, 8020)];
        let mut groups = Vec::new();
        group_disjoint_pieces_with_regions(&pieces, 256, Some(&cache), &mut groups);
        assert_eq!(groups, vec![(0, 1), (1, 2), (2, 3)]);

        // Range-scoped invalidation of region B leaves region A intact!
        cache.invalidate_pages(8050, 8100);
        assert_eq!(cache.alloc_base(8010), None);
        assert_eq!(cache.alloc_base(1010), Some(1000));
        assert!(cache.same_verified_region(1010, 2109));
    }

    #[test]
    fn invalidate_alloc_preserves_other_reservations() {
        let mut cache = RegionCache::new();
        // Reservation A with two sub-regions sharing alloc_base=1000.
        cache.insert(1000, 1200, 1000, false);
        cache.insert(1300, 1500, 1000, false);
        // Unrelated reservation B.
        cache.insert(5000, 5500, 5000, false);

        cache.invalidate_alloc(1000, 1000, 1200);
        assert_eq!(cache.alloc_base(1050), None);
        assert_eq!(cache.alloc_base(1350), None);
        assert_eq!(cache.alloc_base(5100), Some(5000));
    }

    #[test]
    fn tiered_hysteresis_compaction_preserves_verified_watched_regions() {
        let mut cache = RegionCache::new();
        cache.compact_at = 8;
        // Two verified watched regions.
        cache.insert(100, 200, 100, true);
        cache.insert(500, 600, 500, true);
        // Unverified / unwatchable fragments push len to compact_at.
        for i in 0..8usize {
            cache.insert(1000 + i * 10, 1005 + i * 10, 0, false);
        }
        // Verified regions must survive while unverified fragments are dropped.
        assert!(cache.same_verified_region(100, 199));
        assert!(cache.same_verified_region(500, 599));
        assert!(cache.entries.len() < 8);
        assert!(cache.compact_at >= RegionCache::INITIAL_COMPACT_AT);
    }
}
