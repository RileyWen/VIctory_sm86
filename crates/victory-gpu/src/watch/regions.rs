//! Authoritative + lazy reservation-boundary table for `watch::ask_once` range coalescing.
//!
//! `GetWriteWatch` fails with `ERROR_INVALID_PARAMETER` whenever a coalesced
//! range crosses two distinct `VirtualAlloc` reservations, hits an unwatchable
//! region (such as `MEM_MAPPED` views, placeholders, uncommitted pages, or
//! non-`MEM_WRITE_WATCH` private memory), or spans a hole.
//!
//! Reservation-first tracking populates this flat, L1-resident sorted interval
//! table proactively on `XMemVirtualAlloc` (`title_memory_reserved` /
//! `title_memory_committed`) and `upload::reserve` (`note_upload_watched`),
//! while retaining lazy `VirtualQuery` fallback for untracked memory:
//! 1. **Flat sorted interval table (`Vec<(usize, RegionEntry)>`)** enabling
//!    O(P + R) two-pointer filtering and grouping in `ask_once` with interval
//!    coalescing and range-splitting invalidation.
//! 2. **Zero-write-lock placeholder remaps**: `title_memory_remapped` /
//!    `title_memory_unmapping` inside a known placeholder reservation skips
//!    taking `REGIONS.write()` and avoids thrashing `REGIONS_GEN`.
//! 3. **Hole detection**: decommitted / uncommitted gaps inside a reservation
//!    are tracked as `alloc_base == 0` intervals so `group_disjoint_pieces_with_regions`
//!    splits cleanly before hitting the kernel.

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
    /// `0` marks an unwatchable region (`MEM_MAPPED`, placeholder, uncommitted,
    /// or a `MEM_PRIVATE` region whose singleton `GetWriteWatch` failed).
    /// Non-zero is `AllocationBase / PAGE` of a committed `MEM_PRIVATE` region.
    pub(super) alloc_base: usize,
    /// `true` once a `GetWriteWatch` call succeeded inside this contiguous region.
    pub(super) verified_watched: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Reservation {
    start: usize,
    end: usize,
    watched: bool,
}

pub(super) struct RegionCache {
    /// Sorted, strictly disjoint intervals `(start_page, RegionEntry)` with
    /// adjacent identical `(alloc_base, verified_watched)` entries coalesced.
    entries: Vec<(usize, RegionEntry)>,
    /// Authoritative reservations registered at allocation time (`XMemVirtualAlloc`).
    reservations: Vec<Reservation>,
}

impl RegionCache {
    const fn new() -> Self {
        Self {
            entries: Vec::new(),
            reservations: Vec::new(),
        }
    }

    /// Sorted slice of disjoint `(start_page, RegionEntry)` intervals for
    /// O(P + R) two-pointer sweeps.
    #[inline]
    pub(super) fn entries(&self) -> &[(usize, RegionEntry)] {
        &self.entries
    }

    #[inline]
    pub(super) fn lookup(&self, page: usize) -> Option<(usize, RegionEntry)> {
        let idx = self.entries.partition_point(|&(s, _)| s <= page);
        if idx == 0 {
            return None;
        }
        let (start, entry) = self.entries[idx - 1];
        (page >= start && page < entry.end).then_some((start, entry))
    }

    #[inline]
    fn lookup_reservation(&self, page: usize) -> Option<Reservation> {
        let idx = self.reservations.partition_point(|r| r.start <= page);
        if idx == 0 {
            return None;
        }
        let r = self.reservations[idx - 1];
        (page >= r.start && page < r.end).then_some(r)
    }

    /// Looks up the cached `alloc_base_page` covering `page`, if any.
    #[cfg(test)]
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

    /// Returns `true` when `[start_page, end_page)` lies wholly inside an
    /// authoritative unwatched reservation (e.g. a placeholder view arena) and
    /// is already marked `alloc_base == 0`, so view remaps need no write lock.
    #[inline]
    fn is_stable_unwatched_placeholder(&self, start_page: usize, end_page: usize) -> bool {
        if start_page >= end_page {
            return false;
        }
        self.lookup_reservation(start_page)
            .is_some_and(|r| !r.watched && r.end >= end_page)
            && self.is_unwatchable_span(start_page, end_page)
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

    /// Inserts `[start_page, end_page)` while preserving non-overlapping
    /// portions of existing intervals and coalescing identical adjacent runs.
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
        let verified_watched = verified_watched && alloc_base != 0;
        // Fast no-op check when an existing entry already covers this exact state.
        if let Some((_, e)) = self.lookup(start_page)
            && e.end >= end_page
            && e.alloc_base == alloc_base
            && e.verified_watched == verified_watched
        {
            return;
        }
        // Keep the table bounded if a title fragments its address space.
        if self.entries.len() >= 4096 {
            self.entries.clear();
        }

        // Split/trim any entries overlapping `[start_page, end_page)`.
        self.invalidate_pages(start_page, end_page);

        let pos = self.entries.partition_point(|&(s, _)| s < start_page);
        let entry = RegionEntry {
            end: end_page,
            alloc_base,
            verified_watched,
        };

        // Coalesce with left neighbor if touching with identical metadata.
        let merged_left = pos > 0 && {
            let left = &mut self.entries[pos - 1];
            if left.1.end == start_page
                && left.1.alloc_base == alloc_base
                && left.1.verified_watched == verified_watched
            {
                left.1.end = end_page;
                true
            } else {
                false
            }
        };

        let cur = if merged_left {
            pos - 1
        } else {
            self.entries.insert(pos, (start_page, entry));
            pos
        };

        // Coalesce with right neighbor if touching with identical metadata.
        if cur + 1 < self.entries.len() {
            let (rs, re) = self.entries[cur + 1];
            if rs == self.entries[cur].1.end
                && re.alloc_base == alloc_base
                && re.verified_watched == verified_watched
            {
                self.entries[cur].1.end = re.end;
                self.entries.remove(cur + 1);
            }
        }
    }

    /// Trims/splits only the portion overlapping `[start_page, end_page)` so
    /// unrelated committed or reserved regions stay cached.
    pub(super) fn invalidate_pages(&mut self, start_page: usize, end_page: usize) {
        if start_page >= end_page || self.entries.is_empty() {
            return;
        }
        let first_idx = {
            let p = self.entries.partition_point(|&(s, _)| s <= start_page);
            if p > 0 && self.entries[p - 1].1.end > start_page {
                p - 1
            } else {
                p
            }
        };
        if first_idx >= self.entries.len() || self.entries[first_idx].0 >= end_page {
            return;
        }
        // Single-entry interior split fast path (e.g., decommitting a slice in a big reservation).
        let (fs, fe) = self.entries[first_idx];
        if fs < start_page && fe.end > end_page {
            self.entries[first_idx].1.end = start_page;
            self.entries.insert(first_idx + 1, (end_page, fe));
            return;
        }

        let mut del_start = first_idx;
        if fs < start_page {
            // Left overlap: shrink end to `start_page`.
            self.entries[first_idx].1.end = start_page;
            del_start += 1;
        }

        let mut del_end = del_start;
        while del_end < self.entries.len() && self.entries[del_end].0 < end_page {
            if self.entries[del_end].1.end > end_page {
                // Right overlap: advance start to `end_page`.
                self.entries[del_end].0 = end_page;
                break;
            }
            del_end += 1;
        }

        if del_start < del_end {
            self.entries.drain(del_start..del_end);
        }
    }

    /// Removes entries overlapping `[start_page, end_page)` or belonging to
    /// `alloc_base_page` (when non-zero).
    pub(super) fn invalidate_alloc(&mut self, alloc_base_page: usize, start_page: usize, end_page: usize) {
        if start_page < end_page {
            self.invalidate_pages(start_page, end_page);
        }
        if alloc_base_page != 0 && !self.entries.is_empty() {
            self.entries.retain(|&(_, e)| e.alloc_base != alloc_base_page);
        }
    }

    /// Registers an authoritative reservation `[start_page, end_page)`.
    pub(super) fn note_reservation(&mut self, start_page: usize, end_page: usize, watched: bool, committed: bool) {
        if start_page >= end_page {
            return;
        }
        if self.reservations.len() >= 4096 {
            self.reservations.clear();
        }
        // Remove any stale overlapping reservations.
        self.reservations
            .retain(|r| r.end <= start_page || r.start >= end_page);
        let pos = self.reservations.partition_point(|r| r.start < start_page);
        self.reservations.insert(
            pos,
            Reservation {
                start: start_page,
                end: end_page,
                watched,
            },
        );
        if watched && committed {
            self.insert(start_page, end_page, start_page.max(1), false);
        } else {
            // Placeholders, non-write-watch reservations, and uncommitted pages
            // are unwatchable until committed.
            self.insert(start_page, end_page, 0, false);
        }
    }

    /// Marks `[start_page, end_page)` committed inside an existing reservation.
    pub(super) fn note_commit(&mut self, start_page: usize, end_page: usize) {
        if start_page >= end_page {
            return;
        }
        if let Some(res) = self.lookup_reservation(start_page)
            && res.end >= end_page
        {
            let alloc_base = if res.watched { res.start.max(1) } else { 0 };
            self.insert(start_page, end_page, alloc_base, false);
        } else {
            self.invalidate_pages(start_page, end_page);
        }
    }

    /// Removes a whole reservation on `MEM_RELEASE`, returning its page span if tracked.
    fn take_reservation(&mut self, start_page: usize) -> Option<Reservation> {
        let idx = self.reservations.binary_search_by_key(&start_page, |r| r.start).ok()?;
        Some(self.reservations.remove(idx))
    }

    pub(super) fn clear(&mut self) {
        self.entries.clear();
        self.reservations.clear();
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

/// Fast check for `writes()` / `ask_range()` whether `[first_page, last_page_excl)`
/// is already known unwatchable.
#[inline]
pub(super) fn is_unwatchable_span(first_page: usize, last_page_excl: usize) -> bool {
    if !watch_regions_on() || !HAS_REGIONS.load(Ordering::Acquire) {
        return false;
    }
    let guard = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    guard.is_unwatchable_span(first_page, last_page_excl)
}

/// Records an authoritative title reservation from `XMemVirtualAlloc` (`base == null`).
/// Only wholly-covered 64 KiB pages are registered as committed watched regions.
pub(super) fn note_title_reservation(at: usize, len: usize, watched: bool, committed: bool) {
    if !watch_regions_on() || at == 0 || len == 0 {
        return;
    }
    let end = at.saturating_add(len);
    let (start_page, end_page) = if watched && committed {
        (at.div_ceil(PAGE), end / PAGE)
    } else {
        (at / PAGE, end.div_ceil(PAGE))
    };
    if start_page >= end_page {
        return;
    }
    let mut guard = REGIONS.write().unwrap_or_else(|e| e.into_inner());
    guard.note_reservation(start_page, end_page, watched, committed);
    HAS_REGIONS.store(!guard.entries.is_empty(), Ordering::Release);
    REGIONS_GEN.fetch_add(1, Ordering::Release);
}

/// Records a commit of `[at, at + len)` inside an existing `XMemVirtualAlloc` reservation.
pub(super) fn note_title_commit(at: usize, len: usize) {
    if !watch_regions_on() || at == 0 || len == 0 {
        return;
    }
    let end = at.saturating_add(len);
    let start_page = at.div_ceil(PAGE);
    let end_page = end / PAGE;
    if start_page >= end_page {
        // Sub-64K commit: conservatively invalidate overlapping pages so lazy probing decides.
        invalidate_range(at, len);
        return;
    }
    let mut guard = REGIONS.write().unwrap_or_else(|e| e.into_inner());
    guard.note_commit(start_page, end_page);
    HAS_REGIONS.store(!guard.entries.is_empty(), Ordering::Release);
    REGIONS_GEN.fetch_add(1, Ordering::Release);
}

/// Records a committed `MEM_WRITE_WATCH` span allocated by `upload::reserve`
/// (`from_early`, `from_pool`, or direct `allocate_in_window`).
pub(crate) fn note_upload_watched(alloc_base: usize, start: usize, len: usize) {
    if !watch_regions_on() || alloc_base == 0 || start == 0 || len == 0 {
        return;
    }
    let start_page = start.div_ceil(PAGE);
    let end_page = start.saturating_add(len) / PAGE;
    if start_page >= end_page {
        return;
    }
    let alloc_base_page = (alloc_base / PAGE).max(1);
    let mut guard = REGIONS.write().unwrap_or_else(|e| e.into_inner());
    guard.insert(start_page, end_page, alloc_base_page, false);
    HAS_REGIONS.store(!guard.entries.is_empty(), Ordering::Release);
    REGIONS_GEN.fetch_add(1, Ordering::Release);
}

/// Invalidates cached region entries overlapping `[at, at + len)` on view
/// remap/unmap or untyped allocation. Skips taking `REGIONS.write()` when the
/// range already lies inside an authoritative unwatched placeholder reservation.
pub(super) fn invalidate_range(at: usize, len: usize) {
    if !HAS_REGIONS.load(Ordering::Acquire) {
        return;
    }
    if len != 0 {
        let start_page = at / PAGE;
        let end_page = at.saturating_add(len).div_ceil(PAGE);
        {
            let guard = REGIONS.read().unwrap_or_else(|e| e.into_inner());
            if guard.is_stable_unwatched_placeholder(start_page, end_page) {
                return;
            }
        }
        let mut guard = REGIONS.write().unwrap_or_else(|e| e.into_inner());
        if guard.is_stable_unwatched_placeholder(start_page, end_page) {
            return;
        }
        guard.invalidate_pages(start_page, end_page);
        HAS_REGIONS.store(!guard.entries.is_empty(), Ordering::Release);
        REGIONS_GEN.fetch_add(1, Ordering::Release);
        return;
    }
    invalidate_freed(at, 0);
}

/// Updates the reservation table when title memory is decommitted (`len > 0`)
/// or released (`len == 0`).
pub(super) fn invalidate_freed(at: usize, len: usize) {
    if !HAS_REGIONS.load(Ordering::Acquire) {
        return;
    }
    if len != 0 {
        let start_page = at / PAGE;
        let end_page = at.saturating_add(len).div_ceil(PAGE);
        let mut guard = REGIONS.write().unwrap_or_else(|e| e.into_inner());
        let in_tracked_watched = guard
            .lookup_reservation(start_page)
            .is_some_and(|r| r.watched && r.end >= end_page);
        if in_tracked_watched {
            // Decommitted hole inside a watched reservation: mark unwatchable so
            // `ask_once` splits cleanly around the hole instead of failing GWW.
            guard.insert(start_page, end_page, 0, false);
        } else {
            guard.invalidate_pages(start_page, end_page);
        }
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
    let start_page = at / PAGE;
    let alloc_base_page = start_page.max(1);
    {
        let mut guard = REGIONS.write().unwrap_or_else(|e| e.into_inner());
        if let Some(res) = guard.take_reservation(start_page) {
            guard.invalidate_alloc(alloc_base_page, res.start, res.end);
            HAS_REGIONS.store(!guard.entries.is_empty(), Ordering::Release);
            REGIONS_GEN.fetch_add(1, Ordering::Release);
            return;
        }
    }
    let end = super::mapping::allocation_end(at, at);
    let (s_page, e_page) = if end > at {
        (start_page, end.div_ceil(PAGE))
    } else if let Some((qs, qe, _)) = query_region(start_page) {
        (qs, qe)
    } else {
        (start_page, start_page.saturating_add(1))
    };
    let mut guard = REGIONS.write().unwrap_or_else(|e| e.into_inner());
    guard.invalidate_alloc(alloc_base_page, s_page, e_page);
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
/// `group_disjoint_pieces_with_regions` split distinct reservations up front
/// before hitting the kernel.
pub(super) fn note_watched_span(first_page: usize, last_page_excl: usize) {
    if !watch_regions_on() || first_page >= last_page_excl {
        return;
    }
    let region_gen = REGIONS_GEN.load(Ordering::Acquire);
    thread_local! {
        // Small ring of recently confirmed `(start_page, end_page)` spans at `region_gen`,
        // avoiding `REGIONS.read()` + binary searches on steady-state `GetWriteWatch` hits.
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

        // Range-scoped interval splitting preserves surrounding portions of region B
        // and leaves region A untouched, while breaking verified contiguity across the hole.
        cache.invalidate_pages(8050, 8100);
        assert_eq!(cache.alloc_base(8060), None);
        assert_eq!(cache.alloc_base(8010), Some(8000));
        assert_eq!(cache.alloc_base(8150), Some(8000));
        assert!(!cache.same_verified_region(8010, 8150));
        assert_eq!(cache.alloc_base(1010), Some(1000));
        assert!(cache.same_verified_region(1010, 2109));
    }

    #[test]
    fn reservation_first_tracks_commits_holes_and_coalescing() {
        let mut cache = RegionCache::new();
        // Watched uncommitted reservation [1000..2000), placeholder [3000..4000).
        cache.note_reservation(1000, 2000, true, false);
        cache.note_reservation(3000, 4000, false, false);
        assert!(cache.is_unwatchable_span(1000, 1100));
        assert!(cache.is_stable_unwatched_placeholder(3100, 3200));

        // Commit two touching sub-ranges [1000..1100) and [1100..1200) -> coalesce into one!
        cache.note_commit(1000, 1100);
        cache.note_commit(1100, 1200);
        assert_eq!(cache.lookup(1050), Some((1000, RegionEntry { end: 1200, alloc_base: 1000, verified_watched: false })));
        // Uncommitted tail [1200..2000) stays unwatchable.
        assert!(cache.is_unwatchable_span(1200, 1300));

        // Commit [1300..1400) leaving an uncommitted hole [1200..1300):
        // grouping MUST split pieces across the uncommitted hole!
        cache.note_commit(1300, 1400);
        let pieces = [(1010, 1020), (1150, 1160), (1310, 1320)];
        let mut groups = Vec::new();
        group_disjoint_pieces_with_regions(&pieces, 512, Some(&cache), &mut groups);
        assert_eq!(groups, vec![(0, 2), (2, 3)]);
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
}
