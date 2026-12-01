//! Lazy reservation-boundary cache for `watch::ask_once` range coalescing.
//!
//! `GetWriteWatch` fails with `ERROR_INVALID_PARAMETER` whenever a coalesced
//! range crosses two distinct `VirtualAlloc` reservations (or a non-watched
//! region), forcing `ask_run_all` to recursively binary-split on every
//! submission. This cache learns `(region_start_page, region_end_page) ->
//! alloc_base_page` lazily via `VirtualQuery` **only** when a multi-piece
//! `GetWriteWatch` call fails, and splits future coalescing across distinct
//! `AllocationBase` boundaries.
//!
//! Because it only decides *split* boundaries (never drops any piece), it is
//! 100% sound even across concurrent allocations, and automatically clears
//! whenever `watch::mapping_gen()` advances.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{OnceLock, RwLock};

use super::{PAGE, mapping_gen};

/// Whether `ask_once` avoids merging pieces across cached distinct
/// `VirtualAlloc` reservations (`VICTORY_WATCH_REGIONS=0` disables).
pub(super) fn watch_regions_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WATCH_REGIONS").is_none_or(|v| v != "0"))
}

/// Fast lock-free flag indicating whether `REGIONS` currently holds any cached
/// reservation boundaries (avoids acquiring `RwLock::read` before the first
/// failed split).
static HAS_REGIONS: AtomicBool = AtomicBool::new(false);

pub(super) struct RegionCache {
    generation: u64,
    /// `region_start_page -> (region_end_page, alloc_base_page)` where
    /// `alloc_base_page == 0` marks a non-private / uncommitted / unwatchable
    /// region that should not be coalesced with neighbors.
    entries: BTreeMap<usize, (usize, usize)>,
}

impl RegionCache {
    const fn new() -> Self {
        Self {
            generation: 0,
            entries: BTreeMap::new(),
        }
    }

    /// Looks up the cached `alloc_base_page` covering `page`, if any.
    #[inline]
    pub(super) fn alloc_base(&self, page: usize) -> Option<usize> {
        let (&start, &(end, base)) = self.entries.range(..=page).next_back()?;
        (page >= start && page < end).then_some(base)
    }

    /// Returns `false` if `page_a` and `page_b` are known to belong to
    /// different reservations (or either lies in an unwatchable region),
    /// telling `group_disjoint_pieces_into` to split the group before calling
    /// `GetWriteWatch`.
    #[inline]
    pub(super) fn can_merge(&self, page_a: usize, page_b: usize) -> bool {
        let Some(base_a) = self.alloc_base(page_a) else {
            return true;
        };
        let Some(base_b) = self.alloc_base(page_b) else {
            return true;
        };
        base_a != 0 && base_a == base_b
    }

    pub(super) fn insert(&mut self, start_page: usize, end_page: usize, alloc_base_page: usize) {
        if start_page >= end_page {
            return;
        }
        // Keep the cache bounded if a title fragments its address space.
        if self.entries.len() >= 4096 {
            self.entries.clear();
        }
        // Remove any overlapping stale intervals before inserting.
        let remove_from = self
            .entries
            .range(..=start_page)
            .next_back()
            .filter(|&(_, &(end, _))| end > start_page)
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
        self.entries.insert(start_page, (end_page, alloc_base_page));
    }

    fn sync_gen(&mut self, cur_gen: u64) {
        if self.generation != cur_gen {
            self.entries.clear();
            self.generation = cur_gen;
        }
    }
}

static REGIONS: RwLock<RegionCache> = RwLock::new(RegionCache::new());

/// Queries Windows `VirtualQuery` for the region containing `page` and returns
/// `(region_start_page, region_end_page, alloc_base_page)` where
/// `alloc_base_page == 0` when the region is not `MEM_PRIVATE` + `MEM_COMMIT`
/// (e.g. `MEM_MAPPED` views or `MEM_FREE` holes cannot be `GetWriteWatch`ed).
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
/// disabled, empty, or stale relative to `mapping_gen()`.
pub(super) fn with_regions<R>(f: impl FnOnce(Option<&RegionCache>) -> R) -> R {
    if !watch_regions_on() || !HAS_REGIONS.load(Ordering::Acquire) {
        return f(None);
    }
    let cur_gen = mapping_gen();
    let guard = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    if guard.generation != cur_gen || guard.entries.is_empty() {
        return f(None);
    }
    f(Some(&guard))
}

/// Records the `VirtualQuery` reservation boundaries of the endpoints of a
/// failed multi-piece `GetWriteWatch` call so subsequent submissions split
/// before hitting the kernel.
pub(super) fn note_failed_span(first_page: usize, last_page_excl: usize) {
    if !watch_regions_on() || first_page >= last_page_excl {
        return;
    }
    let end_probe = last_page_excl - 1;
    let q_first = query_region(first_page);
    let q_last = if end_probe != first_page {
        query_region(end_probe)
    } else {
        None
    };
    if q_first.is_none() && q_last.is_none() {
        return;
    }
    let cur_gen = mapping_gen();
    let mut guard = REGIONS.write().unwrap_or_else(|e| e.into_inner());
    guard.sync_gen(cur_gen);
    if let Some((s, e, b)) = q_first {
        guard.insert(s, e, b);
    }
    if let Some((s, e, b)) = q_last {
        guard.insert(s, e, b);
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
        cache.insert(100, 200, 100);
        cache.insert(200, 300, 200);
        cache.insert(310, 320, 0);

        assert!(cache.can_merge(105, 190));
        assert!(!cache.can_merge(190, 205));
        assert!(!cache.can_merge(290, 312));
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
    fn phase_k_region_cache_clears_on_gen_bump() {
        let mut cache = RegionCache::new();
        cache.sync_gen(1);
        cache.insert(10, 20, 10);
        assert_eq!(cache.alloc_base(15), Some(10));
        cache.sync_gen(2);
        assert_eq!(cache.alloc_base(15), None);
    }
}
