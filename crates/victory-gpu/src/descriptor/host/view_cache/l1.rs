use super::*;
use super::pool::SharedEntry;
use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Monotonic epoch bumped when a global generation flips, periodic idle sweep
/// drops cold COM refs, or spare chunk pressure requires L1 caches to drop old
/// `Arc<SharedEntry>` handles. Individual stale entries are checked lock-free
/// on every lookup without bumping this epoch.
pub(crate) static L1_EPOCH: AtomicU64 = AtomicU64::new(1);

#[inline]
pub(crate) fn bump_l1_epoch() {
    L1_EPOCH.fetch_add(1, Ordering::Release);
}

/// Whether `make_listed_into` checks the lock-free 4-way thread-local L1 cache
/// before taking a `SharedViewPool` shard read lock (`VICTORY_LIST_VIEWS_L1=0`
/// disables).
pub(crate) fn list_views_l1() -> bool {
    crate::toggled!("VICTORY_LIST_VIEWS_L1")
}

/// Generic 4-way set-associative thread-local L1 cache (2048 sets × 4 ways =
/// 8192 entries) holding `Arc<E>` directly so hits are 100% lock-free even when
/// `slot_kept_matches` is false or `wants_view` is true.
pub(crate) struct L1Slot<E> {
    pub(crate) key: ListViewKey,
    pub(crate) entry: Option<Arc<E>>,
    pub(crate) recording: u64,
    pub(crate) listed: Listed,
}

impl<E> L1Slot<E> {
    fn empty() -> Self {
        Self {
            key: ListViewKey([0; 3]),
            entry: None,
            recording: 0,
            listed: Listed {
                kind: None,
                texture: false,
                ready: (0, 0, false),
                tabled: None,
            },
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.entry = None;
        self.key = ListViewKey([0; 3]);
    }
}

struct L1Set<E> {
    ways: [L1Slot<E>; 4],
    /// 3-bit tree-PLRU state:
    /// - bit 0 (`b0`): victim half (`0` => `{0, 1}`, `1` => `{2, 3}`)
    /// - bit 1 (`b1`): victim in `{0, 1}` (`0` => way `0`, `1` => way `1`)
    /// - bit 2 (`b2`): victim in `{2, 3}` (`0` => way `2`, `1` => way `3`)
    plru: u8,
}

impl<E> L1Set<E> {
    fn empty() -> Self {
        Self {
            ways: [
                L1Slot::empty(),
                L1Slot::empty(),
                L1Slot::empty(),
                L1Slot::empty(),
            ],
            plru: 0,
        }
    }

    #[inline]
    fn touch(&mut self, way: usize) {
        self.plru = match way {
            0 => self.plru | 0b011,
            1 => (self.plru & !0b010) | 0b001,
            2 => (self.plru & !0b001) | 0b100,
            _ => self.plru & !0b101,
        };
    }

    #[inline]
    fn victim(&self) -> usize {
        if (self.plru & 0b001) == 0 {
            usize::from((self.plru & 0b010) != 0)
        } else {
            2 + usize::from((self.plru & 0b100) != 0)
        }
    }
}

pub(crate) struct ThreadViewL1<E = SharedEntry> {
    epoch: u64,
    mask: usize,
    sets: Box<[L1Set<E>]>,
}

impl<E> ThreadViewL1<E> {
    /// Default 4096 sets × 4 ways = 16,384 entries per recording thread (~1.5 MiB)
    /// when `VICTORY_VIEW_CACHE_LARGE` is enabled, or 2048 sets × 4 ways = 8,192
    /// entries when `VICTORY_VIEW_CACHE_LARGE=0`.
    pub(crate) const LEGACY_SETS: usize = 2048;
    pub(crate) const LARGE_SETS: usize = 4096;
    pub(crate) const WAYS: usize = 4;

    pub(crate) fn new() -> Self {
        let num_sets = if view_cache_large() {
            Self::LARGE_SETS
        } else {
            Self::LEGACY_SETS
        };
        let mut sets = Vec::with_capacity(num_sets);
        for _ in 0..num_sets {
            sets.push(L1Set::empty());
        }
        Self {
            epoch: 0,
            mask: num_sets - 1,
            sets: sets.into_boxed_slice(),
        }
    }

    #[inline]
    pub(crate) fn set_index_with_mask(key: ListViewKey, mask: usize) -> usize {
        let mixed = key.0[1].wrapping_mul(0x9E37_79B1) ^ key.0[2].rotate_left(13);
        (mixed as usize) & mask
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn set_index(key: ListViewKey) -> usize {
        let mask = if view_cache_large() {
            Self::LARGE_SETS - 1
        } else {
            Self::LEGACY_SETS - 1
        };
        Self::set_index_with_mask(key, mask)
    }

    #[inline]
    fn sync_epoch(&mut self) {
        let cur = L1_EPOCH.load(Ordering::Acquire);
        if self.epoch != cur {
            for set in self.sets.iter_mut() {
                for slot in &mut set.ways {
                    slot.clear();
                }
                set.plru = 0;
            }
            self.epoch = cur;
        }
    }

    /// Lock-free 4-way lookup validated by `is_valid(entry)`.
    #[inline]
    pub(crate) fn lookup_with(
        &mut self,
        key: ListViewKey,
        recording: u64,
        is_valid: impl Fn(&E) -> bool,
    ) -> Option<(&Arc<E>, Listed)> {
        self.sync_epoch();
        let set = &mut self.sets[Self::set_index_with_mask(key, self.mask)];
        let matched = if set.ways[0].key == key && set.ways[0].entry.is_some() {
            Some(0usize)
        } else if set.ways[1].key == key && set.ways[1].entry.is_some() {
            Some(1usize)
        } else if set.ways[2].key == key && set.ways[2].entry.is_some() {
            Some(2usize)
        } else if set.ways[3].key == key && set.ways[3].entry.is_some() {
            Some(3usize)
        } else {
            None
        }?;
        let slot = &mut set.ways[matched];
        if !is_valid(slot.entry.as_ref().expect("checked Some above")) {
            slot.clear();
            return None;
        }
        if slot.recording != recording {
            slot.recording = recording;
            slot.listed.ready = (0, 0, false);
            slot.listed.tabled = None;
        }
        set.touch(matched);
        let listed = set.ways[matched].listed;
        Some((set.ways[matched].entry.as_ref().expect("checked Some above"), listed))
    }

    /// Lock-free 4-way entry lookup without mutating per-recording `Listed`
    /// state (used by `table_entry_in_heap` direct-slot fast paths).
    #[inline]
    pub(crate) fn lookup_entry_only(
        &mut self,
        key: ListViewKey,
        is_valid: impl Fn(&E) -> bool,
    ) -> Option<Arc<E>> {
        self.sync_epoch();
        let set = &mut self.sets[Self::set_index_with_mask(key, self.mask)];
        let matched = if set.ways[0].key == key && set.ways[0].entry.is_some() {
            Some(0usize)
        } else if set.ways[1].key == key && set.ways[1].entry.is_some() {
            Some(1usize)
        } else if set.ways[2].key == key && set.ways[2].entry.is_some() {
            Some(2usize)
        } else if set.ways[3].key == key && set.ways[3].entry.is_some() {
            Some(3usize)
        } else {
            None
        }?;
        if !is_valid(set.ways[matched].entry.as_ref().expect("checked Some above")) {
            set.ways[matched].clear();
            return None;
        }
        let out = set.ways[matched].entry.as_ref().map(Arc::clone);
        set.touch(matched);
        out
    }

    /// Inserts or updates `key` in the 4-way set, replacing an empty way or the
    /// tree-PLRU victim way on miss.
    #[inline]
    pub(crate) fn insert_entry(
        &mut self,
        key: ListViewKey,
        recording: u64,
        entry: Arc<E>,
        listed: Listed,
    ) {
        self.sync_epoch();
        let set = &mut self.sets[Self::set_index_with_mask(key, self.mask)];
        let target_way = if let Some(w) = (0..Self::WAYS).find(|&w| set.ways[w].key == key) {
            w
        } else if let Some(w) = (0..Self::WAYS).find(|&w| set.ways[w].entry.is_none()) {
            w
        } else {
            set.victim()
        };
        let slot = &mut set.ways[target_way];
        slot.key = key;
        slot.entry = Some(entry);
        slot.recording = recording;
        slot.listed = listed;
        set.touch(target_way);
    }

    #[inline]
    pub(crate) fn note_listed(&mut self, recording: u64, key: ListViewKey, listed: Listed) -> bool {
        let set = &mut self.sets[Self::set_index_with_mask(key, self.mask)];
        for slot in &mut set.ways {
            if slot.key == key && slot.recording == recording {
                slot.listed = listed;
                return true;
            }
        }
        false
    }
}

impl ThreadViewL1<SharedEntry> {
    #[inline]
    pub(crate) fn lookup(
        &mut self,
        key: ListViewKey,
        recording: u64,
        bgen: u64,
        tgen: u64,
    ) -> Option<(&Arc<SharedEntry>, Listed)> {
        self.lookup_with(key, recording, |entry| {
            let expected_gen = if entry.texture { tgen } else { bgen };
            entry.generation == expected_gen && !entry.is_stale()
        })
    }
}

thread_local! {
    pub(crate) static THREAD_VIEW_L1: std::cell::RefCell<ThreadViewL1<SharedEntry>> =
        std::cell::RefCell::new(ThreadViewL1::new());
}

/// Thread-local per-recording `Listed` metadata cache paired with
/// [`SharedViewPool`] so `ready`/`tabled` updates (`note_listed`) stay 100%
/// lock-free.
pub(crate) struct ThreadListed {
    pub(crate) recording: u64,
    pub(crate) entries: HashMap<ListViewKey, Listed, BuildHasherDefault<crate::host::AddressHash>>,
}

impl ThreadListed {
    pub(crate) fn new() -> Self {
        Self {
            recording: 0,
            entries: Default::default(),
        }
    }

    #[inline]
    pub(crate) fn get(&mut self, recording: u64, key: ListViewKey) -> Option<Listed> {
        if self.recording != recording {
            self.recording = recording;
            self.entries.clear();
            return None;
        }
        self.entries.get(&key).copied()
    }

    #[inline]
    pub(crate) fn note(&mut self, recording: u64, key: ListViewKey, listed: Listed) {
        if self.recording != recording {
            self.recording = recording;
            self.entries.clear();
        }
        self.entries.insert(key, listed);
    }
}

thread_local! {
    pub(crate) static THREAD_LISTED: std::cell::RefCell<ThreadListed> =
        std::cell::RefCell::new(ThreadListed::new());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn colliding_keys(count: usize) -> Vec<ListViewKey> {
        let target = 0usize;
        let mut out = Vec::with_capacity(count);
        let mut i = 1u32;
        while out.len() < count {
            let k = ListViewKey([1, i, 0]);
            if ThreadViewL1::<u32>::set_index(k) == target {
                out.push(k);
            }
            i += 1;
        }
        out
    }

    fn dummy_listed(tag: u32) -> Listed {
        Listed {
            kind: None,
            texture: false,
            ready: (u64::from(tag), 0, false),
            tabled: None,
        }
    }

    #[test]
    fn phase_k_four_way_plru_holds_four_and_evicts_oldest_way() {
        let mut l1: ThreadViewL1<u32> = ThreadViewL1::new();
        let keys = colliding_keys(6);
        for (idx, &k) in keys[..4].iter().enumerate() {
            l1.insert_entry(k, 1, Arc::new(idx as u32), dummy_listed(idx as u32));
        }
        // All 4 colliding keys coexist in the 4-way set.
        for (idx, &k) in keys[..4].iter().enumerate() {
            let hit = l1.lookup_with(k, 1, |_| true);
            assert_eq!(hit.map(|(e, _)| **e), Some(idx as u32));
        }
        // After looking up 0, 1, 2, 3 in order, tree-PLRU victim is way 0.
        l1.insert_entry(keys[4], 1, Arc::new(4), dummy_listed(4));
        assert!(l1.lookup_with(keys[0], 1, |_| true).is_none());
        assert_eq!(l1.lookup_with(keys[4], 1, |_| true).map(|(e, _)| **e), Some(4));
        assert_eq!(l1.lookup_with(keys[1], 1, |_| true).map(|(e, _)| **e), Some(1));
        assert_eq!(l1.lookup_with(keys[2], 1, |_| true).map(|(e, _)| **e), Some(2));
        assert_eq!(l1.lookup_with(keys[3], 1, |_| true).map(|(e, _)| **e), Some(3));

        // note_listed updates metadata in-place for matching recording.
        let updated = Listed {
            kind: None,
            texture: true,
            ready: (99, 42, true),
            tabled: Some((7, true)),
        };
        l1.note_listed(1, keys[4], updated);
        let (_, got) = l1.lookup_with(keys[4], 1, |_| true).unwrap();
        assert_eq!(got.ready, (99, 42, true));
        assert_eq!(got.tabled, Some((7, true)));

        // Epoch bump clears all 4 ways cleanly.
        bump_l1_epoch();
        for &k in &keys[1..5] {
            assert!(l1.lookup_with(k, 1, |_| true).is_none());
        }
    }
}
