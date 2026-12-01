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

/// Whether `make_listed_into` checks the lock-free 2-way thread-local L1 cache
/// before taking a `SharedViewPool` shard read lock (`VICTORY_LIST_VIEWS_L1=0`
/// disables).
pub(crate) fn list_views_l1() -> bool {
    crate::toggled!("VICTORY_LIST_VIEWS_L1")
}

/// Generic 2-way set-associative thread-local L1 cache (1024 sets × 2 ways =
/// 2048 entries) holding `Arc<E>` directly so hits are 100% lock-free even when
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
    ways: [L1Slot<E>; 2],
    /// Index (`0` or `1`) of the most recently used way; the other way is evicted.
    mru: u8,
}

impl<E> L1Set<E> {
    fn empty() -> Self {
        Self {
            ways: [L1Slot::empty(), L1Slot::empty()],
            mru: 0,
        }
    }
}

pub(crate) struct ThreadViewL1<E = SharedEntry> {
    epoch: u64,
    sets: Box<[L1Set<E>]>,
}

impl<E> ThreadViewL1<E> {
    /// 1024 sets × 2 ways = 2048 entries per recording thread (~192 KiB).
    pub(crate) const SETS: usize = 1024;

    pub(crate) fn new() -> Self {
        let mut sets = Vec::with_capacity(Self::SETS);
        for _ in 0..Self::SETS {
            sets.push(L1Set::empty());
        }
        Self {
            epoch: 0,
            sets: sets.into_boxed_slice(),
        }
    }

    #[inline]
    pub(crate) fn set_index(key: ListViewKey) -> usize {
        let mixed = key.0[1].wrapping_mul(0x9E37_79B1) ^ key.0[2].rotate_left(13);
        (mixed as usize) & (Self::SETS - 1)
    }

    #[inline]
    fn sync_epoch(&mut self) {
        let cur = L1_EPOCH.load(Ordering::Acquire);
        if self.epoch != cur {
            for set in self.sets.iter_mut() {
                set.ways[0].clear();
                set.ways[1].clear();
                set.mru = 0;
            }
            self.epoch = cur;
        }
    }

    /// Lock-free 2-way lookup validated by `is_valid(entry)`.
    #[inline]
    pub(crate) fn lookup_with(
        &mut self,
        key: ListViewKey,
        recording: u64,
        is_valid: impl Fn(&E) -> bool,
    ) -> Option<(&Arc<E>, Listed)> {
        self.sync_epoch();
        let set = &mut self.sets[Self::set_index(key)];
        let matched = if set.ways[0].key == key && set.ways[0].entry.is_some() {
            Some(0usize)
        } else if set.ways[1].key == key && set.ways[1].entry.is_some() {
            Some(1usize)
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
        set.mru = matched as u8;
        let listed = set.ways[matched].listed;
        Some((set.ways[matched].entry.as_ref().expect("checked Some above"), listed))
    }

    /// Inserts or updates `key` in the 2-way set, replacing the LRU way on miss.
    #[inline]
    pub(crate) fn insert_entry(
        &mut self,
        key: ListViewKey,
        recording: u64,
        entry: Arc<E>,
        listed: Listed,
    ) {
        self.sync_epoch();
        let set = &mut self.sets[Self::set_index(key)];
        let target_way = if set.ways[0].key == key {
            0
        } else if set.ways[1].key == key {
            1
        } else if set.ways[0].entry.is_none() {
            0
        } else if set.ways[1].entry.is_none() {
            1
        } else {
            usize::from(set.mru ^ 1)
        };
        let slot = &mut set.ways[target_way];
        slot.key = key;
        slot.entry = Some(entry);
        slot.recording = recording;
        slot.listed = listed;
        set.mru = target_way as u8;
    }

    #[inline]
    pub(crate) fn note_listed(&mut self, recording: u64, key: ListViewKey, listed: Listed) {
        let set = &mut self.sets[Self::set_index(key)];
        for slot in &mut set.ways {
            if slot.key == key && slot.recording == recording {
                slot.listed = listed;
                return;
            }
        }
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
