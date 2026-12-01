use super::*;
use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::{Arc, OnceLock, RwLock};
use std::sync::atomic::{AtomicU64, Ordering};

/// What is known of a record a list's tables hold, in that recording of the
/// list ([`HostHeap::make_listed`]).
#[derive(Clone, Copy)]
pub(crate) struct Listed {
    pub(crate) kind: Option<victory_shader::native::ResourceType>,
    pub(crate) texture: bool,
    /// Read at this epoch of the list ([`crate::host::HostList::epoch`]) with
    /// this depth target tested: up to date; and whether it is that target's.
    pub(crate) ready: (u64, usize, bool),
    /// The title's slot last noted for it, and whether the draw read it.
    pub(crate) tabled: Option<(u32, bool)>,
}

pub(super) struct ListView {
    /// Last recording id that touched this entry (for lazy reset of `ready`/`tabled`).
    pub(super) recording: u64,
    pub(super) view: View,
    /// Its descriptor's slot in [`ListViews`]; its raw twin's is the next.
    pub(super) at: u32,
    pub(super) twin: bool,
    pub(super) stride_word: u32,
    pub(super) tag_info: [u32; 2],
    pub(super) kept: Kept,
    pub(super) listed: Listed,
}

/// The descriptors a thread made for command lists, partitioned into persistent
/// buffer and texture caches in a non-shader-visible CPU descriptor heap.
///
/// The title's culling and lighting dispatches each bind a table of their own
/// that differs in one constant buffer, and the same thirty views beside it:
/// each was found, checked, made and brought up to date anew for every
/// dispatch and across all ~208 command lists per frame. Keeping descriptors
/// across recordings until the underlying buffer/texture generation changes
/// avoids repeated `CreateShaderResourceView` driver calls while releasing
/// texture `kept` references immediately on eviction or `sweep()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ListViewKey(pub(super) [u32; 3]);

impl std::hash::Hash for ListViewKey {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let lo = u64::from(self.0[0]) | (u64::from(self.0[1]) << 32);
        let hi = u64::from(self.0[2]).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        state.write_u64(lo ^ hi);
    }
}

/// `[hits, misses, buf_gen_flushes, tex_gen_flushes, buf_cap_flushes, tex_cap_flushes]`
/// since the last stats line.
pub(super) static LIST_VIEW_STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Logs and resets `ListViews` / `SharedViewPool` cache hit/miss/flush stats per frame.
pub(crate) fn list_views_stats_line(frames: f64) {
    if !list_views() {
        return;
    }
    let [hits, misses, bgen, tgen, bcap, tcap] =
        [0, 1, 2, 3, 4, 5].map(|i| LIST_VIEW_STATS[i].swap(0, Ordering::Relaxed));
    let twins_copied = TWINS_COPIED.swap(0, Ordering::Relaxed);
    let total = hits + misses;
    if total == 0 && twins_copied == 0 {
        return;
    }
    let pct = if total > 0 {
        100.0 * hits as f64 / total as f64
    } else {
        0.0
    };
    tracing::info!(
        "ListViews cache per frame (persist={}, shared={}): {:.0} hits, {:.0} misses ({pct:.1}% hit rate), {:.1} buffer flushes ({:.1} gen, {:.1} cap), {:.1} texture flushes ({:.1} gen, {:.1} cap), {:.0} raw twins copied",
        u8::from(list_views_persist()),
        u8::from(shared_list_views()),
        hits as f64 / frames,
        misses as f64 / frames,
        (bgen + bcap) as f64 / frames,
        bgen as f64 / frames,
        bcap as f64 / frames,
        (tgen + tcap) as f64 / frames,
        tgen as f64 / frames,
        tcap as f64 / frames,
        twins_copied as f64 / frames,
    );
}

// ============================================================================
// Cross-thread 16-shard SharedViewPool (Phase 8)
// ============================================================================

/// Write-once non-shader-visible CPU descriptor heap chunk owned by a shard of
/// [`SharedViewPool`]. Each `(main, twin)` pair slot is written exactly once
/// before publication and stays immutable until the chunk is retired and every
/// in-flight [`TableBatch`] pinning it drops (`Arc::strong_count == 1`).
pub(super) struct SharedHeap {
    _heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
}

// SAFETY: non-shader-visible D3D12 descriptor heaps are free-threaded; each
// slot pair is exclusively reserved under the shard lock, written once before
// publication, and never overwritten while any `Arc<SharedHeap>` clone exists.
unsafe impl Send for SharedHeap {}
// SAFETY: as above.
unsafe impl Sync for SharedHeap {}

impl SharedHeap {
    fn new(capacity_pairs: u32) -> Option<Self> {
        let host = host()?;
        // SAFETY: plain non-shader-visible CPU descriptor heap creation.
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: capacity_pairs * 2,
                    ..Default::default()
                })
                .ok()?;
            let step = host
                .device
                .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                as usize;
            let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            Some(Self {
                _heap: heap,
                start,
                step,
            })
        }
    }

    #[inline]
    pub(super) fn slot(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.start + index as usize * self.step,
        }
    }
}

/// Generic shard partition managing write-once `Arc<H>` chunks with generation
/// invalidation and lock-free-safe spare recycling (`Arc::strong_count == 1`).
pub(super) struct SharedPartition<H, E> {
    pub(super) generation: u64,
    pub(super) heap: Option<Arc<H>>,
    pub(super) spare: Vec<Arc<H>>,
    pub(super) next_pair: u32,
    pub(super) capacity_pairs: u32,
    pub(super) map: HashMap<ListViewKey, E, BuildHasherDefault<crate::host::AddressHash>>,
}

impl<H, E> SharedPartition<H, E> {
    const MAX_SPARES: usize = 2;

    pub(super) fn new(generation: u64, capacity_pairs: u32) -> Self {
        Self {
            generation,
            heap: None,
            spare: Vec::new(),
            next_pair: 0,
            capacity_pairs,
            map: Default::default(),
        }
    }

    fn retire_active(&mut self) {
        self.map.clear();
        self.next_pair = 0;
        if let Some(old) = self.heap.take() {
            if self.spare.len() < Self::MAX_SPARES {
                self.spare.push(old);
            } else if let Some(pos) = self.spare.iter().position(|h| Arc::strong_count(h) > 1) {
                // Keep reusable unpinned spares over still-pinned ones if full.
                if Arc::strong_count(&old) == 1 {
                    self.spare[pos] = old;
                }
            }
        }
    }

    /// Invalidates all entries if `current_gen` advanced. Returns `true` if flushed.
    pub(super) fn sync_gen(&mut self, current_gen: u64) -> bool {
        if self.generation == current_gen {
            return false;
        }
        let had_entries = !self.map.is_empty() || self.heap.is_some();
        self.retire_active();
        self.generation = current_gen;
        had_entries
    }

    /// Looks up `key` if `current_gen` matches and an active heap exists.
    #[inline]
    pub(super) fn get(&self, current_gen: u64, key: &ListViewKey) -> Option<(&Arc<H>, &E)> {
        if self.generation != current_gen {
            return None;
        }
        let heap = self.heap.as_ref()?;
        let entry = self.map.get(key)?;
        Some((heap, entry))
    }

    /// Reserves an exclusive `(heap, pair_index)` slot pair for writing outside
    /// the shard lock. Returns `(heap, pair_index, gen_flushed, cap_flushed)`.
    pub(super) fn reserve<F>(
        &mut self,
        current_gen: u64,
        make_heap: F,
    ) -> Option<(Arc<H>, u32, bool, bool)>
    where
        F: FnOnce(u32) -> Option<H>,
    {
        let gen_flushed = self.sync_gen(current_gen);
        let mut cap_flushed = false;
        if self.heap.is_none() || self.next_pair >= self.capacity_pairs {
            if self.heap.is_some() {
                cap_flushed = true;
                self.retire_active();
            }
            let fresh = if let Some(pos) = self.spare.iter().position(|h| Arc::strong_count(h) == 1)
            {
                self.spare.swap_remove(pos)
            } else {
                Arc::new(make_heap(self.capacity_pairs)?)
            };
            self.heap = Some(fresh);
            self.next_pair = 0;
        }
        let pair = self.next_pair;
        self.next_pair += 1;
        let heap = Arc::clone(self.heap.as_ref()?);
        Some((heap, pair, gen_flushed, cap_flushed))
    }

    /// Publishes an entry built into `(expected_heap, pair)` if neither the
    /// generation nor active heap changed while unlocked.
    pub(super) fn publish(
        &mut self,
        expected_gen: u64,
        expected_heap: &Arc<H>,
        key: ListViewKey,
        entry: E,
    ) -> bool {
        if self.generation != expected_gen
            || !self
                .heap
                .as_ref()
                .is_some_and(|h| Arc::ptr_eq(h, expected_heap))
        {
            return false;
        }
        self.map.entry(key).or_insert(entry);
        true
    }
}

pub(super) struct SharedEntry {
    pub(super) view: View,
    pub(super) at: u32,
    pub(super) twin: bool,
    pub(super) stride_word: u32,
    pub(super) tag_info: [u32; 2],
    pub(super) kept: Kept,
    pub(super) kind: Option<victory_shader::native::ResourceType>,
    pub(super) texture: bool,
}

pub(super) struct SharedHit {
    pub(super) heap: Arc<SharedHeap>,
    pub(super) at: u32,
    pub(super) twin: bool,
    pub(super) stride_word: u32,
    pub(super) tag_info: [u32; 2],
    pub(super) kept: Kept,
    pub(super) listed: Listed,
    pub(super) view: Option<View>,
}

struct ShardInner {
    buffers: SharedPartition<SharedHeap, SharedEntry>,
    textures: SharedPartition<SharedHeap, SharedEntry>,
}

#[repr(align(64))]
struct SharedShard(RwLock<ShardInner>);

/// Global 16-shard cross-thread descriptor cache shared across all THIN
/// recording threads (`VICTORY_SHARED_LIST_VIEWS=1`, default on when
/// `VICTORY_LIST_VIEWS_PERSIST=1`).
///
/// 16 shards × (4,096 buffer pairs + 4,096 texture pairs) = 65,536 buffer pairs
/// + 65,536 texture pairs (262,144 CPU-only descriptors = ~8 MiB RAM total,
/// matching the previous 8-thread per-thread footprint while giving 8× higher
/// effective capacity and eliminating cross-thread duplicate `Create*View` calls).
pub(super) struct SharedViewPool {
    shards: [SharedShard; Self::SHARDS],
}

impl SharedViewPool {
    pub(super) const SHARDS: usize = 16;
    pub(super) const SHARD_BUFFER_PAIRS: u32 = 4096;
    pub(super) const SHARD_TEXTURE_PAIRS: u32 = 4096;

    #[inline]
    pub(super) fn shard_index(key: ListViewKey) -> usize {
        let mixed = key.0[1] ^ key.0[2].rotate_left(13);
        (mixed as usize) & (Self::SHARDS - 1)
    }

    fn new() -> Self {
        let bgen = crate::shadow::buffer_views_gen();
        let tgen = crate::resource::host_views_gen();
        let shards = std::array::from_fn(|_| {
            SharedShard(RwLock::new(ShardInner {
                buffers: SharedPartition::new(bgen, Self::SHARD_BUFFER_PAIRS),
                textures: SharedPartition::new(tgen, Self::SHARD_TEXTURE_PAIRS),
            }))
        });
        Self { shards }
    }

    pub(super) fn global() -> &'static Self {
        static POOL: OnceLock<SharedViewPool> = OnceLock::new();
        POOL.get_or_init(Self::new)
    }

    /// Looks up `key` across the shared pool or builds its descriptor outside
    /// the shard lock and publishes it for all recording threads to reuse.
    pub(super) fn get_or_make(
        &self,
        key: ListViewKey,
        cached_listed: Option<Listed>,
        need_view: impl FnOnce(Listed) -> bool,
    ) -> Option<SharedHit> {
        let shard = &self.shards[Self::shard_index(key)].0;
        let bgen = crate::shadow::buffer_views_gen();
        let tgen = crate::resource::host_views_gen();

        // Fast path: read-locked lookup (zero contention on hits).
        {
            let guard = shard.read().unwrap_or_else(|e| e.into_inner());
            if let Some((heap, entry)) = guard
                .buffers
                .get(bgen, &key)
                .or_else(|| guard.textures.get(tgen, &key))
            {
                LIST_VIEW_STATS[0].fetch_add(1, Ordering::Relaxed);
                let listed = cached_listed.unwrap_or(Listed {
                    kind: entry.kind,
                    texture: entry.texture,
                    ready: (0, 0, false),
                    tabled: None,
                });
                let view = need_view(listed).then(|| entry.view.clone());
                return Some(SharedHit {
                    heap: Arc::clone(heap),
                    at: entry.at,
                    twin: entry.twin,
                    stride_word: entry.stride_word,
                    tag_info: entry.tag_info,
                    kept: entry.kept.clone(),
                    listed,
                    view,
                });
            }
        }

        // Slow path: resolve view outside shard lock.
        let view = super::view_at(key.0[1], key.0[2])?;
        // (A constant buffer's bytes are copied for each draw.)
        if matches!(view, View::Constant(..)) {
            return None;
        }
        let is_tex = is_texture_view(&view);
        let cur_gen = if is_tex { tgen } else { bgen };

        // Step 1 (short write lock): double-check for concurrent insert, else
        // reserve an exclusive write-once `(heap, pair)` slot.
        let (heap, pair) = {
            let mut guard = shard.write().unwrap_or_else(|e| e.into_inner());
            let part = if is_tex {
                &mut guard.textures
            } else {
                &mut guard.buffers
            };
            if let Some((heap, entry)) = part.get(cur_gen, &key) {
                LIST_VIEW_STATS[0].fetch_add(1, Ordering::Relaxed);
                let listed = cached_listed.unwrap_or(Listed {
                    kind: entry.kind,
                    texture: entry.texture,
                    ready: (0, 0, false),
                    tabled: None,
                });
                let view = need_view(listed).then(|| entry.view.clone());
                return Some(SharedHit {
                    heap: Arc::clone(heap),
                    at: entry.at,
                    twin: entry.twin,
                    stride_word: entry.stride_word,
                    tag_info: entry.tag_info,
                    kept: entry.kept.clone(),
                    listed,
                    view,
                });
            }
            let (heap, pair, gen_flushed, cap_flushed) =
                part.reserve(cur_gen, SharedHeap::new)?;
            if gen_flushed {
                LIST_VIEW_STATS[if is_tex { 3 } else { 2 }].fetch_add(1, Ordering::Relaxed);
            }
            if cap_flushed {
                LIST_VIEW_STATS[if is_tex { 5 } else { 4 }].fetch_add(1, Ordering::Relaxed);
            }
            (heap, pair)
        };

        // Step 2 (unlocked): create the D3D12 descriptor + raw twin directly
        // into our exclusively reserved slot pair (`cpu_src = true`).
        LIST_VIEW_STATS[1].fetch_add(1, Ordering::Relaxed);
        let at = pair * 2;
        let twin = twinned(&view);
        let slot_main = heap.slot(at);
        let slot_twin = heap.slot(at + 1);
        let kept = make_twinned_cpu(&view, slot_main, twin.then_some(slot_twin))?;
        let stride_word = view_stride_word(&view);
        let tag_info = view_tag_info(&view);
        let kind = crate::draw::view_kind(&view);
        let listed = cached_listed.unwrap_or(Listed {
            kind,
            texture: is_tex,
            ready: (0, 0, false),
            tabled: None,
        });
        let ret_view = need_view(listed).then(|| view.clone());
        let ret_kept = kept.clone();

        // Step 3 (short write lock): publish into the shard map so all other
        // recording threads hit immediately.
        {
            let mut guard = shard.write().unwrap_or_else(|e| e.into_inner());
            let part = if is_tex {
                &mut guard.textures
            } else {
                &mut guard.buffers
            };
            part.publish(
                cur_gen,
                &heap,
                key,
                SharedEntry {
                    view,
                    at,
                    twin,
                    stride_word,
                    tag_info,
                    kept,
                    kind,
                    texture: is_tex,
                },
            );
        }

        Some(SharedHit {
            heap,
            at,
            twin,
            stride_word,
            tag_info,
            kept: ret_kept,
            listed,
            view: ret_view,
        })
    }

    /// Sweeps idle shards when `buffer_views_gen()` or `host_views_gen()` has
    /// advanced so evicted `ID3D12Resource` COM references are released promptly.
    pub(super) fn sweep_if_stale(&self) {
        static LAST_BGEN: AtomicU64 = AtomicU64::new(0);
        static LAST_TGEN: AtomicU64 = AtomicU64::new(0);
        let bgen = crate::shadow::buffer_views_gen();
        let tgen = crate::resource::host_views_gen();
        let b_changed = LAST_BGEN.load(Ordering::Relaxed) != bgen;
        let t_changed = LAST_TGEN.load(Ordering::Relaxed) != tgen;
        if !b_changed && !t_changed {
            return;
        }
        LAST_BGEN.store(bgen, Ordering::Relaxed);
        LAST_TGEN.store(tgen, Ordering::Relaxed);
        for shard in &self.shards {
            let mut guard = shard.0.write().unwrap_or_else(|e| e.into_inner());
            if b_changed && guard.buffers.sync_gen(bgen) {
                LIST_VIEW_STATS[2].fetch_add(1, Ordering::Relaxed);
            }
            if t_changed && guard.textures.sync_gen(tgen) {
                LIST_VIEW_STATS[3].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

/// Releases stale texture/buffer COM references held by idle shards of
/// [`SharedViewPool`] once per frame when view generations advance.
pub(crate) fn sweep_shared_views() {
    if list_views() && list_views_persist() && shared_list_views() {
        SharedViewPool::global().sweep_if_stale();
    }
}

/// Thread-local per-recording `Listed` metadata cache paired with
/// [`SharedViewPool`] so `ready`/`tabled` updates (`note_listed`) stay 100%
/// lock-free.
pub(super) struct ThreadListed {
    pub(super) recording: u64,
    pub(super) entries: HashMap<ListViewKey, Listed, BuildHasherDefault<crate::host::AddressHash>>,
}

impl ThreadListed {
    pub(super) fn new() -> Self {
        Self {
            recording: 0,
            entries: Default::default(),
        }
    }

    #[inline]
    pub(super) fn get(&mut self, recording: u64, key: ListViewKey) -> Option<Listed> {
        if self.recording != recording {
            self.recording = recording;
            self.entries.clear();
            return None;
        }
        self.entries.get(&key).copied()
    }

    #[inline]
    pub(super) fn note(&mut self, recording: u64, key: ListViewKey, listed: Listed) {
        if self.recording != recording {
            self.recording = recording;
            self.entries.clear();
        }
        self.entries.insert(key, listed);
    }
}

thread_local! {
    pub(super) static THREAD_LISTED: std::cell::RefCell<ThreadListed> =
        std::cell::RefCell::new(ThreadListed::new());
}

// ============================================================================
// Legacy per-thread ListViews (fallback when VICTORY_SHARED_LIST_VIEWS=0 or
// VICTORY_LIST_VIEWS_PERSIST=0)
// ============================================================================

pub(super) struct ListViews {
    pub(super) recording: u64,
    pub(super) buffer_gen: u64,
    pub(super) texture_gen: u64,
    pub(super) _heap: ID3D12DescriptorHeap,
    pub(super) step: usize,
    pub(super) start: usize,
    pub(super) buffers: HashMap<ListViewKey, ListView, BuildHasherDefault<crate::host::AddressHash>>,
    pub(super) textures: HashMap<ListViewKey, ListView, BuildHasherDefault<crate::host::AddressHash>>,
}

impl ListViews {
    /// 16,384 slots per partition (8,192 `(main, twin)` pairs for buffers + 8,192 for textures).
    pub(super) const HALF_SLOTS: u32 = 16384;
    pub(super) const SLOTS: u32 = Self::HALF_SLOTS * 2;

    pub(super) fn new() -> Option<ListViews> {
        let host = host()?;
        // SAFETY: plain object creation.
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: Self::SLOTS,
                    ..Default::default()
                })
                .ok()?;
            let step = host
                .device
                .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                as usize;
            let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            Some(ListViews {
                recording: 0,
                buffer_gen: crate::shadow::buffer_views_gen(),
                texture_gen: crate::resource::host_views_gen(),
                _heap: heap,
                step,
                start,
                buffers: Default::default(),
                textures: Default::default(),
            })
        }
    }
}

thread_local! {
    pub(super) static LIST_VIEWS: std::cell::RefCell<Option<ListViews>> = const { std::cell::RefCell::new(None) };
}

/// The view the record `words` names, as this thread made it for `recording`.
#[allow(dead_code)]
pub(crate) fn listed_view(recording: u64, words: [u32; 3]) -> Option<View> {
    if list_views_persist() && shared_list_views() {
        let key = ListViewKey(words);
        let pool = SharedViewPool::global();
        let shard = pool.shards[SharedViewPool::shard_index(key)]
            .0
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let bgen = crate::shadow::buffer_views_gen();
        let tgen = crate::resource::host_views_gen();
        return shard
            .buffers
            .get(bgen, &key)
            .or_else(|| shard.textures.get(tgen, &key))
            .map(|(_, e)| e.view.clone());
    }
    LIST_VIEWS.with(|views| {
        let views = views.borrow();
        let views = views.as_ref()?;
        let key = ListViewKey(words);
        let m = views.buffers.get(&key).or_else(|| views.textures.get(&key))?;
        (m.recording == recording).then(|| m.view.clone())
    })
}

/// Notes what is known of the record `words` in `recording`.
pub(crate) fn note_listed(recording: u64, words: [u32; 3], listed: Listed) {
    if list_views_persist() && shared_list_views() {
        THREAD_LISTED.with(|tl| {
            tl.borrow_mut().note(recording, ListViewKey(words), listed);
        });
        return;
    }
    LIST_VIEWS.with(|views| {
        if let Some(views) = views.borrow_mut().as_mut() {
            let key = ListViewKey(words);
            if let Some(made) = views.buffers.get_mut(&key).or_else(|| views.textures.get_mut(&key))
                && made.recording == recording
            {
                made.listed = listed;
            }
        }
    });
}

/// Whether a list makes a view its tables hold once (`VICTORY_LIST_VIEWS=0`:
/// for every table).
pub(crate) fn list_views() -> bool {
    crate::toggled!("VICTORY_LIST_VIEWS")
}

/// Whether [`ListViews`] persists D3D12 descriptors across command lists until
/// underlying buffer/texture generations change (`VICTORY_LIST_VIEWS_PERSIST=0`:
/// clear on every recording, as before).
pub(crate) fn list_views_persist() -> bool {
    crate::toggled!("VICTORY_LIST_VIEWS_PERSIST")
}

/// Whether persistent list views are shared across all THIN threads via the
/// 16-shard [`SharedViewPool`] (`VICTORY_SHARED_LIST_VIEWS=0`: per-thread
/// [`ListViews`], as before).
pub(crate) fn shared_list_views() -> bool {
    crate::toggled!("VICTORY_SHARED_LIST_VIEWS")
}
