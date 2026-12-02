use super::*;
use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::{Arc, OnceLock, RwLock};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

/// Write-once non-shader-visible CPU descriptor heap chunk owned by a shard of
/// [`SharedViewPool`]. Uses stride 1 when `raw_views() == 0` (NVIDIA) or
/// stride 2 `(main, twin)` when raw twins are enabled.
pub(crate) struct SharedHeap {
    _heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
    slots_per_entry: u32,
}

// SAFETY: non-shader-visible D3D12 descriptor heaps are free-threaded; each
// slot is exclusively reserved via atomic bump allocation, written once before
// publication, and never overwritten while any `Arc<Chunk<SharedHeap>>` exists.
unsafe impl Send for SharedHeap {}
// SAFETY: as above.
unsafe impl Sync for SharedHeap {}

impl SharedHeap {
    fn new(capacity_entries: u32, slots_per_entry: u32) -> Option<Self> {
        let host = host()?;
        let num_descriptors = capacity_entries.checked_mul(slots_per_entry)?;
        // SAFETY: plain non-shader-visible CPU descriptor heap creation.
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: num_descriptors,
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
                slots_per_entry,
            })
        }
    }

    #[inline]
    pub(crate) fn slot(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.start + index as usize * self.step,
        }
    }

    #[inline]
    pub(super) fn slots_per_entry(&self) -> u32 {
        self.slots_per_entry
    }
}

/// Reference-counted write-once chunk with lock-free atomic bump allocation.
/// Allows reserving slots under `shard.read()` (cutting exclusive write locks
/// on cache misses by 50%) while remaining safely recyclable when
/// `Arc::strong_count == 1`.
pub(crate) struct Chunk<H> {
    pub(crate) id: u64,
    pub(crate) heap: H,
    next_slot: AtomicU32,
    capacity: u32,
}

impl<H> Chunk<H> {
    pub(super) fn new(id: u64, heap: H, capacity: u32) -> Self {
        Self {
            id,
            heap,
            next_slot: AtomicU32::new(0),
            capacity,
        }
    }

    /// Lock-free bump reservation of one entry slot in `0..self.capacity`.
    #[inline]
    pub(super) fn try_alloc(&self) -> Option<u32> {
        let mut cur = self.next_slot.load(Ordering::Relaxed);
        loop {
            if cur >= self.capacity {
                return None;
            }
            match self.next_slot.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(cur),
                Err(actual) => cur = actual,
            }
        }
    }

    /// Resets a uniquely owned recycled spare chunk (`Arc::strong_count == 1`).
    fn reset_for_reuse(&mut self, id: u64) {
        self.id = id;
        *self.next_slot.get_mut() = 0;
    }
}

/// Double-buffered (`current` + `previous`) shard partition managing write-once
/// `Arc<Chunk<H>>` chunks with generation invalidation, lock-free read-side
/// slot reservation, and spare recycling (`Arc::strong_count == 1`).
///
/// When `current` fills up, `current` is demoted to `previous` (keeping all its
/// hot entries live in `map`) while only the older `previous` chunk is retired.
/// This eliminates the full-shard-wipe thrashing loop seen in dense forests.
pub(crate) struct SharedPartition<H, E> {
    pub(crate) generation: u64,
    next_chunk_id: u64,
    pub(crate) current: Option<Arc<Chunk<H>>>,
    pub(crate) previous: Option<Arc<Chunk<H>>>,
    pub(crate) spare: Vec<Arc<Chunk<H>>>,
    pub(crate) capacity_entries: u32,
    pub(crate) map: HashMap<ListViewKey, (Arc<Chunk<H>>, E), BuildHasherDefault<crate::host::AddressHash>>,
}

impl<H, E> SharedPartition<H, E> {
    const MAX_SPARES: usize = 3;

    pub(crate) fn new(generation: u64, capacity_entries: u32) -> Self {
        Self {
            generation,
            next_chunk_id: 1,
            current: None,
            previous: None,
            spare: Vec::new(),
            capacity_entries,
            map: Default::default(),
        }
    }

    #[inline]
    fn alloc_chunk_id(&mut self) -> u64 {
        let id = self.next_chunk_id;
        self.next_chunk_id += 1;
        id
    }

    fn push_spare(&mut self, old: Arc<Chunk<H>>) {
        if self.spare.len() < Self::MAX_SPARES {
            self.spare.push(old);
        } else if let Some(pos) = self.spare.iter().position(|h| Arc::strong_count(h) > 1) {
            if Arc::strong_count(&old) == 1 {
                self.spare[pos] = old;
            }
        }
    }

    fn retire_all(&mut self) {
        self.map.clear();
        if let Some(old) = self.previous.take() {
            self.push_spare(old);
        }
        if let Some(old) = self.current.take() {
            self.push_spare(old);
        }
    }

    /// Invalidates all entries if `current_gen` advanced. Returns `true` if flushed.
    pub(crate) fn sync_gen(&mut self, current_gen: u64) -> bool {
        if self.generation == current_gen {
            return false;
        }
        let had_entries = !self.map.is_empty() || self.current.is_some() || self.previous.is_some();
        self.retire_all();
        self.generation = current_gen;
        had_entries
    }

    /// Looks up `key` across both `current` and `previous` chunks if `current_gen` matches.
    #[inline]
    pub(crate) fn get(&self, current_gen: u64, key: &ListViewKey) -> Option<(&Arc<Chunk<H>>, &E)> {
        if self.generation != current_gen {
            return None;
        }
        let (chunk, entry) = self.map.get(key)?;
        Some((chunk, entry))
    }

    /// Fast lock-free slot reservation under `shard.read()`. Succeeds on ~99.9%
    /// of cache misses without acquiring `shard.write()`.
    #[inline]
    pub(crate) fn try_reserve_read(&self, current_gen: u64) -> Option<(Arc<Chunk<H>>, u32)> {
        if self.generation != current_gen {
            return None;
        }
        let chunk = self.current.as_ref()?;
        let slot = chunk.try_alloc()?;
        Some((Arc::clone(chunk), slot))
    }

    /// Slow-path reservation under `shard.write()`: handles generation sync,
    /// double-buffered `current -> previous` rotation (preserving all `current`
    /// hot entries!), and spare chunk recycling.
    ///
    /// Returns `(chunk, slot_index, gen_flushed, cap_rotated, needs_l1_bump)`.
    pub(crate) fn reserve_slow<F>(
        &mut self,
        current_gen: u64,
        make_heap: F,
    ) -> Option<(Arc<Chunk<H>>, u32, bool, bool, bool)>
    where
        F: FnOnce(u32) -> Option<H>,
    {
        let gen_flushed = self.sync_gen(current_gen);
        // Another writer may have already rotated while we waited for the write lock.
        if let Some(chunk) = self.current.as_ref() {
            if let Some(slot) = chunk.try_alloc() {
                return Some((Arc::clone(chunk), slot, gen_flushed, false, false));
            }
        }

        let mut cap_rotated = false;
        let mut needs_l1_bump = false;
        if let Some(filled) = self.current.take() {
            cap_rotated = true;
            let keep_id = filled.id;
            if let Some(older) = self.previous.replace(filled) {
                self.push_spare(older);
            }
            // Drop ONLY entries from the retired `previous` chunk; every entry
            // in the just-filled chunk stays hot in `map`!
            self.map.retain(|_, (chunk, _)| chunk.id == keep_id);
        }

        let fresh = if let Some(pos) = self.spare.iter().position(|h| Arc::strong_count(h) == 1) {
            let mut reused = self.spare.swap_remove(pos);
            let new_id = self.alloc_chunk_id();
            Arc::get_mut(&mut reused)
                .expect("spare chunk has strong_count == 1 under exclusive shard write lock")
                .reset_for_reuse(new_id);
            reused
        } else {
            if !self.spare.is_empty() {
                // Retired chunks are still pinned by L1 caches; prompt an L1
                // sweep so future rotations recycle them instead of allocating.
                needs_l1_bump = true;
            }
            let heap = make_heap(self.capacity_entries)?;
            let new_id = self.alloc_chunk_id();
            Arc::new(Chunk::new(new_id, heap, self.capacity_entries))
        };

        let slot = fresh.try_alloc()?;
        self.current = Some(Arc::clone(&fresh));
        Some((fresh, slot, gen_flushed, cap_rotated, needs_l1_bump))
    }

    /// Convenience wrapper used by unit tests (preserves 4-tuple signature).
    #[cfg(test)]
    pub(crate) fn reserve<F>(
        &mut self,
        current_gen: u64,
        make_heap: F,
    ) -> Option<(Arc<Chunk<H>>, u32, bool, bool)>
    where
        F: FnOnce(u32) -> Option<H>,
    {
        let (chunk, slot, gen_f, cap_f, _) = self.reserve_slow(current_gen, make_heap)?;
        Some((chunk, slot, gen_f, cap_f))
    }

    /// Publishes an entry built into `expected_chunk` if `generation` matches
    /// and `expected_chunk` is still `current` or `previous`.
    pub(crate) fn publish_or_replace(
        &mut self,
        expected_gen: u64,
        expected_chunk: &Arc<Chunk<H>>,
        key: ListViewKey,
        entry: E,
        replace_existing: impl FnOnce(&E) -> bool,
    ) -> bool {
        if self.generation != expected_gen {
            return false;
        }
        let still_live = self
            .current
            .as_ref()
            .is_some_and(|c| Arc::ptr_eq(c, expected_chunk))
            || self
                .previous
                .as_ref()
                .is_some_and(|c| Arc::ptr_eq(c, expected_chunk));
        if !still_live {
            return false;
        }
        match self.map.entry(key) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((Arc::clone(expected_chunk), entry));
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                if replace_existing(&o.get().1) {
                    o.insert((Arc::clone(expected_chunk), entry));
                }
            }
        }
        true
    }

    #[cfg(test)]
    pub(crate) fn publish(
        &mut self,
        expected_gen: u64,
        expected_chunk: &Arc<Chunk<H>>,
        key: ListViewKey,
        entry: E,
    ) -> bool {
        self.publish_or_replace(expected_gen, expected_chunk, key, entry, |_| false)
    }
}

/// Pre-resolved `readable()` metadata stored on [`SharedEntry`] and
/// `FreshTable` so repeat draws across `list.epoch()` bumps avoid
/// `View::clone()`, `descriptor::view()`, `shadow::find()`, and
/// `resource::host_copy()` / `alias_of()` global lookups.
#[derive(Clone, Default)]
pub(crate) enum ReadableInfo {
    #[default]
    None,
    Buffer {
        shadow: Arc<crate::shadow::Shadow>,
        address: u64,
        len: u64,
    },
    TextureSrv {
        resource: usize,
        title_written: bool,
        first_mip: u32,
    },
    TextureUav {
        resource: usize,
    },
}

impl ReadableInfo {
    /// Resolves `readable()` metadata for `view` once at descriptor creation.
    ///
    /// Note: texture alias sources are intentionally NOT cached as raw pointers
    /// here — `readable_fast` re-acquires `resource::alias_of()` (`Held`) at use
    /// time so the aliased source stays alive across `texture::alias()`, and
    /// `title_written` is kept independent so a failed `texture::alias()` still
    /// falls back to `texture::upload_from()`.
    pub(crate) fn resolve(view: &View) -> Self {
        let placed = crate::descriptor::host::placed_texture(view);
        let v = placed.as_ref().unwrap_or(view);
        if let Some((shadow, address, len)) = crate::descriptor::host::buffer_copy(v) {
            return Self::Buffer { shadow, address, len };
        }
        match v {
            View::Shader(resource, desc) => {
                let title_written = crate::resource::host_copy(*resource as crate::object::This)
                    .is_some_and(|t| t.flags() & 0x7 == 0);
                let first_mip = match (&placed, desc) {
                    (Some(_), Some(d)) => crate::resource::first_mip(d),
                    _ => 0,
                };
                Self::TextureSrv {
                    resource: *resource,
                    title_written,
                    first_mip,
                }
            }
            View::Unordered(resource, _, _) => Self::TextureUav {
                resource: *resource,
            },
            _ => Self::None,
        }
    }
}

/// Immutable descriptor entry shared via `Arc<SharedEntry>` across
/// [`SharedViewPool`] shards and per-thread lock-free [`ThreadViewL1`] caches.
pub(crate) struct SharedEntry {
    pub(crate) chunk: Arc<Chunk<SharedHeap>>,
    pub(crate) slot_main: D3D12_CPU_DESCRIPTOR_HANDLE,
    pub(crate) slot_twin: D3D12_CPU_DESCRIPTOR_HANDLE,
    pub(crate) twin: bool,
    pub(crate) stride_word: u32,
    pub(crate) tag_info: [u32; 2],
    pub(crate) kept: Kept,
    pub(crate) kept_raw: usize,
    pub(crate) view: View,
    pub(crate) readable: ReadableInfo,
    pub(crate) stale: Option<Arc<AtomicBool>>,
    /// Per-entry invalidation flag set when a newly registered sub-buffer
    /// overlaps `buf_span`, allowing lock-free L1 eviction without bumping
    /// `BUFFER_VIEWS_GEN` or `L1_EPOCH`.
    pub(crate) entry_stale: AtomicBool,
    /// Title virtual address range `[start, end)` covered by a buffer view
    /// (`(0, 0)` for non-buffer / unaddressed views).
    pub(crate) buf_span: (u64, u64),
    pub(crate) last_frame: AtomicU64,
    pub(crate) generation: u64,
    pub(crate) kind: Option<victory_shader::native::ResourceType>,
    pub(crate) texture: bool,
}

impl SharedEntry {
    #[inline]
    pub(crate) fn is_stale(&self) -> bool {
        self.entry_stale.load(Ordering::Acquire)
            || self
                .stale
                .as_ref()
                .is_some_and(|s| s.load(Ordering::Acquire))
    }

    #[inline]
    pub(crate) fn touch_frame(&self, cur_frame: u64) {
        if self.last_frame.load(Ordering::Relaxed) != cur_frame {
            self.last_frame.store(cur_frame, Ordering::Relaxed);
        }
    }
}

struct ShardInner {
    buffers: SharedPartition<SharedHeap, Arc<SharedEntry>>,
    textures: SharedPartition<SharedHeap, Arc<SharedEntry>>,
}

#[repr(align(64))]
struct SharedShard(RwLock<ShardInner>);

/// Global 16-shard cross-thread descriptor cache shared across all THIN
/// recording threads (`VICTORY_SHARED_LIST_VIEWS=1`, default on when
/// `VICTORY_LIST_VIEWS_PERSIST=1`).
///
/// With stride-1 packing on NVIDIA (`raw_views() == 0`) and double-buffered
/// (`current` + `previous`) chunks:
/// 16 shards × 2 chunks × 32,768 buffer entries = 1,048,576 live buffer views
/// and 16 × 2 × 12,288 = 393,216 live texture views (~34 MiB CPU RAM total).
pub(crate) struct SharedViewPool {
    shards: [SharedShard; Self::SHARDS],
    slots_per_entry: u32,
}

impl SharedViewPool {
    pub(crate) const SHARDS: usize = 16;
    pub(crate) const SHARD_BUFFER_PAIRS: u32 = 16384;
    pub(crate) const SHARD_BUFFER_SINGLE: u32 = 32768;
    pub(crate) const SHARD_TEXTURE_PAIRS: u32 = 6144;
    pub(crate) const SHARD_TEXTURE_SINGLE: u32 = 12288;
    /// Expanded capacities under `VICTORY_VIEW_CACHE_LARGE` (default on):
    /// 2x entries per chunk (~68 MiB CPU RAM total) to eliminate cap rotations.
    pub(crate) const SHARD_BUFFER_PAIRS_LARGE: u32 = 32768;
    pub(crate) const SHARD_BUFFER_SINGLE_LARGE: u32 = 65536;
    pub(crate) const SHARD_TEXTURE_PAIRS_LARGE: u32 = 12288;
    pub(crate) const SHARD_TEXTURE_SINGLE_LARGE: u32 = 24576;
    /// Frames a cached texture entry may sit untouched before `sweep_if_stale`
    /// prunes it to release its COM reference for `resource::let_go_idle`.
    const IDLE_TEXTURE_FRAMES: u64 = 120;
    /// Frames a cached buffer entry may sit untouched in L2 before
    /// `sweep_if_stale` prunes it. Tightened to 45 frames so ~5,000/frame
    /// transient `placed_buf` views do not bloat shard HashMaps out of L3.
    const IDLE_BUFFER_FRAMES: u64 = 45;

    #[inline]
    pub(crate) fn shard_index(key: ListViewKey) -> usize {
        let mixed = key.0[1] ^ key.0[2].rotate_left(13);
        (mixed as usize) & (Self::SHARDS - 1)
    }

    fn new() -> Self {
        let bgen = crate::shadow::buffer_views_gen();
        let tgen = crate::resource::host_views_gen();
        let raw_twins = raw_twins_enabled();
        let large = view_cache_large();
        let slots_per_entry = if raw_twins { 2 } else { 1 };
        let buf_cap = match (raw_twins, large) {
            (true, true) => Self::SHARD_BUFFER_PAIRS_LARGE,
            (true, false) => Self::SHARD_BUFFER_PAIRS,
            (false, true) => Self::SHARD_BUFFER_SINGLE_LARGE,
            (false, false) => Self::SHARD_BUFFER_SINGLE,
        };
        let tex_cap = match (raw_twins, large) {
            (true, true) => Self::SHARD_TEXTURE_PAIRS_LARGE,
            (true, false) => Self::SHARD_TEXTURE_PAIRS,
            (false, true) => Self::SHARD_TEXTURE_SINGLE_LARGE,
            (false, false) => Self::SHARD_TEXTURE_SINGLE,
        };
        let shards = std::array::from_fn(|_| {
            SharedShard(RwLock::new(ShardInner {
                buffers: SharedPartition::new(bgen, buf_cap),
                textures: SharedPartition::new(tgen, tex_cap),
            }))
        });
        Self {
            shards,
            slots_per_entry,
        }
    }
}

static GLOBAL_POOL: OnceLock<SharedViewPool> = OnceLock::new();

impl SharedViewPool {
    pub(crate) fn global() -> &'static Self {
        GLOBAL_POOL.get_or_init(Self::new)
    }

    #[inline]
    pub(crate) fn try_global() -> Option<&'static Self> {
        GLOBAL_POOL.get()
    }

    /// Prunes ONLY cached buffer views overlapping `[start, end)` across all
    /// shards and marks each pruned entry's `entry_stale` flag so per-thread
    /// L1 caches drop it lock-free without bumping `BUFFER_VIEWS_GEN` or
    /// `L1_EPOCH`.
    pub(crate) fn invalidate_buffer_range(&self, start: u64, end: u64) {
        if start >= end {
            return;
        }
        for shard in &self.shards {
            let mut guard = shard.0.write().unwrap_or_else(|e| e.into_inner());
            if guard.buffers.map.is_empty() {
                continue;
            }
            guard.buffers.map.retain(|_, (_, e)| {
                let (lo, hi) = e.buf_span;
                let overlaps = (lo == 0 && hi == 0) || (hi > start && lo < end);
                if overlaps {
                    e.entry_stale.store(true, Ordering::Release);
                    false
                } else {
                    true
                }
            });
        }
    }
}

/// Title virtual address span `[start, end)` covered by a buffer view for
/// range-scoped invalidation (`(0, 0)` for non-buffer / unaddressed views).
fn buffer_view_span(view: &View) -> (u64, u64) {
    match view {
        View::Placed(_, resource, desc) if resource[0] == 1 => {
            let addr = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
            let len = (u64::from(resource[4]) | (u64::from(resource[5]) << 32)).max(1);
            (addr, addr.saturating_add(len))
        }
        View::Shader(r, _) | View::Unordered(r, _, _) => {
            match crate::resource::buffer_bytes(*r as crate::object::This) {
                Some((data, len)) => {
                    let addr = data as u64;
                    (addr, addr.saturating_add(len.max(1)))
                }
                None => (0, 0),
            }
        }
        View::Constant(addr, size) => (*addr, addr.saturating_add(u64::from(*size).max(1))),
        _ => (0, 0),
    }
}

impl SharedViewPool {

    #[allow(dead_code)]
    pub(super) fn get_view(&self, key: ListViewKey) -> Option<View> {
        let shard = self.shards[Self::shard_index(key)]
            .0
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let bgen = crate::shadow::buffer_views_gen();
        let tgen = crate::resource::host_views_gen();
        shard
            .buffers
            .get(bgen, &key)
            .filter(|(_, e)| !e.is_stale())
            .or_else(|| shard.textures.get(tgen, &key).filter(|(_, e)| !e.is_stale()))
            .map(|(_, e)| e.view.clone())
    }

    /// Looks up `key` across the shared pool or builds its descriptor outside
    /// the shard lock and publishes it as an `Arc<SharedEntry>` for all
    /// recording threads (and their lock-free L1 caches) to reuse.
    pub(crate) fn get_or_make(&self, key: ListViewKey) -> Option<Arc<SharedEntry>> {
        use windows::core::Interface;
        let shard = &self.shards[Self::shard_index(key)].0;
        let bgen = crate::shadow::buffer_views_gen();
        let tgen = crate::resource::host_views_gen();
        let cur_frame = crate::frame::current();

        // Fast path: read-locked lookup (zero contention on hits).
        {
            let guard = shard.read().unwrap_or_else(|e| e.into_inner());
            let found = guard
                .buffers
                .get(bgen, &key)
                .filter(|(_, e)| !e.is_stale())
                .or_else(|| {
                    guard
                        .textures
                        .get(tgen, &key)
                        .filter(|(_, e)| !e.is_stale())
                });
            if let Some((_, entry)) = found {
                LIST_VIEW_STATS[0].fetch_add(1, Ordering::Relaxed);
                entry.touch_frame(cur_frame);
                return Some(Arc::clone(entry));
            }
        }

        // Slow path: resolve view outside shard lock.
        let view = super::view_at(key.0[1], key.0[2])?;
        // (Constant buffers use the O(1) `constant_from_words` fast path and
        // must never pollute `SharedViewPool` / `ThreadViewL1` with ephemeral
        // per-frame ring-buffer addresses.)
        if matches!(view, View::Constant(..)) {
            return None;
        }
        let is_tex = is_texture_view(&view);
        let cur_gen = if is_tex { tgen } else { bgen };

        // Step 1a: Try lock-free atomic slot reservation under `shard.read()`.
        // Avoids acquiring `shard.write()` on ~99.9% of cache misses!
        let mut reserved = {
            let guard = shard.read().unwrap_or_else(|e| e.into_inner());
            let part = if is_tex { &guard.textures } else { &guard.buffers };
            if let Some((_, entry)) = part.get(cur_gen, &key).filter(|(_, e)| !e.is_stale()) {
                LIST_VIEW_STATS[0].fetch_add(1, Ordering::Relaxed);
                entry.touch_frame(cur_frame);
                return Some(Arc::clone(entry));
            }
            part.try_reserve_read(cur_gen)
        };

        // Step 1b (rare): chunk uninitialized, full, or generation changed ->
        // acquire write lock to sync/rotate/allocate.
        if reserved.is_none() {
            let mut guard = shard.write().unwrap_or_else(|e| e.into_inner());
            let part = if is_tex {
                &mut guard.textures
            } else {
                &mut guard.buffers
            };
            if let Some((_, entry)) = part.get(cur_gen, &key).filter(|(_, e)| !e.is_stale()) {
                LIST_VIEW_STATS[0].fetch_add(1, Ordering::Relaxed);
                entry.touch_frame(cur_frame);
                return Some(Arc::clone(entry));
            }
            let slots_per_entry = self.slots_per_entry;
            let (chunk, slot, gen_flushed, cap_rotated, needs_l1_bump) =
                part.reserve_slow(cur_gen, |cap| SharedHeap::new(cap, slots_per_entry))?;
            if gen_flushed {
                LIST_VIEW_STATS[if is_tex { 3 } else { 2 }].fetch_add(1, Ordering::Relaxed);
                bump_l1_epoch();
            }
            if cap_rotated {
                LIST_VIEW_STATS[if is_tex { 5 } else { 4 }].fetch_add(1, Ordering::Relaxed);
                if needs_l1_bump {
                    bump_l1_epoch();
                }
            }
            reserved = Some((chunk, slot));
        }

        let (chunk, slot_idx) = reserved?;

        // Step 2 (unlocked): create the D3D12 descriptor (plus raw twin ONLY
        // when `raw_views() != 0`) into our exclusively reserved write-once slot.
        LIST_VIEW_STATS[1].fetch_add(1, Ordering::Relaxed);
        let miss_bucket = match (is_tex, matches!(view, View::Placed(..))) {
            (false, true) => 7,
            (false, false) => 8,
            (true, true) => 9,
            (true, false) => 10,
        };
        LIST_VIEW_STATS[miss_bucket].fetch_add(1, Ordering::Relaxed);
        let stride = chunk.heap.slots_per_entry();
        let at = slot_idx * stride;
        let twin = stride == 2 && twinned(&view);
        let slot_main = chunk.heap.slot(at);
        let slot_twin = if twin {
            chunk.heap.slot(at + 1)
        } else {
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0 }
        };
        let (kept, stale) =
            make_twinned_cpu_with_stale(&view, slot_main, twin.then_some(slot_twin))?;
        let kept_raw = kept.as_ref().map_or(0, |r| Interface::as_raw(r) as usize);
        let stride_word = view_stride_word(&view);
        let tag_info = view_tag_info(&view);
        let kind = crate::draw::view_kind(&view);

        let buf_span = if is_tex { (0, 0) } else { buffer_view_span(&view) };
        let readable = ReadableInfo::resolve(&view);
        let entry = Arc::new(SharedEntry {
            chunk: Arc::clone(&chunk),
            slot_main,
            slot_twin,
            twin,
            stride_word,
            tag_info,
            kept,
            kept_raw,
            view,
            readable,
            stale,
            entry_stale: AtomicBool::new(false),
            buf_span,
            last_frame: AtomicU64::new(cur_frame),
            generation: cur_gen,
            kind,
            texture: is_tex,
        });

        // Step 3 (short write lock): publish into the shard map so all other
        // recording threads hit immediately (replacing any stale entry).
        {
            let mut guard = shard.write().unwrap_or_else(|e| e.into_inner());
            let part = if is_tex {
                &mut guard.textures
            } else {
                &mut guard.buffers
            };
            part.publish_or_replace(
                cur_gen,
                &chunk,
                key,
                Arc::clone(&entry),
                |existing| existing.is_stale(),
            );
        }

        Some(entry)
    }

    /// Sweeps idle shards when `buffer_views_gen()` or `host_views_gen()` has
    /// advanced, prunes individual stale entries without flushing live ones,
    /// and periodically releases COM refs of entries untouched for >120/240
    /// frames so `resource::let_go_idle` / `shadow::let_go_idle` can evict them.
    pub(crate) fn sweep_if_stale(&self) {
        static LAST_BGEN: AtomicU64 = AtomicU64::new(0);
        static LAST_TGEN: AtomicU64 = AtomicU64::new(0);
        static LAST_STALE_TEX: AtomicU64 = AtomicU64::new(0);
        static LAST_STALE_BUF: AtomicU64 = AtomicU64::new(0);
        static LAST_IDLE_SWEEP_FRAME: AtomicU64 = AtomicU64::new(0);

        let bgen = crate::shadow::buffer_views_gen();
        let tgen = crate::resource::host_views_gen();
        let stale_tex_ev = crate::resource::stale_texture_events();
        let stale_buf_ev = crate::shadow::stale_buffer_events();
        let cur_frame = crate::frame::current();

        let b_changed = LAST_BGEN.load(Ordering::Relaxed) != bgen;
        let t_changed = LAST_TGEN.load(Ordering::Relaxed) != tgen;
        let stale_tex_changed = LAST_STALE_TEX.load(Ordering::Relaxed) != stale_tex_ev;
        let stale_buf_changed = LAST_STALE_BUF.load(Ordering::Relaxed) != stale_buf_ev;
        let pressured = crate::residency::pressured();
        let idle_due = cur_frame.saturating_sub(LAST_IDLE_SWEEP_FRAME.load(Ordering::Relaxed)) >= 30;

        if !b_changed && !t_changed && !stale_tex_changed && !stale_buf_changed && !idle_due {
            return;
        }
        if b_changed {
            LAST_BGEN.store(bgen, Ordering::Relaxed);
        }
        if t_changed {
            LAST_TGEN.store(tgen, Ordering::Relaxed);
        }
        if stale_tex_changed {
            LAST_STALE_TEX.store(stale_tex_ev, Ordering::Relaxed);
        }
        if stale_buf_changed {
            LAST_STALE_BUF.store(stale_buf_ev, Ordering::Relaxed);
        }
        if idle_due {
            LAST_IDLE_SWEEP_FRAME.store(cur_frame, Ordering::Relaxed);
        }

        // Only bump `L1_EPOCH` on global generation flips, under memory pressure,
        // or when an idle sweep pruned a substantial batch (>= 1024 entries),
        // avoiding periodic full-L1 wipes when only a handful of cold entries age out.
        let mut should_bump_l1 = false;
        let mut total_dropped_idle = 0usize;
        for shard in &self.shards {
            let mut guard = shard.0.write().unwrap_or_else(|e| e.into_inner());
            if b_changed && guard.buffers.sync_gen(bgen) {
                LIST_VIEW_STATS[2].fetch_add(1, Ordering::Relaxed);
                should_bump_l1 = true;
            } else if (stale_buf_changed || idle_due) && !guard.buffers.map.is_empty() {
                guard.buffers.map.retain(|_, (_, e)| {
                    if e.is_stale() {
                        return false;
                    }
                    if idle_due {
                        let used = e.last_frame.load(Ordering::Relaxed);
                        if cur_frame.saturating_sub(used) > Self::IDLE_BUFFER_FRAMES {
                            total_dropped_idle += 1;
                            return false;
                        }
                    }
                    true
                });
            }
            if t_changed && guard.textures.sync_gen(tgen) {
                LIST_VIEW_STATS[3].fetch_add(1, Ordering::Relaxed);
                should_bump_l1 = true;
            } else if (stale_tex_changed || idle_due) && !guard.textures.map.is_empty() {
                guard.textures.map.retain(|_, (_, e)| {
                    if e.is_stale() {
                        return false;
                    }
                    if idle_due {
                        let used = e.last_frame.load(Ordering::Relaxed);
                        if cur_frame.saturating_sub(used) > Self::IDLE_TEXTURE_FRAMES {
                            total_dropped_idle += 1;
                            return false;
                        }
                    }
                    true
                });
            }
        }
        if should_bump_l1
            || (total_dropped_idle > 0 && (pressured || total_dropped_idle >= 2048))
        {
            bump_l1_epoch();
        }
    }
}
