//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). Translated shaders index the heaps directly at the
//! title's descriptor positions, so each host heap keeps the title heap's
//! order: slot `i` is made from what the title wrote at slot `i`, when it
//! writes it (view creation and descriptor copies) and again when a draw
//! reads it through a table and finds the slot changed.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{VIEW_TAG, View, view_at};
use crate::host::host;


/// Logs `what` the first time it happens.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}


mod alloc;
mod sampler_table;
mod spans;
mod texture_queue;
mod view_cache;
mod view_make;
mod view_meta;
#[cfg(test)]
mod tests;

pub(crate) use alloc::{
    TableBatch, dynamic_freed_seq, dynamic_pressure, dynamic_usage_snapshot,
    notify_dynamic_freed, wait_dynamic_freed,
};
use alloc::*;
pub(crate) use sampler_table::{
    DedicatedSamplerHeap, HOST_SAMPLER_HEAP_SIZE, SamplerKey, SamplerTablePool, sampler_key,
};
pub(crate) use spans::{
    FLIPPED, NEW_LATER, PAGE_WRITES, PendingListFlip, SPANS_QUICK, STALE, Spans,
    TABLED_WRITES, flip_now, levels_changed, levels_changed_after, levels_waiting, next_start,
    first_viewed, page_written, read_all, read_short, remapped, seen_since, show_after,
    show_new_later, tabled_reread,
};
use spans::*;
pub(crate) use texture_queue::{
    HOST_TEXTURES_LEFT_OUT, QueueMarks, SERVED, TextureQueue, Told, is_texture_view,
    queue_host_textures,
};
use texture_queue::*;
pub(crate) use view_cache::{
    ListViewMode, Listed, ReadableInfo, invalidate_buffer_range, list_view_mode,
    list_views_stats_line, note_listed, sweep_shared_views,
};
use view_cache::*;
#[cfg(feature = "diagnostics")]
pub(crate) use view_make::pop_causes;
#[cfg(test)]
pub(crate) use view_make::move_raw;
pub(crate) use view_make::{Copied, KEPT_VIEWS, TWINS, placed_texture};
use view_make::*;
#[cfg(feature = "diagnostics")]
pub(crate) use view_meta::{describe_slots, shown_bytes, slot_story};
pub(crate) use view_meta::{
    OBJECT_TEXTURE_SLOTS, PLACED_TEXTURE_SLOTS, REFUSED_VIEWS, VirtualBufSrv, buffer_copy,
    buffer_range, device_removed, near_heaps, raw_view_counts, resolve_raw_cbv,
    resolve_virtual_buf_srv_words, resolve_virtual_buf_srv_words_with_gens, resolve_virtual_cbv,
    view_address,
};
use view_meta::*;

/// Number of persistent whole-buffer Raw SRV slots (`1..=VBUF_SLOTS`) reserved
/// per shader-visible view heap under `VICTORY_VIRTUAL_CBV=1` (slot `0` is a
/// hardware-null Raw SRV).
/// Default persistent whole-buffer Raw SRV slots reserved in the view heap
/// for `VICTORY_VIRTUAL_CBV=1` / `VICTORY_VIRTUAL_BUF_SRV=1` (slot 0 is the
/// hardware-null Raw SRV; `1..=cap` hold live buffers). Falls back to
/// `VBUF_SLOTS_SMALL` on tiny heaps.
const VBUF_SLOTS: u32 = 16_383;
const VBUF_SLOTS_SMALL: u32 = 4_095;

/// Diagnostic counters for `VICTORY_VIRTUAL_CBV=1`:
/// `[0]=direct_writes, [1]=direct_scratch, [2]=miss_writes, [3]=miss_scratch, [4]=vbuf_created, [5]=vbuf_reclaimed`.
pub(crate) static VCBV_STATS: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Diagnostic counters for `VICTORY_VIRTUAL_BUF_SRV=1`:
/// `[0]=direct_virtual, [1]=direct_null, [2]=miss_virtual, [3]=typed_also`.
pub(crate) static VBUF_SRV_STATS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

struct VBufEntry {
    resource: ID3D12Resource,
    shadow: Option<std::sync::Weak<crate::shadow::Shadow>>,
    stale: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    last_frame: u64,
    key: (usize, u32),
}

struct VBufPool {
    base: u32,
    cap: u32,
    by_key: std::collections::HashMap<
        (usize, u32),
        u32,
        std::hash::BuildHasherDefault<crate::host::AddressHash>,
    >,
    entries: Vec<Option<VBufEntry>>,
    free: Vec<u32>,
    /// Quarantined slots `(ready_frame, slot)` whose live `Shadow` was evicted
    /// via idle LRU; held for 8 frames after `v_quick` / `buffer_views_gen`
    /// invalidation before the descriptor slot can be overwritten.
    quarantine: std::collections::VecDeque<(u64, u32)>,
    next: u32,
    last_sweep_frame: u64,
}

impl VBufPool {
    fn new(base: u32, cap: u32) -> Self {
        Self {
            base,
            cap,
            by_key: std::collections::HashMap::with_hasher(
                std::hash::BuildHasherDefault::default(),
            ),
            entries: (0..=cap).map(|_| None).collect(),
            free: Vec::new(),
            quarantine: std::collections::VecDeque::new(),
            next: 1,
            last_sweep_frame: 0,
        }
    }

    fn drain_quarantine(&mut self, frame: u64) {
        while self
            .quarantine
            .front()
            .is_some_and(|&(ready, _)| ready <= frame)
        {
            if let Some((_, slot)) = self.quarantine.pop_front() {
                self.free.push(slot);
            }
        }
    }

    /// Reclaims stale/dropped entries immediately, and when `evict_idle` is true
    /// quarantines idle entries (not referenced for `idle_age` frames) so
    /// `shadow::exact` / `LOOSE` never deadlock on COM refcounts and `VBufPool`
    /// never exhausts its slots.
    /// Returns `true` only if a live `Shadow` was quarantined (caller must clear
    /// `v_quick` and bump `buffer_views_gen`). Dead-only sweeps never trigger a
    /// full-heap `v_quick` invalidation storm.
    fn reclaim(&mut self, heap_id: u64, frame: u64, idle_age: u64, evict_idle: bool, force_lru: bool) -> bool {
        self.drain_quarantine(frame);
        let mut reclaimed = 0u64;
        let mut evicted_live = false;
        let mut idle_candidates: Vec<(u64, u32)> = Vec::new();
        for slot in 1..=self.cap {
            let Some(e) = self.entries[slot as usize].as_ref() else {
                continue;
            };
            let shadow_ref = e.shadow.as_ref().map(|w| w.upgrade());
            let eff_last = match &shadow_ref {
                Some(Some(sh)) => e
                    .last_frame
                    .max(sh.vbuf_last_frame.load(std::sync::atomic::Ordering::Relaxed)),
                _ => e.last_frame,
            };
            let is_dead = match &shadow_ref {
                Some(None) => true,
                _ => e
                    .stale
                    .as_ref()
                    .is_some_and(|s| s.load(std::sync::atomic::Ordering::Acquire)),
            };
            if is_dead && eff_last.saturating_add(8) < frame {
                if let Some(entry) = self.entries[slot as usize].take() {
                    if let Some(Some(sh)) = &shadow_ref
                        && entry.key.1 == 0
                        && heap_id <= u64::from(u32::MAX)
                    {
                        let expected = (heap_id << 32) | u64::from(slot);
                        let _ = sh.vbuf_slot.compare_exchange(
                            expected,
                            0,
                            std::sync::atomic::Ordering::Release,
                            std::sync::atomic::Ordering::Relaxed,
                        );
                    }
                    self.by_key.remove(&entry.key);
                    crate::host::retire_resource(entry.resource);
                    self.free.push(slot);
                    reclaimed += 1;
                }
            } else if evict_idle && eff_last.saturating_add(idle_age) < frame {
                idle_candidates.push((eff_last, slot));
            }
        }
        if force_lru || (evict_idle && !idle_candidates.is_empty()) {
            if force_lru && idle_candidates.is_empty() {
                // Emergency fallback: collect anything untouched for at least 8 frames.
                for slot in 1..=self.cap {
                    let Some(e) = self.entries[slot as usize].as_ref() else {
                        continue;
                    };
                    let eff_last = match e.shadow.as_ref().and_then(|w| w.upgrade()) {
                        Some(sh) => e
                            .last_frame
                            .max(sh.vbuf_last_frame.load(std::sync::atomic::Ordering::Relaxed)),
                        None => e.last_frame,
                    };
                    if eff_last.saturating_add(8) < frame {
                        idle_candidates.push((eff_last, slot));
                    }
                }
            }
            if idle_candidates.len() > 2048 {
                idle_candidates.sort_unstable_by_key(|&(last, _)| last);
                idle_candidates.truncate(2048);
            }
            let ready_frame = frame.saturating_add(8);
            for (_, slot) in idle_candidates {
                if let Some(entry) = self.entries[slot as usize].take() {
                    if let Some(sh) = entry.shadow.as_ref().and_then(|w| w.upgrade()) {
                        if entry.key.1 == 0 && heap_id <= u64::from(u32::MAX) {
                            let expected = (heap_id << 32) | u64::from(slot);
                            let _ = sh.vbuf_slot.compare_exchange(
                                expected,
                                0,
                                std::sync::atomic::Ordering::Release,
                                std::sync::atomic::Ordering::Relaxed,
                            );
                        }
                        evicted_live = true;
                    } else {
                        evicted_live = true;
                    }
                    self.by_key.remove(&entry.key);
                    crate::host::retire_resource(entry.resource);
                    self.quarantine.push_back((ready_frame, slot));
                    reclaimed += 1;
                }
            }
        }
        if reclaimed > 0 {
            VCBV_STATS[5].fetch_add(reclaimed, std::sync::atomic::Ordering::Relaxed);
        }
        self.last_sweep_frame = frame;
        evicted_live
    }

    fn alloc_slot(&mut self, heap_id: u64, frame: u64) -> (Option<u32>, bool) {
        self.drain_quarantine(frame);
        let mut evicted_live = false;
        let dead_water = (self.cap as usize / 4).max(1024);
        let high_water = (self.cap as usize * 3 / 4).max(2048);
        if self.last_sweep_frame.saturating_add(120) <= frame {
            if self.by_key.len() > high_water {
                // Pool is >75% full: retire dead entries and quarantine live
                // entries idle for >300 frames before slots run out.
                evicted_live |= self.reclaim(heap_id, frame, 300, true, false);
            } else if self.by_key.len() > dead_water {
                // Pool is >25% full: sweep dead/stale entries only (never
                // triggers `invalidate_v_quick` / `bump_buffer_views_gen`).
                evicted_live |= self.reclaim(heap_id, frame, 0, false, false);
            }
        }
        if let Some(slot) = self.free.pop() {
            return (Some(slot), evicted_live);
        }
        if self.next <= self.cap {
            let slot = self.next;
            self.next += 1;
            return (Some(slot), evicted_live);
        }
        evicted_live |= self.reclaim(heap_id, frame, 30, true, true);
        if let Some(slot) = self.free.pop() {
            return (Some(slot), evicted_live);
        }
        // Only if the pool was completely full with no immediately dead entries,
        // pop the oldest quarantined slot (already >8 frames idle before quarantine).
        if let Some((_, slot)) = self.quarantine.pop_front() {
            return (Some(slot), evicted_live);
        }
        (None, evicted_live)
    }
}

pub(crate) struct HostHeap {
    /// Identity of this host heap instance, checked by [`release`] so a stale
    /// list resetting after a title heap was replaced at the same address does
    /// not free slots belonging to the new heap.
    id: u64,
    pub(crate) buffer_sweep: Mutex<crate::draw::BufferSweep>,
    pub(crate) buffer_frame: std::sync::atomic::AtomicU64,
    pub(crate) heap: ID3D12DescriptorHeap,
    cpu: usize,
    step: u32,
    /// Slots mirroring the title's; view heaps have `dynamic` more.
    count: u32,
    /// Dynamic slots past `count`: [`DYNAMIC`] in view heaps, none in
    /// sampler heaps. (Upstream falls back to 2^16 on a capped host heap;
    /// ours keeps 2^18 there: 2^16 and 2^17 both ran out in this title.)
    dynamic: u32,
    sampler: bool,
    /// Where the raw twins of the title's slots start
    /// (`victory_shader::emit::raw_views`; 0: there are none), and which of
    /// them are not null.
    raw: u32,
    twins: Vec<std::sync::atomic::AtomicBool>,
    /// When each slot was written last (with `crate::book`; else empty).
    #[cfg(feature = "diagnostics")]
    written: Vec<std::sync::atomic::AtomicU32>,
    /// The record (view index and generation) each slot was last made from.
    made: Made,
    /// The same for a slot whose descriptor is made and stays (else 0): what
    /// [`HostHeap::mirror`] asks first, without the lock. Changed under it.
    quick: Vec<std::sync::atomic::AtomicU64>,
    /// The records of the title's heap as the pass over records copied in
    /// as bytes last saw them ([`Copied::changes`]). Made on first
    /// use.
    copied: Mutex<Vec<u8>>,
    /// New ones of them that wait for a draw ([`HostHeap::copied_wait`]),
    /// by the frame they were found in.
    waiting: Mutex<std::collections::VecDeque<(u64, Vec<u32>)>>,
    /// The slots made from a texture whose memory was found away, with what
    /// they were made from and when that was
    /// ([`HostHeap::texture_slot_gone`]).
    away: Mutex<std::collections::HashMap<u32, (u64, u64)>>,
    /// The host resource each slot views, held while the slot does: shaders
    /// index heaps directly, so a slot the title has not rewritten since it
    /// released the resource may still be read, and a freed host resource
    /// read there is a GPU page fault (the console reads stale memory).
    ///
    /// A lock for each slot: one for the heap was what the recording threads
    /// waited for most (5.6 % of their time, profile waits-1: each descriptor
    /// made for a draw takes it, and lets go of what the slot held under it).
    /// Static slots (`0..count`) kept resource locks.
    kept: Box<[Mutex<Option<ID3D12Resource>>]>,
    /// Dynamic slots (`count..count+dynamic`) kept resource locks, 64B-aligned
    /// to eliminate false sharing across concurrent recording threads.
    kept_dynamic: Box<[DynamicKeptSlot]>,
    /// Lock-free mirror of each slot's raw COM pointer (`0` for `None`) so
    /// unchanged slots short-circuit without taking a lock or bouncing lines.
    kept_raw: Box<[std::sync::atomic::AtomicUsize]>,
    /// Where the search for free dynamic slots starts, and which are taken
    /// (by lists not yet reset), packed 64 slots per word so 262,144 slots
    /// fit in 32 KiB (L1d) instead of 256 KiB.
    next: Mutex<DynamicBitmap>,
    /// How many dynamic slots are free (changed under `next`'s lock): with
    /// fewer than a table needs, the search is not made. Once the world
    /// had taken them all, every later table of the frame searched every
    /// slot before it was refused.
    free: std::sync::atomic::AtomicU32,
    /// The shortest table that found no run of free slots since slots were
    /// last given back (changed under `next`'s lock; `u32::MAX`: none).
    /// Until something is given back the free runs only shrink, so a table
    /// of that length or longer is refused without the search. Enough
    /// slots were free, but in pieces, and every such table walked the
    /// whole ring before it was refused: 0.33 ms each with 131,072 slots,
    /// 1.0 s of the recording threads in a frame that refused 3,143 (run
    /// 45), under the lock all of them need. (A free run that lies across
    /// the place the search starts from is seen by neither.)
    too_long: std::sync::atomic::AtomicU32,
    /// View heaps: the bytes per element of the buffer view at each title
    /// slot, for shaders that pick a buffer by an index they compute
    /// (`victory_shader::emit::SLOT_STRIDES`): an upload buffer of
    /// `SLOT_STRIDES_COUNT` dwords, its GPU address and its mapping.
    strides: Option<(ID3D12Resource, u64, usize)>,
    /// View heaps with `VICTORY_WRITE_TAG`: per-slot `[word0, view_offset_bytes]`
    /// pair (`victory_shader::emit::SLOT_TAG_BASES`) mapping each buffer view
    /// slot to its `Shadow`'s `DIRTY_TAGS` base piece index and 64 KiB-skewed
    /// view start offset (`None` when write-tagging is off).
    tag_bases: Option<(ID3D12Resource, u64, usize)>,
    /// View heaps with `VICTORY_VIRTUAL_CBV=1`: per-slot 16-byte virtual CBV
    /// descriptor (`[copy_slot, base_byte_off, byte_len, flags]`) bound as
    /// `SLOT_V_HEAP` (`(buffer, gpu, mapped_ptr, slot_cap)`).
    v_heap: Option<(ID3D12Resource, u64, usize, u32)>,
    /// Per-title-slot record key (`generation << 32 | index`) currently mirrored
    /// in `SLOT_V_HEAP[slot]` (kept separate from `quick`, which strictly tracks
    /// real D3D12 descriptors at `self.cpu(slot)`). Empty when virtual heap is off.
    v_quick: Vec<std::sync::atomic::AtomicU64>,
    /// Starting host view-heap slot of the persistent whole-buffer Raw SRV run
    /// (`USER_BUF_BASE`) for `VICTORY_VIRTUAL_CBV=1` (0 when inactive).
    vbuf_base: u32,
    /// Persistent whole-buffer Raw SRV registry (`1..=VBUF_SLOTS`) backing
    /// `SLOT_V_HEAP` (`None` when virtual CBV is off or heap is too small).
    vbufs: Option<Mutex<VBufPool>>,
    /// Title slots holding buffer views. Such a view gets its host slot
    /// (and its memory a host copy) only when something reads it: a draw
    /// through a table, or [`HostHeap::buffer_slots`] for shaders that pick
    /// buffers from the whole heap.
    buffers: Slots,
    /// Of those and of the slots that left the set: the ones written since
    /// [`HostHeap::buffer_changes`] last took them.
    changed: Slots,
    /// Title slots holding a view of a texture the title may fill itself (a
    /// placed texture, a texture object), with the frame from which they
    /// are due: such a texture is uploaded when a draw reads it through a
    /// table; one a shader picks by a computed index is brought up to date
    /// from here ([`HostHeap::texture_slots_due`]).
    textures: Mutex<TextureQueue>,
    /// Non-blocking handoff buffer for high-frequency `WRITE`/`STALE`/`TABLE`
    /// queue mutations when `textures` is held by the texture pass (Phase H1b).
    pending_queue_ops: Mutex<Vec<QueueOp>>,
    /// Fast atomic flag mirroring `!pending_queue_ops.is_empty()`.
    pending_queue_nonempty: std::sync::atomic::AtomicBool,
    /// What `textures` holds, read without its lock ([`QueueMarks`]).
    marks: std::sync::Arc<QueueMarks>,
    /// Per title slot, the frame (plus one; 0: never) in which a draw last
    /// read it through a table, or made a table it lies in (with
    /// [`TABLED_READ`] set if the draw read it). The draw that
    /// reads such a slot brings its texture up to date itself and the slot
    /// then leaves `textures`; a write of a slot that was a table's within
    /// the last [`TABLED_FRAMES`] frames is due only [`TABLED_GRACE`]
    /// frames later, by when its draw has read it. A title that builds a
    /// table per draw writes thousands of texture views a frame into slots
    /// only tables read (the title: some 2,500 a frame in its
    /// opening cutscene, a few hundred textures over and over), and every
    /// one of them stood in the queue of textures picked by index, ahead
    /// of or behind the ones shaders do pick by index.
    tabled: Vec<std::sync::atomic::AtomicU32>,
    /// The title memory each placed texture view of this heap describes,
    /// by slot and by address ([`Spans`]): which slots a newer view of
    /// other memory there makes stale, and which to look at again when the
    /// runtime maps, unmaps or writes memory ([`remapped`]).
    placed: std::sync::Arc<Mutex<Spans>>,
    /// The slots that may be in `placed` (a slot noted there is put here
    /// under its lock, and taken out when it is forgotten there; a slot
    /// another's view made stale stays, which says only "may"): a write of
    /// any other view needs nothing of `placed` ([`spans_quick`]).
    spanned: Slots,
    /// Dynamic immediate-sampler descriptor table pool (present on shader-visible
    /// sampler heaps; `None` on view heaps).
    sampler_pool: Option<SamplerTablePool>,
}


/// The host's limit for shader-visible view heaps on resource binding
/// tiers 1 and 2; tier 3 hardware may take more.
const PORTABLE_VIEWS: u32 = 1_000_000;

/// The size of every host view heap on a host that takes more than
/// [`PORTABLE_VIEWS`] (AMD): the title's heap (a little over 1,000,000
/// views in the retail game) plus [`DYNAMIC`] fits with room to spare, and
/// the last slot is the null slot every view index at or past it reads.
const UNCAPPED_VIEWS: u32 = 1 << 21;

/// Where the raw twins of the title's slots start in a heap that has them
/// ([`raw_twins`]): past every slot a title's heap and the dynamic ones take.
const RAW_TWINS: u32 = 1 << 21;

/// Whether view heaps keep a raw twin of every buffer view of the title's
/// slots, which shaders read that pick buffers by an index they compute
/// (`victory_shader::emit::raw_views` says why; `VICTORY_RAW_VIEWS=0`: they
/// read the title's slots themselves, as before). Needs a host that takes
/// heaps of 2^22 views.
fn raw_twins() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RAW_VIEWS").is_none_or(|v| v != "0"))
}

/// Picks, once, the null slot at the end of every host view heap and tells
/// the translator now (`set_view_heap_limit`) instead of when the title's
/// heap is made: a shader keeps the limit it was translated with, and the
/// title makes 25 pipelines (their shaders translated at once) before it
/// makes its view heap. Called before a shader is translated and before a
/// view heap is made.
///
/// Every host clamps. A host that caps view heaps at [`PORTABLE_VIEWS`]
/// (NVIDIA) hung on a view index past the heap; one that does not (AMD
/// RDNA3, RX 7900 XT) took a page fault and removed the device on entering
/// the world: a compute program read view slot 16,777,088 (0xffff80) of a
/// heap of 1,507,328, past its end. Unclamped, that index is undefined on
/// any host.
pub(crate) fn probe_view_limit() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Some(host) = host() else { return };
        let fits = |count: u32| {
            // SAFETY: plain heap creation; the heap is released at once.
            let made: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            made.is_ok()
        };
        let twins = raw_twins() && fits(2 * RAW_TWINS);
        if twins {
            victory_shader::emit::set_raw_views(RAW_TWINS);
        }
        // (The twins lie past the null slot.)
        let views = if twins {
            RAW_TWINS
        } else if fits(UNCAPPED_VIEWS) {
            UNCAPPED_VIEWS
        } else {
            PORTABLE_VIEWS
        };
        tracing::info!(
            views,
            raw_twins = twins,
            "host view heaps hold {views} views; view indices are clamped to the null slot at the end from the first shader on"
        );
        victory_shader::emit::set_view_heap_limit(views - 1);
    });
}

impl HostHeap {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
        let host = host()?;
        let kind = if sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let make = |count: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            // SAFETY: plain heap creation.
            unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            }
        };
        // A view heap ends at the null slot shaders clamp view indices to
        // (`probe_view_limit`), whatever the title's own count: the title's
        // slots, then the dynamic ones, then null up to and with that slot.
        if !sampler {
            probe_view_limit();
        }
        let null = if sampler {
            0
        } else {
            victory_shader::emit::view_heap_limit()
        };
        let raw = if sampler { 0 } else { victory_shader::emit::raw_views() };
        let extra = if sampler { 0 } else { dynamic_slots(count, null) };
        let (heap, count, size) = if sampler {
            let fitted = count.min(HOST_SAMPLER_HEAP_SIZE);
            let size = HOST_SAMPLER_HEAP_SIZE;
            if count > HOST_SAMPLER_HEAP_SIZE {
                tracing::warn!(
                    count,
                    size,
                    "host sampler heap capped at {size}; samplers past it read a default slot"
                );
            }
            match make(size) {
                Ok(heap) => (heap, fitted, size),
                Err(e) => {
                    tracing::warn!(error = %e, count, size, sampler, "no host descriptor heap");
                    return None;
                }
            }
        } else if null == 0 {
            match make(count + extra) {
                Ok(heap) => (heap, count, count + extra),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "no host descriptor heap");
                    return None;
                }
            }
        } else {
            let size = if raw == 0 { null + 1 } else { 2 * raw };
            let fitted = if count + extra <= null {
                count
            } else {
                // shortcut: descriptors past the host's limit are left out; a title that reaches
                // them needs remapping. They read the null slot instead.
                let direct = null - extra;
                tracing::warn!(
                    count,
                    direct,
                    dynamic = extra,
                    "host view heap capped at {size} (direct={direct}, dynamic={extra}); views past {direct} snapshot or read null"
                );
                direct
            };
            match make(size) {
                Ok(heap) => (heap, fitted, size),
                Err(e) => {
                    tracing::warn!(error = %e, count, size, "no host view heap");
                    return None;
                }
            }
        };
        // SAFETY: a live heap.
        let (cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind),
            )
        };
        tracing::debug!(count, sampler, "host descriptor heap");
        // SAFETY: a live shader-visible heap.
        let gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push((
            gpu,
            u64::from(size) * u64::from(step),
            u64::from(step),
            sampler,
        ));
        let strides = (!sampler)
            .then(|| {
                let bytes = u64::from(victory_shader::emit::SLOT_STRIDES_COUNT) * 4;
                let (buffer, data) = host.upload_buffer(bytes)?;
                // SAFETY: the buffer's whole mapping; a live buffer.
                let gpu = unsafe {
                    std::ptr::write_bytes(data, 0, bytes as usize);
                    buffer.GetGPUVirtualAddress()
                };
                crate::host::name(&buffer, || "element strides by view heap slot".to_owned());
                Some((buffer, gpu, data as usize))
            })
            .flatten();
        let tag_bases = (!sampler && crate::host::write_tag::active())
            .then(|| {
                let bytes = u64::from(victory_shader::emit::SLOT_STRIDES_COUNT) * 8;
                let (buffer, data) = host.upload_buffer(bytes)?;
                // SAFETY: the buffer's whole mapping; a live buffer.
                let gpu = unsafe {
                    std::ptr::write_bytes(data, 0, bytes as usize);
                    buffer.GetGPUVirtualAddress()
                };
                crate::host::name(&buffer, || "write-tag bases by view heap slot".to_owned());
                Some((buffer, gpu, data as usize))
            })
            .flatten();
        let marks = std::sync::Arc::new(QueueMarks::new(if sampler { 0 } else { count as usize }));
        let mut h = HostHeap {
            id: NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            buffer_sweep: Mutex::default(),
            buffer_frame: std::sync::atomic::AtomicU64::new(u64::MAX),
            heap,
            cpu,
            step,
            count,
            dynamic: extra,
            sampler,
            raw,
            twins: (0..if raw == 0 { 0 } else { count + extra }).map(|_| std::sync::atomic::AtomicBool::new(false)).collect(),
            #[cfg(feature = "diagnostics")]
            written: (0..if sampler || !crate::book::on() { 0 } else { size })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            made: Made::new(count as usize),
            quick: (0..count).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            copied: Mutex::new(Vec::new()),
            waiting: Mutex::default(),
            away: Mutex::default(),
            kept: (0..count).map(|_| Mutex::new(None)).collect(),
            kept_dynamic: (0..extra).map(|_| DynamicKeptSlot(Mutex::new(None))).collect(),
            kept_raw: (0..count + extra).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect(),
            next: Mutex::new(DynamicBitmap::new(extra as usize)),
            free: std::sync::atomic::AtomicU32::new(extra),
            too_long: std::sync::atomic::AtomicU32::new(u32::MAX),
            strides,
            tag_bases,
            v_heap: None,
            v_quick: Vec::new(),
            vbuf_base: 0,
            vbufs: None,
            buffers: Slots::new(count as usize),
            changed: Slots::new(count as usize),
            textures: Mutex::new(TextureQueue::with_marks(marks.clone())),
            pending_queue_ops: Mutex::new(Vec::new()),
            pending_queue_nonempty: std::sync::atomic::AtomicBool::new(false),
            marks,
            tabled: (0..if sampler { 0 } else { count })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            placed: {
                let spans = std::sync::Arc::<Mutex<Spans>>::default();
                if !sampler {
                    PLACED_SPANS
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(std::sync::Arc::downgrade(&spans));
                }
                spans
            },
            spanned: Slots::new((count + extra) as usize),
            sampler_pool: sampler.then(|| SamplerTablePool::new(cpu, gpu, step, count, size)),
        };
        // A slot never written is undefined: shaders reading one (a slot
        // the title wrote in a way we do not know, or a table entry no
        // used-resource entry names) read a wild address. Every slot starts
        // null instead.
        let started = std::time::Instant::now();
        if let Err(e) = h.fill_null(kind, size) {
            tracing::warn!(error = %e, "host descriptor heap not made null");
        }
        tracing::debug!(ms = started.elapsed().as_millis(), "host descriptor heap made null");
        if !sampler && victory_shader::emit::virtual_cbv() && extra > VBUF_SLOTS_SMALL + 1 {
            let vbuf_slots = if extra > VBUF_SLOTS + 1024 {
                VBUF_SLOTS
            } else {
                VBUF_SLOTS_SMALL
            };
            let slot_cap = count + extra;
            let bytes = u64::from(slot_cap) * 16;
            if let Some(base) = h.dynamic(vbuf_slots + 1)
                && let Some((buffer, data)) = host.upload_buffer(bytes)
            {
                // SAFETY: freshly allocated upload buffer of `bytes` bytes; live resource.
                let gpu = unsafe {
                    std::ptr::write_bytes(data, 0, bytes as usize);
                    buffer.GetGPUVirtualAddress()
                };
                crate::host::name(&buffer, || "virtual CBV heap table (SLOT_V_HEAP)".to_owned());
                // Slot `base + 0` is the hardware-null Raw SRV read when `copy_slot == 0`.
                let null_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV {
                            FirstElement: 0,
                            NumElements: 1,
                            StructureByteStride: 0,
                            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                        },
                    },
                };
                // SAFETY: `h.cpu(base)` is a valid slot inside our shader-visible heap;
                // D3D12 permits a null resource with a valid buffer SRV description.
                unsafe {
                    host.device.CreateShaderResourceView(
                        None::<&ID3D12Resource>,
                        Some(&null_desc),
                        h.cpu(base),
                    );
                }
                tracing::info!(
                    slot_cap,
                    vbuf_base = base,
                    vbuf_slots,
                    "VICTORY_VIRTUAL_CBV=1: initialized SLOT_V_HEAP ({} MiB) and USER_BUF_BASE={base}",
                    bytes >> 20
                );
                h.v_heap = Some((buffer, gpu, data as usize, slot_cap));
                h.v_quick = (0..count)
                    .map(|_| std::sync::atomic::AtomicU64::new(0))
                    .collect();
                h.vbuf_base = base;
                h.vbufs = Some(Mutex::new(VBufPool::new(base, vbuf_slots)));
            }
        }
        Some(h)
    }

    /// Makes the first `total` slots null: one null slot in a CPU-side heap,
    /// doubled by copies to a block, the block copied over the heap.
    fn fill_null(&self, kind: D3D12_DESCRIPTOR_HEAP_TYPE, total: u32) -> windows::core::Result<()> {
        const BLOCK: u32 = 1 << 16;
        let Some(host) = host() else { return Ok(()) };
        // SAFETY: plain heap creation and copies inside live heaps.
        unsafe {
            let block: ID3D12DescriptorHeap =
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: BLOCK,
                    ..Default::default()
                })?;
            let start = block.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + (i * self.step) as usize,
            };
            // (The twins are null buffer views.)
            let ends = if self.raw == 0 { [total, total] } else { [self.raw.min(total), total] };
            let mut done = 0;
            for (twin, end) in ends.into_iter().enumerate() {
                if done == end {
                    continue;
                }
                if self.sampler {
                    null_sampler(start);
                } else if twin == 1 {
                    null_buffer_view(start);
                } else {
                    null_view(start);
                }
                let mut filled = 1;
                while filled < BLOCK {
                    let n = filled.min(BLOCK - filled);
                    host.device.CopyDescriptorsSimple(n, at(filled), start, kind);
                    filled += n;
                }
                while done < end {
                    let n = BLOCK.min(end - done);
                    host.device.CopyDescriptorsSimple(n, self.cpu(done), start, kind);
                    done += n;
                }
            }
        }
        Ok(())
    }

    /// A plain point sampler at slot `index`, for sampler slots without a
    /// view.
    fn null_sampler(&self, index: u32) {
        null_sampler(self.at(index));
        self.put(index);
    }
}

/// A plain point sampler at `at`.
fn null_sampler(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ..Default::default()
    };
    // SAFETY: a slot of a sampler heap of ours.
    unsafe { host.device.CreateSampler(&desc, at) };
}


impl HostHeap {
    /// The title slots this heap has host slots for; fewer than the title's
    /// when the host caps its size.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// The GPU address of the table of element strides by title slot (view
    /// heaps).
    pub(crate) fn strides_gpu(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.1)
    }

    /// The table's buffer, for a list to hold.
    pub(crate) fn strides_buffer(&self) -> Option<&ID3D12Resource> {
        self.strides.as_ref().map(|s| &s.0)
    }

    /// GPU virtual address of the per-slot write-tag base table (`SLOT_TAG_BASES`).
    pub(crate) fn tag_bases_gpu(&self) -> Option<u64> {
        self.tag_bases.as_ref().map(|s| s.1)
    }

    /// The per-slot write-tag base buffer, for a list to hold.
    pub(crate) fn tag_bases_buffer(&self) -> Option<&ID3D12Resource> {
        self.tag_bases.as_ref().map(|s| &s.0)
    }

    /// GPU virtual address of the per-slot virtual CBV heap (`SLOT_V_HEAP`).
    #[inline]
    pub(crate) fn v_heap_gpu(&self) -> Option<u64> {
        self.v_heap.as_ref().map(|v| v.1)
    }

    /// The per-slot virtual CBV heap buffer, for a list to hold.
    #[inline]
    pub(crate) fn v_heap_buffer(&self) -> Option<&ID3D12Resource> {
        self.v_heap.as_ref().map(|v| &v.0)
    }

    /// Starting view-heap slot of the persistent whole-buffer Raw SRV run
    /// (`USER_BUF_BASE`), or `0` if `VICTORY_VIRTUAL_CBV` is inactive.
    #[inline]
    pub(crate) fn vbuf_base(&self) -> u32 {
        self.vbuf_base
    }

    /// Lock-free 16-byte update of `SLOT_V_HEAP[slot]` to `[copy_slot, base_off, byte_len, 0]`.
    #[inline]
    pub(crate) fn write_vcbv(&self, slot: u32, copy_slot: u32, base_off: u32, byte_len: u32) {
        let Some(&(_, _, ptr, cap)) = self.v_heap.as_ref() else {
            return;
        };
        if slot >= cap {
            return;
        }
        // SAFETY: `v_heap` is a persistently mapped D3D12 upload buffer (64 KiB
        // aligned) of `cap * 16` bytes, so `at` is strictly 16-byte aligned.
        // Emit a single 16-byte aligned SSE store on x86_64 so concurrent GPU
        // reads never observe a torn `[copy_slot, base_off, byte_len]` tuple.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::{__m128i, _mm_set_epi32, _mm_store_si128};
            let at = (ptr as *mut __m128i).add(slot as usize);
            let v = _mm_set_epi32(0, byte_len as i32, base_off as i32, copy_slot as i32);
            _mm_store_si128(at, v);
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe {
            let at = (ptr as *mut u32).add(slot as usize * 4);
            at.add(1).write_volatile(base_off);
            at.add(2).write_volatile(byte_len);
            at.add(3).write_volatile(0);
            at.write_volatile(copy_slot);
        }
    }

    /// Clears `SLOT_V_HEAP[slot]` to the null Raw SRV (`copy_slot = 0, byte_len = 0`).
    #[inline]
    pub(crate) fn write_vcbv_null(&self, slot: u32) {
        self.write_vcbv(slot, 0, 0, 0);
        if slot < self.count {
            self.v_quick_is(slot, 0);
        }
    }

    /// Clears all `v_quick` entries after `VBufPool` idle LRU eviction so no
    /// title slot can reuse a quarantined/reclaimed `copy_slot` without
    /// re-resolving its `Shadow`.
    fn invalidate_v_quick(&self) {
        for vq in &self.v_quick {
            if vq.load(std::sync::atomic::Ordering::Relaxed) != 0 {
                vq.store(0, std::sync::atomic::Ordering::Release);
            }
        }
        crate::shadow::bump_buffer_views_gen();
    }

    /// Registers (or looks up) a persistent ~4 GiB-windowed Raw SRV in `USER_BUF_BASE`
    /// for `(resource, chunk)` where `chunk = offset >> 30` (1 GiB step).
    fn vbuf_slot_register(
        &self,
        resource: &ID3D12Resource,
        width: u64,
        chunk: u32,
        shadow: Option<std::sync::Weak<crate::shadow::Shadow>>,
        stale: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    ) -> Option<u32> {
        use windows::core::Interface;
        let pool_lock = self.vbufs.as_ref()?;
        let host = host()?;
        let key = (Interface::as_raw(resource) as usize, chunk);
        let frame = crate::frame::current();
        let (slot, evicted_live) = {
            let mut pool = pool_lock.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(&slot) = pool.by_key.get(&key) {
                if let Some(entry) = pool.entries[slot as usize].as_mut() {
                    entry.last_frame = frame;
                }
                return Some(slot);
            }
            let (slot_opt, evicted_live) = pool.alloc_slot(self.id, frame);
            let Some(slot) = slot_opt else {
                drop(pool);
                if evicted_live {
                    self.invalidate_v_quick();
                }
                return None;
            };
            let chunk_base = u64::from(chunk) << 30;
            let window_bytes = width.saturating_sub(chunk_base).min(0xFFFF_FFFCu64);
            let num_elements = (window_bytes / 4).clamp(1, 0xFFFF_FFFCu64 / 4) as u32;
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: chunk_base / 4,
                        NumElements: num_elements,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            };
            // SAFETY: `pool.base + slot` is reserved exclusively for `VBufPool` in this
            // shader-visible heap; `resource` stays alive in `pool.entries[slot]`.
            unsafe {
                host.device
                    .CreateShaderResourceView(resource, Some(&desc), self.cpu(pool.base + slot));
            }
            pool.entries[slot as usize] = Some(VBufEntry {
                resource: resource.clone(),
                shadow,
                stale,
                last_frame: frame,
                key,
            });
            pool.by_key.insert(key, slot);
            VCBV_STATS[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            (slot, evicted_live)
        };
        if evicted_live {
            self.invalidate_v_quick();
        }
        Some(slot)
    }

    /// Resolves `(copy_slot, local_byte_off, clamped_byte_len)` for a virtual CBV
    /// or Buffer SRV backed by `shadow`. O(1) lock-free fast-path via
    /// `shadow.vbuf_slot` for chunk 0 (`offset < 1 GiB`).
    #[inline]
    pub(crate) fn vbuf_slot_for_shadow(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        offset: u64,
        bytes: u64,
    ) -> Option<(u32, u32, u32)> {
        let width = shadow.width();
        if offset >= width || self.v_heap.is_none() {
            return None;
        }
        let frame = crate::frame::current();
        if shadow
            .vbuf_last_frame
            .load(std::sync::atomic::Ordering::Relaxed)
            != frame
        {
            shadow
                .vbuf_last_frame
                .store(frame, std::sync::atomic::Ordering::Relaxed);
        }
        let chunk = (offset >> 30) as u32;
        let chunk_base = u64::from(chunk) << 30;
        let local_off = (offset - chunk_base) as u32;
        let avail = width.saturating_sub(offset);
        let clamped = bytes
            .min(avail)
            .min(0xFFFF_FFFCu64.saturating_sub(u64::from(local_off))) as u32;
        if chunk == 0 && self.id <= u64::from(u32::MAX) {
            let packed = shadow.vbuf_slot.load(std::sync::atomic::Ordering::Acquire);
            if (packed >> 32) == self.id {
                let slot = packed as u32;
                if slot != 0 {
                    return Some((slot, local_off, clamped));
                }
            }
        }
        let slot = self.vbuf_slot_register(
            &shadow.buffer,
            width,
            chunk,
            Some(std::sync::Arc::downgrade(shadow)),
            Some(shadow.stale.clone()),
        )?;
        if chunk == 0 && self.id <= u64::from(u32::MAX) {
            shadow.vbuf_slot.store(
                (self.id << 32) | u64::from(slot),
                std::sync::atomic::Ordering::Release,
            );
        }
        Some((slot, local_off, clamped))
    }

    /// Resolves `(copy_slot, local_byte_off, clamped_byte_len)` for a raw
    /// `ID3D12Resource` (used for scratch / unbacked CBV fallbacks without
    /// calling per-draw `CreateShaderResourceView`).
    pub(crate) fn vbuf_slot_for_resource(
        &self,
        resource: &ID3D12Resource,
        offset: u64,
        bytes: u64,
    ) -> Option<(u32, u32, u32)> {
        if self.v_heap.is_none() {
            return None;
        }
        // SAFETY: live D3D12 buffer resource.
        let width = unsafe { resource.GetDesc() }.Width;
        if offset >= width {
            return None;
        }
        let chunk = (offset >> 30) as u32;
        let chunk_base = u64::from(chunk) << 30;
        let local_off = (offset - chunk_base) as u32;
        let avail = width.saturating_sub(offset);
        let clamped = bytes
            .min(avail)
            .min(0xFFFF_FFFCu64.saturating_sub(u64::from(local_off))) as u32;
        let slot = self.vbuf_slot_register(resource, width, chunk, None, None)?;
        Some((slot, local_off, clamped))
    }

    /// Lock-free virtual CBV mirror for direct table slot `index`
    /// (`VICTORY_VIRTUAL_CBV=1`): writes `[copy_slot, local_off, clamped, 0]`
    /// directly into `SLOT_V_HEAP[index]` with zero `CreateShaderResourceView`,
    /// zero `made` lock, zero `kept` mutex, and zero `CopyDescriptors`.
    #[inline]
    pub(crate) fn mirror_virtual_cbv(
        &self,
        index: u32,
        words: [u32; 3],
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        offset: u64,
        bytes: u64,
    ) -> bool {
        if self.sampler || index >= self.count {
            return false;
        }
        let Some((copy_slot, local_off, clamped)) = self.vbuf_slot_for_shadow(shadow, offset, bytes)
        else {
            return false;
        };
        self.write_vcbv(index, copy_slot, local_off, clamped);
        let key = u64::from(words[2]) << 32 | u64::from(words[1]);
        self.v_quick_is(index, key);
        VCBV_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }

    /// Lock-free virtual Buffer SRV mirror for direct table slot `index`
    /// (`VICTORY_VIRTUAL_BUF_SRV=1`): writes `[copy_slot, local_off, clamped, 0]`
    /// into `SLOT_V_HEAP[index]` and marks `v_quick` without touching `quick`,
    /// `made`, `kept`, or issuing any D3D12 `CreateShaderResourceView`.
    #[inline]
    pub(crate) fn mirror_virtual_buf(
        &self,
        index: u32,
        words: [u32; 3],
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        offset: u64,
        bytes: u64,
    ) -> bool {
        if self.sampler || index >= self.count {
            return false;
        }
        let Some((copy_slot, local_off, clamped)) = self.vbuf_slot_for_shadow(shadow, offset, bytes)
        else {
            return false;
        };
        self.write_vcbv(index, copy_slot, local_off, clamped);
        let key = u64::from(words[2]) << 32 | u64::from(words[1]);
        self.v_quick_is(index, key);
        VBUF_SRV_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }

    /// Marks `SLOT_V_HEAP[index]` as null for `words` (zero-sized / OOB virtual Buffer SRV).
    #[inline]
    pub(crate) fn mirror_virtual_buf_null(&self, index: u32, words: [u32; 3]) {
        if self.sampler || index >= self.count {
            return;
        }
        self.write_vcbv_null(index);
        if words[0] == VIEW_TAG {
            let key = u64::from(words[2]) << 32 | u64::from(words[1]);
            self.v_quick_is(index, key);
        }
        VBUF_SRV_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether `SLOT_V_HEAP[index]` already holds the virtual descriptor for `words`.
    #[inline]
    pub(crate) fn v_quick_matches(&self, index: u32, words: [u32; 3]) -> bool {
        if words[0] != VIEW_TAG || !quick_mirror() {
            return false;
        }
        let key = u64::from(words[2]) << 32 | u64::from(words[1]);
        self.v_quick
            .get(index as usize)
            .is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == key)
    }

    #[inline]
    pub(crate) fn v_quick_is(&self, index: u32, key: u64) {
        if let Some(vq) = self.v_quick.get(index as usize)
            && vq.load(std::sync::atomic::Ordering::Relaxed) != key
        {
            vq.store(key, std::sync::atomic::Ordering::Release);
        }
    }


    /// Whether host slot `index` is made from the very record the title
    /// has at `handle` now. Its host texture then exists (a slot keeps what
    /// it views), so bringing that texture up to date takes no memory of
    /// the card.
    pub(crate) fn texture_slot_made_from(&self, index: u32, handle: u64) -> bool {
        if index >= self.count {
            return false;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        if tag != VIEW_TAG {
            return false;
        }
        // And the slot holds a host resource: a slot is also noted as made
        // from a view the host could not make (`make` gave nothing, the
        // slot is null and keeps nothing). The host copy of such a
        // texture is held by no slot, may have been let go, and would be
        // made anew here, with the card full.
        if key == 0 || self.made.get(index) != Some(key) {
            return false;
        }
        let _made = self.made.lock(index);
        self.made.get(index) == Some(key) && self.kept_in(index).is_some()
    }

    /// Levels on demand (`crate::tiles`): makes again the host slots of the
    /// placed textures whose first level with memory changed since the
    /// last call ([`levels_changed`]), each from the view it was made
    /// from, so that it shows the texture from that level ([`make`]). Only
    /// slots that are made; a slot draws read through a table is made by
    /// its draw. Returns how many it made.
    /// shortcut: the starts are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).

    pub(crate) fn texture_views_remade(&self) -> usize {
        if self.sampler {
            return 0;
        }
        {
            let mut after = RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner());
            if !after.is_empty() {
                let finished = crate::host::submissions().1;
                let mut now = RESHOWN.lock().unwrap_or_else(|e| e.into_inner());
                after.retain(|&(at, start)| {
                    if at <= finished {
                        now.push(start);
                    }
                    at > finished
                });
            }
        }
        let starts = std::mem::take(&mut *RESHOWN.lock().unwrap_or_else(|e| e.into_inner()));
        if starts.is_empty() {
            return 0;
        }
        let slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        let mut remade = 0;
        for slot in slots {
            let _made = self.made.lock(slot);
            let Some(key) = self.made.get(slot).filter(|&key| key != 0) else {
                continue;
            };
            let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
                continue;
            };
            if let Some(kept) = make(&view, self.at(slot)) {
                self.put(slot);
                self.keep(slot, kept);
                remade += 1;
            }
        }
        remade
    }

    /// The memory of the texture title slot `index` views is not mapped
    /// (any more): a host slot made from it becomes null again, so that
    /// the host copy can be let go (`crate::resource::let_go_idle`; a slot
    /// keeps what it views). True if the slot was made.
    ///
    /// Not at the first look: a title that moves a texture in its streaming
    /// memory unmaps it before it maps it again, and what was shown went
    /// black for the pictures in between (session play-1125-0127: faces,
    /// books, posters and sleeves for 0.3 to 2 s). Only when it is still
    /// away `AWAY_MS` after it was first found away
    /// (`VICTORY_TEXTURE_AWAY_MS`; 0: at once, as before).
    pub(crate) fn texture_slot_gone(&self, index: u32) -> bool {
        const AWAY_MS: u64 = 3000;
        static WAIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let wait = *WAIT.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_AWAY_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(AWAY_MS)
        });
        let _made = self.made.lock(index);
        let Some(key) = self.made.get(index).filter(|&key| key != 0) else {
            return false;
        };
        let now = crate::host::now_ms();
        {
            let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
            match away.get(&index) {
                Some(&(was, since)) if was == key && now.saturating_sub(since) < wait => return false,
                Some(&(was, _)) if was == key => {
                    away.remove(&index);
                }
                _ if wait == 0 => {}
                _ => {
                    away.insert(index, (key, now));
                    return false;
                }
            }
        }
        self.unmake(index);
        STALE[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }

    /// Whether host slot `index` shows the placed texture the title's record
    /// at `handle` views, by an earlier view of it.
    pub(crate) fn texture_slot_shows_other(&self, index: u32, handle: u64) -> bool {
        let key = record_key(handle);
        let Some(shown) = self.made.get(index) else {
            return false;
        };
        if key == 0 || shown == 0 || shown == key {
            return false;
        }
        let view = |key: u64| view_at(key as u32, (key >> 32) as u32);
        matches!((view(shown), view(key)), (Some(a), Some(b)) if same_placed_texture(&a, &b))
    }

    /// Slot `index` is made from the record at `handle` (what it is now)
    /// when `list`, which holds the upload of what that view shows, has run:
    /// until then it shows what it showed. (Made at once, the frames on the
    /// card read the new view before its levels were filled.)
    pub(crate) fn texture_slot_flip(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        self.flip(list, index, handle, None);
    }

    /// The same of a slot that shows nothing of the texture the record at
    /// `handle` views, or something else: until then it shows the neutral
    /// texture ([`show_after`]).
    pub(crate) fn texture_slot_show_after(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        if self.show_later(index, handle) {
            self.flip(list, index, handle, Some(crate::frame::current()));
        }
    }

    /// What slot `index` shows until the texture the record at `handle` views
    /// is shown. False: it shows it, or there is none.
    fn show_later(&self, index: u32, handle: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let key = record_key(handle);
        let view = view_at(key as u32, (key >> 32) as u32);
        let (true, Some(view)) = (key != 0, view) else {
            return false;
        };
        let stale = {
            let _made = self.made.lock(index);
            let Some(shown) = self.made.get(index) else {
                return false;
            };
            if shown == key {
                return false;
            }
            // (As `mirror`.)
            let stale = self.note_buffer(index, Some(&view), true);
            let old = view_at(shown as u32, (shown >> 32) as u32);
            let kept = old.is_some_and(|old| match kin(&old, &view) {
                Kin::Same => true,
                kin => kin.kept(keep_shown()),
            });
            if shown == 0 || !kept {
                #[cfg(feature = "diagnostics")]
                note_before(index, shown, "neutral");
                self.quick_is(index, 0);
                self.made.set(index, 0);
                let kept = neutral_for(&view, self.at(index));
                self.put(index);
                self.clear_twin(index);
                LATE[3].fetch_add(u64::from(kept.is_some()), Relaxed);
                self.keep(index, kept);
            }
            stale
        };
        self.unmake_stale(index, stale);
        true
    }

    /// [`HostHeap::texture_slot_show_after`] of a texture whose upload `job`
    /// makes: shown when that has run.
    pub(crate) fn texture_slot_show_ahead(&self, job: &crate::texture::ahead::Job, index: u32, handle: u64) {
        if !self.show_later(index, handle) {
            return;
        }
        let (heap, key) = (std::ptr::from_ref(self) as usize, record_key(handle));
        let late = Some(crate::frame::current());
        job.then(move || {
            let flip = Flip { after: 0, heap, index, handle, key, late };
            FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip);
        });
    }

    /// [`HostHeap::mirror`] of a slot whose table a draw read: a texture made
    /// a moment ago is shown after the draw's list ([`show_after`]; the draw
    /// reads the table's dynamic slots).
    pub(crate) fn mirror_after(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        if show_after()
            && !crate::texture::BAKING.get()
            && index < self.count
            && !self.texture_slot_made_from(index, handle)
            && let Some(view) = super::view(handle)
            && let Some(View::Shader(resource, _)) = placed_texture(&view).or(Some(view))
            && crate::resource::buffer_bytes(resource as crate::object::This).is_none()
            && crate::resource::host_resource(resource as crate::object::This).is_some_and(crate::pool::fresh)
            && !crate::texture::ahead::there(resource as crate::object::This)
        {
            return self.texture_slot_show_after(list, index, handle);
        }
        self.mirror(index, handle, true);
    }

    fn flip(&self, list: &crate::host::HostList, index: u32, handle: u64, late: Option<u64>) {
        use std::sync::atomic::Ordering::{Relaxed, Release};
        let (heap, key) = (std::ptr::from_ref(self) as usize, record_key(handle));
        let id = NEXT_PENDING_FLIP.fetch_add(1, Relaxed);
        let origin = (std::ptr::from_ref(list) as usize, list.epoch());
        {
            let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            pending.push(PendingListFlip {
                id,
                origin,
                flip: Flip { after: 0, heap, index, handle, key, late },
            });
            PENDING_LIST_COUNT.store(pending.len(), Release);
        }
        struct PendingGuard(u64);
        impl PendingGuard {
            fn id(&self) -> u64 {
                self.0
            }
        }
        impl Drop for PendingGuard {
            fn drop(&mut self) {
                remove_pending_list_flip(self.0);
            }
        }
        let guard = PendingGuard(id);
        list.defer_host(move || {
            // Call a `&self` method so Rust 2021+ moves the whole `guard`
            // into this closure rather than copying `guard.0` and dropping
            // `guard` immediately at the end of `flip()`.
            let Some(mut flip) = take_pending_list_flip(guard.id()) else {
                return;
            };
            flip.after = crate::host::submissions().0;
            FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip);
        });
    }

    /// Whether any deferred slot flip or view remake for this heap requires
    /// settling in-flight GPU submissions before exposing real textures to a
    /// one-shot decoration bake draw.
    pub(crate) fn needs_gpu_settle_for_bake(&self) -> bool {
        let own = std::ptr::from_ref(self) as usize;
        let finished = crate::host::submissions().1;
        if PENDING_LIST_COUNT.load(std::sync::atomic::Ordering::Acquire) > 0 {
            let pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            if pending.iter().any(|p| p.flip.heap == own) {
                return true;
            }
        }
        {
            let flips = FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            if flips.iter().any(|f| f.heap == own && f.after > finished) {
                return true;
            }
        }
        let after = RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner());
        after.iter().any(|&(at, _)| at > finished)
    }

    /// Drains deferred flips still sitting in unsubmitted command lists for
    /// this heap so a decoration bake can mirror them out of `neutral()`.
    /// Entries that cannot be promoted yet (unmapped memory or deferred
    /// staging) must be returned via [`HostHeap::restore_pending_list_flip`].
    pub(crate) fn take_pending_list_flips(&self) -> Vec<PendingListFlip> {
        if PENDING_LIST_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return Vec::new();
        }
        let own = std::ptr::from_ref(self) as usize;
        let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
        let (mine, rest): (Vec<PendingListFlip>, Vec<PendingListFlip>) =
            pending.drain(..).partition(|p| p.flip.heap == own);
        *pending = rest;
        PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
        mine
    }

    /// Re-queues an unpromoted deferred flip drained by
    /// [`HostHeap::take_pending_list_flips`] so its originating command list
    /// still flips it out of `neutral()` once submitted.
    pub(crate) fn restore_pending_list_flip(&self, item: PendingListFlip) {
        let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
        pending.push(item);
        PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
    }

    /// Whether title descriptor slot `handle` still holds record `key`.
    pub(crate) fn slot_still_at(&self, handle: u64, key: u64) -> bool {
        key != 0 && record_key(handle) == key
    }

    /// Looks up `(view, key)` for slot `index` prior to a synchronous bake
    /// upload without replacing its current host descriptor with `neutral()`;
    /// [`HostHeap::publish_uploaded_slot`] exposes the real descriptor and
    /// updates `Spans`/stride tracking once the GPU copy finishes.
    pub(crate) fn prepare_bake_slot(&self, index: u32, handle: u64) -> Option<(View, u64)> {
        if index >= self.count {
            return None;
        }
        let key = record_key(handle);
        let view = (key != 0).then(|| view_at(key as u32, (key >> 32) as u32)).flatten()?;
        Some((view, key))
    }

    /// Exposes the real host descriptor for slot `index` after its synchronous
    /// bake upload has completed on the GPU, updating `Spans`/stride tracking
    /// without re-queuing the slot in `TextureQueue`.
    pub(crate) fn publish_uploaded_slot(&self, index: u32, handle: u64, key: u64) -> bool {
        if index >= self.count || key == 0 {
            return false;
        }
        let (published, stale) = {
            let _made = self.made.lock(index);
            if self.made.get(index) == Some(key) {
                return false;
            }
            if record_key(handle) != key {
                return false;
            }
            let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
                return false;
            };
            let stale = self.note_buffer(index, Some(&view), true);
            if let Some(kept) = make(&view, self.at(index)) {
                self.put(index);
                self.quick_is(index, 0);
                self.clear_twin(index);
                self.made.set(index, key);
                self.keep(index, kept);
                (true, stale)
            } else {
                (false, stale)
            }
        };
        self.unmake_stale(index, stale);
        published
    }

    /// Makes the slots whose new view's upload has run
    /// ([`HostHeap::texture_slot_flip`]); returns how many.
    pub(crate) fn texture_slots_flip(&self) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let finished = crate::host::submissions().1;
        let ready: Vec<Flip> = {
            let mut flips = FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            if flips.is_empty() {
                return 0;
            }
            let own = std::ptr::from_ref(self) as usize;
            let (ready, wait): (Vec<Flip>, Vec<Flip>) =
                flips.drain(..).partition(|f| f.after <= finished && f.heap == own);
            *flips = wait;
            ready
        };
        // Held back by `show_new_later`: no longer once flipped.
        {
            let mut pending = NEW_PENDING.lock().unwrap_or_else(|e| e.into_inner());
            if !pending.is_empty() {
                for f in &ready {
                    pending.remove(&(f.heap, f.index, f.key));
                }
            }
        }
        let mut flipped = 0;
        let mut late_flipped = 0;
        for f in ready {
            let _made = self.made.lock(f.index);
            let Some(shown) = self.made.get(f.index) else {
                continue;
            };
            if shown == f.key {
                continue;
            }
            // Written again since, or made null: that write is in the queue.
            // (A slot shown late is null until now.)
            let view = view_at(f.key as u32, (f.key >> 32) as u32);
            let there = shown != 0 || f.late.is_some();
            let (true, true, Some(view)) = (f.key != 0 && record_key(f.handle) == f.key, there, view) else {
                FLIPPED[1].fetch_add(1, Relaxed);
                LATE[4].fetch_add(u64::from(f.late.is_some()), Relaxed);
                continue;
            };
            // Its memory went meanwhile: the texture pass finds that.
            if f.late.is_some()
                && let View::Placed(_, resource, desc) = &view
            {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let len = crate::resource::placed_bytes(resource).unwrap_or(1);
                if crate::texture::mapped_bytes(address as *const u8, len as usize) == 0 {
                    LATE[4].fetch_add(1, Relaxed);
                    continue;
                }
            }
            if let Some(kept) = make(&view, self.at(f.index)) {
                #[cfg(feature = "diagnostics")]
                note_before(f.index, shown, if f.late.is_some() { "shown after its upload" } else { "flip" });
                self.put(f.index);
                #[cfg(feature = "diagnostics")]
                let was = shown;
                self.quick_is(f.index, 0);
                self.made.set(f.index, f.key);
                self.keep(f.index, kept);
                #[cfg(feature = "diagnostics")]
                if f.late.is_some() && was != 0 {
                    same_bytes(was, f.key);
                }
                if let Some(since) = f.late {
                    late_flipped += 1;
                    let frames = crate::frame::current().saturating_sub(since);
                    let n = LATE[0].fetch_add(1, Relaxed) + 1;
                    let all = LATE[1].fetch_add(frames, Relaxed) + frames;
                    let most = LATE[2].fetch_max(frames, Relaxed).max(frames);
                    if n == 1 || n.is_multiple_of(5000) {
                        tracing::info!(
                            "slots shown after their texture's upload (VICTORY_SHOW_AFTER=1), since the start: {n}, {:.2} frames after they were asked for, the longest {most}; the neutral texture meanwhile in {}; {} not shown any more by then",
                            all as f64 / n as f64,
                            LATE[3].load(Relaxed),
                            LATE[4].load(Relaxed)
                        );
                    }
                } else {
                    flipped += 1;
                }
            }
        }
        FLIPPED[0].fetch_add(flipped as u64, Relaxed);
        flipped + late_flipped
    }

    /// For `crate::resource::slot_evict` (`VICTORY_SLOT_EVICT=1`; memory
    /// stack by skornuta, skornuta/victory-memory-stack 57fb136, GPL-3.0):
    /// every slot (title or dynamic) showing one of the host textures `raws`
    /// (raw pointers), as (index, raw, whether letting it go is safe, whether
    /// a draw's table showed it after frame `cutoff`). Safe: a title slot a
    /// draw read through a table lately, which that draw makes again by
    /// itself (`HostHeap::mirror_after`). Slots only shaders pick by index
    /// (nothing would make them again) and dynamic ones (a list not yet
    /// reset) are not. The second answer is the slot's table stamp
    /// ([`seen_since`]): a texture a draw reads through a table every frame
    /// never asks for its host copy again, so its last use says nothing of
    /// that.
    pub(crate) fn slots_showing(
        &self,
        raws: &std::collections::HashSet<usize>,
        frame: u64,
        cutoff: u64,
    ) -> Vec<(u32, usize, bool, bool)> {
        self.kept_raw
            .iter()
            .enumerate()
            .filter_map(|(i, raw_atom)| {
                let quick = raw_atom.load(std::sync::atomic::Ordering::Acquire);
                if quick == 0 || !raws.contains(&quick) {
                    return None;
                }
                let slot = self.kept_slot(i as u32)?;
                let raw = {
                    let r = slot.lock().unwrap_or_else(|e| e.into_inner());
                    windows::core::Interface::as_raw(r.as_ref()?) as usize
                };
                raws.contains(&raw).then(|| {
                    let i = i as u32;
                    let ok = i < self.count && !self.sampler && self.tabled_lately(i, frame);
                    (i, raw, ok, seen_since(self.tabled_stamp(i), cutoff, frame))
                })
            })
            .collect()
    }

    /// Title slot `index` goes back to null at once, its host copy about to
    /// be let go by `crate::resource::slot_evict` (memory stack by skornuta,
    /// skornuta/victory-memory-stack 57fb136, GPL-3.0): as
    /// [`HostHeap::texture_slot_gone`] without its wait, for the copy is
    /// there and goes now. True if the slot was made.
    pub(crate) fn texture_slot_evicted(&self, index: u32) -> bool {
        let _made = self.made.lock(index);
        if self.made.get(index).is_none_or(|key| key == 0) {
            return false;
        }
        // (A wait of `texture_slot_gone` begun for this slot is over.)
        self.texture_slot_here(index);
        self.unmake(index);
        true
    }

    /// The memory of the texture title slot `index` views is there (again):
    /// see [`HostHeap::texture_slot_gone`].
    pub(crate) fn texture_slot_here(&self, index: u32) {
        let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
        if !away.is_empty() {
            away.remove(&index);
        }
    }

    /// Makes host slot `index` null again, as it is before its view is
    /// made: a null view of the kind it held. Under its lock ([`Made`]).
    fn unmake(&self, index: u32) {
        self.quick_is(index, 0);
        let Some(key) = self.made.get(index) else {
            return;
        };
        self.made.set(index, 0);
        if key == 0 {
            return;
        }
        match view_at(key as u32, (key >> 32) as u32) {
            Some(view) => null_for(&view, self.at(index)),
            None => null_view(self.at(index)),
        }
        self.put(index);
        self.clear_twin(index);
        self.write_stride(index, 0);
        self.write_tag_base(index, [0, 0]);
        self.keep(index, None);
    }

    /// The slots [`HostHeap::note_buffer`] found stale for slot `index`, with
    /// what they were made from then, become null. None of their locks is
    /// held here; one made from another record meanwhile is left as it is.
    fn unmake_stale(&self, index: u32, stale: Vec<(u32, u64)>) {
        for (slot, key) in stale {
            if slot == index || key == 0 {
                continue;
            }
            let _made = self.made.lock(slot);
            if self.made.get(slot) == Some(key) {
                self.unmake(slot);
            }
        }
    }


    /// The title slots that hold buffer views.
    pub(crate) fn buffer_slots(&self) -> Vec<u32> {
        self.buffers.all(|_| true)
    }

    /// Of [`HostHeap::buffer_slots`], those of one of `parts` parts: every
    /// slot is in the same part each time.
    pub(crate) fn buffer_slots_of(&self, part: u32, parts: u32) -> Vec<u32> {
        self.buffers.all(|slot| slot % parts == part)
    }

    /// The title slots whose buffer view was written, or went, since the
    /// last call.
    pub(crate) fn buffer_changes(&self) -> Vec<u32> {
        self.changed.take()
    }

    /// Records what title slot `index` now holds for shaders that pick
    /// buffers from the heap: its element stride in the table, and whether
    /// it is a buffer view at all.
    /// `seen`: the slot was not written now, a draw or a pass made its
    /// host slot from what it held.
    /// Returns the title slots whose placed texture view the write made
    /// stale ([`Spans`]), each with the record its host slot is made from:
    /// out of the queue of textures already, their host slots are the
    /// caller's to make null when it has let go of its own slot's lock
    /// ([`HostHeap::unmake_stale`]).
    fn note_buffer(&self, index: u32, view: Option<&View>, seen: bool) -> Vec<(u32, u64)> {
        if self.sampler {
            return Vec::new();
        }
        // Measured for the texture side of the same gap (textures a shader
        // picks by a computed index are neither made, if placed, nor
        // uploaded): slots written with a placed texture view, and with a
        // view of a texture object.
        let texture = match view {
            Some(View::Placed(false, resource, _)) if resource[0] != 1 => {
                PLACED_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            }
            Some(View::Shader(r, _)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => {
                OBJECT_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                // A texture the host renders to or writes: nothing for the
                // pass to bring up to date ([`queue_host_textures`]).
                queue_host_textures() || crate::resource::title_fills(*r as crate::object::This) || {
                    host_texture_left_out();
                    false
                }
            }
            _ => false,
        };
        self.queue_texture(index, texture, seen, crate::frame::current());
        // The memory a placed texture view describes. Not for a slot
        // tables read (thousands of writes a frame, each read by its
        // draw): no pass looks at it, and the same texture's view in a
        // slot shaders pick by index says what it says.
        let placed_view = match view {
            Some(View::Placed(false, resource, desc))
                if resource[0] != 1 && !self.tabled_lately(index, crate::frame::current()) =>
            {
                // (And the level the view starts at: word 4 of a texture
                // view's description, after format, dimension, mapping
                // and a pad.)
                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let held = crate::resource::placed_bytes_from(resource, crate::resource::first_mip(desc));
                Some((resource, at, desc[4], held.map_or(u64::MAX, |held| at.saturating_add(held))))
            }
            _ => None,
        };
        // (Under the slot's lock, as every write of it: whether it is in
        // `spanned` changes only here.)
        let in_spans = |index: u32| {
            let bit = 1u64 << (index % 64);
            self.spanned.0.get(index as usize / 64).is_none_or(|w| w.load(std::sync::atomic::Ordering::Acquire) & bit != 0)
        };
        let stale = if placed_view.is_none() && !in_spans(index) && spans_quick() {
            SPANS_QUICK[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Vec::new()
        } else {
            use std::sync::atomic::Ordering::Relaxed;
            SPANS_QUICK[1].fetch_add(1, Relaxed);
            let mut placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            let span = placed_view.and_then(|(resource, start, first, held)| {
                Some((start, start.saturating_add(placed.bytes(resource)?), first, held))
            });
            match span {
                Some((start, end, first, held)) => {
                    SPANNED[0].fetch_min(start, Relaxed);
                    SPANNED[1].fetch_max(end, Relaxed);
                    placed.rule = stale_rule();
                    self.spanned.put(index);
                    let stale = placed.note(index, start, end, !seen);
                    placed.shows(index, first, held);
                    // (Under the lock of `placed`: a later write of one of
                    // them comes by here before it makes the slot.)
                    stale.into_iter().map(|slot| (slot, self.made.get(slot).unwrap_or(0))).collect()
                }
                None => {
                    placed.forget(index);
                    self.spanned.remove(index);
                    Vec::new()
                }
            }
        };
        if !stale.is_empty() {
            STALE[0].fetch_add(stale.len() as u64, std::sync::atomic::Ordering::Relaxed);
            // Only the ones the queue may hold.
            let queued: Vec<u32> = stale.iter().map(|&(slot, _)| slot).filter(|&slot| self.queued(slot) != Some(false)).collect();
            if queued.is_empty() {
                not_taken(super::queue_site::STALE);
            } else {
                self.remove_queued_slots(super::queue_site::STALE, queued);
            }
        }
        let (stride, kind) = view.map_or((None, 0), view_stride_and_kind);
        self.write_stride(index, stride.unwrap_or(0) | kind);
        if view.is_none() {
            self.write_tag_base(index, [0, 0]);
        }
        let was = if stride.is_some() {
            self.buffers.put(index);
            true
        } else {
            self.buffers.remove(index)
        };
        if was {
            self.changed.put(index);
        }
        stale
    }

    /// Writes `word` (stride | format kind) for view-heap slot `index` into
    /// the host's [`victory_shader::emit::SLOT_STRIDES`] table.
    #[inline]
    fn write_stride(&self, index: u32, word: u32) {
        if let Some((_, _, data)) = &self.strides
            && index < victory_shader::emit::SLOT_STRIDES_COUNT
        {
            // SAFETY: inside the mapping; shaders read it while we write (a
            // single aligned dword: either value is one the slot had, and
            // dynamic slots are exclusively owned until submission finishes).
            unsafe { (*data as *mut u32).add(index as usize).write_volatile(word) };
        }
    }

    /// Writes `[word0, view_offset_bytes]` for view-heap slot `index` into
    /// the host's [`victory_shader::emit::SLOT_TAG_BASES`] table (no-op when
    /// `VICTORY_WRITE_TAG` is off).
    #[inline]
    fn write_tag_base(&self, index: u32, info: [u32; 2]) {
        if let Some((_, _, data)) = &self.tag_bases
            && index < victory_shader::emit::SLOT_STRIDES_COUNT
        {
            // SAFETY: inside the `SLOT_STRIDES_COUNT * 8` byte mapping.
            unsafe {
                let dst = (*data as *mut u32).add(index as usize * 2);
                dst.write_volatile(info[0]);
                dst.add(1).write_volatile(info[1]);
            }
        }
    }

    /// Identity of this host heap instance (see [`release`]).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Dynamic immediate-sampler descriptor table pool for this sampler heap.
    pub(crate) fn sampler_pool(&self) -> Option<&SamplerTablePool> {
        self.sampler_pool.as_ref()
    }

    /// Makes slot `index` (a dynamic one) from `view`; a null view if the
    /// host cannot.
    #[cfg(test)]
    pub(crate) fn make_at(&self, index: u32, view: &View) {
        if let Some(old) = self.make_at_inner(index, view) {
            crate::host::retire_resource(old);
        }
    }

    /// As [`HostHeap::make_at`], deferring replaced COM resource retirement
    /// into `batch`.
    pub(crate) fn make_at_into(&self, index: u32, view: &View, batch: &mut TableBatch) {
        if let Some(old) = self.make_at_inner(index, view) {
            batch.retired.push(old);
        }
    }

    fn make_at_inner(&self, index: u32, view: &View) -> Option<ID3D12Resource> {
        let kept = make_twinned(view, self.at(index), self.twin(index));
        if kept.is_none() {
            null_for(view, self.at(index));
        }
        self.put(index);
        self.twin_made(index, kept.is_some() && twinned(view));
        self.write_stride(index, if kept.is_some() { view_stride_word(view) } else { 0 });
        self.write_tag_base(index, if kept.is_some() { view_tag_info(view) } else { [0, 0] });
        self.replace_kept(index, kept.flatten())
    }

    /// Makes slot `index` (a dynamic one) the view the record `words` names,
    /// from this thread's descriptor of it if the recording `recording` has
    /// made one, else as [`HostHeap::make_at`] does, and keeps that
    /// ([`ListViews`]). What is known of the record in this recording;
    /// `None` (the slot is not made): not a view kept so.
    #[allow(dead_code)]
    pub(crate) fn make_listed(&self, recording: u64, words: [u32; 3], index: u32) -> Option<Listed> {
        let mut batch = TableBatch::take();
        let out = self.make_listed_into(recording, words, index, |_| false, &mut batch);
        self.flush_table_batch(&mut batch);
        batch.give_back();
        out.map(|(listed, _)| listed)
    }

    /// As [`HostHeap::make_listed`], queueing descriptor copies and retired
    /// resources into `batch`, and optionally returning pre-resolved
    /// [`ReadableInfo`] within the same thread-local lookup when `need_view`
    /// returns true (avoiding `View::clone()` and global shadow/resource locks).
    pub(crate) fn make_listed_into(
        &self,
        recording: u64,
        words: [u32; 3],
        index: u32,
        need_view: impl FnOnce(Listed) -> bool,
        batch: &mut TableBatch,
    ) -> Option<(Listed, Option<ReadableInfo>)> {
        if self.sampler {
            return None;
        }
        let mode = list_view_mode();
        if matches!(mode, ListViewMode::SharedWithL1 | ListViewMode::SharedNoL1) {
            let key = ListViewKey(words);
            let twins = self.twins.get(index as usize).is_some();
            let use_l1 = mode == ListViewMode::SharedWithL1;
            let cur_frame = crate::frame::current();
            let mut need_view = Some(need_view);
            // Phase I1c: 100% lock-free 2-way L1 cache via `Arc<SharedEntry>`.
            // Serves BOTH `wants_view` and `slot_kept_matches == false` directly
            // from L1 with ZERO `RwLock` and ZERO `HashMap` lookups!
            if use_l1 {
                let bgen = crate::shadow::buffer_views_gen();
                let tgen = crate::resource::host_views_gen();
                let l1_res = THREAD_VIEW_L1.with(|cell| {
                    let mut l1 = cell.borrow_mut();
                    let (entry, listed) = l1.lookup(key, recording, bgen, tgen)?;
                    LIST_VIEW_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    LIST_VIEW_STATS[6].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    entry.touch_frame(cur_frame);
                    #[cfg(feature = "diagnostics")]
                    if let Some(written) = self.written.get(index as usize) {
                        written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
                    }
                    batch.pin(&entry.chunk);
                    batch.dsts.push(self.cpu(index));
                    batch.srcs.push(entry.slot_main);
                    if entry.twin && twins {
                        #[cfg(feature = "diagnostics")]
                        if let Some(written) = self.written.get((self.raw + index) as usize) {
                            written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
                        }
                        batch.twin_dsts.push(self.cpu(self.raw + index));
                        batch.twin_srcs.push(entry.slot_twin);
                        self.twins[index as usize].store(true, std::sync::atomic::Ordering::Relaxed);
                    } else {
                        self.clear_twin_into(index, batch);
                    }
                    self.write_stride(index, entry.stride_word);
                    self.write_tag_base(index, entry.tag_info);
                    if !self.slot_kept_matches(index, entry.kept_raw)
                        && let Some(old) = self.replace_kept_ref(index, entry.kept.as_ref())
                    {
                        batch.retired.push(old);
                    }
                    let info = need_view.take().expect("need_view once")(listed)
                        .then(|| entry.readable.clone());
                    Some((listed, info))
                });
                if let Some(hit) = l1_res {
                    return Some(hit);
                }
            }
            let entry = SharedViewPool::global().get_or_make(key)?;
            let listed = THREAD_LISTED
                .with(|tl| tl.borrow_mut().get(recording, key))
                .unwrap_or(Listed {
                    kind: entry.kind,
                    texture: entry.texture,
                    ready: (0, 0, false),
                    tabled: None,
                });
            #[cfg(feature = "diagnostics")]
            if let Some(written) = self.written.get(index as usize) {
                written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
            }
            batch.pin(&entry.chunk);
            batch.dsts.push(self.cpu(index));
            batch.srcs.push(entry.slot_main);
            if entry.twin && twins {
                #[cfg(feature = "diagnostics")]
                if let Some(written) = self.written.get((self.raw + index) as usize) {
                    written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
                }
                batch.twin_dsts.push(self.cpu(self.raw + index));
                batch.twin_srcs.push(entry.slot_twin);
                self.twins[index as usize].store(true, std::sync::atomic::Ordering::Relaxed);
            } else {
                self.clear_twin_into(index, batch);
            }
            self.write_stride(index, entry.stride_word);
            self.write_tag_base(index, entry.tag_info);
            if !self.slot_kept_matches(index, entry.kept_raw)
                && let Some(old) = self.replace_kept_ref(index, entry.kept.as_ref())
            {
                batch.retired.push(old);
            }
            let info = need_view.take().expect("need_view once")(listed)
                .then(|| entry.readable.clone());
            if use_l1 {
                THREAD_VIEW_L1.with(|cell| {
                    cell.borrow_mut().insert_entry(key, recording, entry, listed);
                });
            }
            return Some((listed, info));
        }
        let persist = mode == ListViewMode::PerThreadPersist;
        LIST_VIEWS.with(|views| {
            let mut views = views.borrow_mut();
            if views.is_none() {
                *views = Some(ListViews::new()?);
            }
            let views = views.as_mut()?;
            if !persist {
                if views.recording != recording {
                    self.flush_table_batch(batch);
                    views.recording = recording;
                    views.buffers.clear();
                    views.textures.clear();
                }
            } else {
                let bgen = crate::shadow::buffer_views_gen();
                if views.buffer_gen != bgen {
                    self.flush_table_batch(batch);
                    views.buffer_gen = bgen;
                    views.buffers.clear();
                    LIST_VIEW_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                let tgen = crate::resource::host_views_gen();
                if views.texture_gen != tgen {
                    self.flush_table_batch(batch);
                    views.texture_gen = tgen;
                    views.textures.clear();
                    LIST_VIEW_STATS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                views.recording = recording;
            }
            let twins = self.twins.get(index as usize).is_some();
            let views_start = views.start;
            let views_step = views.step;
            let key = ListViewKey(words);
            let made: &mut ListView = if let Some(m) = views.buffers.get_mut(&key) {
                LIST_VIEW_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if m.recording != recording {
                    m.recording = recording;
                    m.listed.ready = (0, 0, false);
                    m.listed.tabled = None;
                }
                m
            } else if let Some(m) = views.textures.get_mut(&key) {
                LIST_VIEW_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if m.recording != recording {
                    m.recording = recording;
                    m.listed.ready = (0, 0, false);
                    m.listed.tabled = None;
                }
                m
            } else {
                LIST_VIEW_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let view = super::view_at(words[1], words[2])?;
                // (Constant buffers bypass `ListViews` via the O(1) fast path.)
                if matches!(view, View::Constant(..)) {
                    return None;
                }
                let is_tex = is_texture_view(&view);
                let (map, slot_base) = if is_tex {
                    (&mut views.textures, ListViews::HALF_SLOTS)
                } else {
                    (&mut views.buffers, 0u32)
                };
                let stride = if raw_twins_enabled() { 2 } else { 1 };
                if stride * map.len() as u32 >= ListViews::HALF_SLOTS {
                    if !persist {
                        return None;
                    }
                    // Flush any queued descriptor copies referencing old slots in
                    // this partition before recycling the partition from slot 0.
                    self.flush_table_batch(batch);
                    map.clear();
                    LIST_VIEW_STATS[if is_tex { 5 } else { 4 }]
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                let next_at = slot_base + stride * map.len() as u32;
                let twin = stride == 2 && twinned(&view);
                let slot_main = D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: views_start + next_at as usize * views_step,
                };
                let slot_twin = D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: views_start + (next_at + 1) as usize * views_step,
                };
                let kept = make_twinned_cpu(&view, slot_main, twin.then_some(slot_twin))?;
                let stride_word = view_stride_word(&view);
                let tag_info = view_tag_info(&view);
                let listed = Listed {
                    kind: crate::draw::view_kind(&view),
                    texture: is_tex,
                    ready: (0, 0, false),
                    tabled: None,
                };
                map.entry(key).or_insert(ListView {
                    recording,
                    view,
                    at: next_at,
                    twin,
                    stride_word,
                    tag_info,
                    kept,
                    listed,
                })
            };
            #[cfg(feature = "diagnostics")]
            if let Some(written) = self.written.get(index as usize) {
                written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
            }
            batch.dsts.push(self.cpu(index));
            batch.srcs.push(D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: views_start + made.at as usize * views_step,
            });
            if made.twin && twins {
                #[cfg(feature = "diagnostics")]
                if let Some(written) = self.written.get((self.raw + index) as usize) {
                    written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
                }
                batch.twin_dsts.push(self.cpu(self.raw + index));
                batch.twin_srcs.push(D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: views_start + (made.at + 1) as usize * views_step,
                });
                self.twins[index as usize].store(true, std::sync::atomic::Ordering::Relaxed);
            } else {
                self.clear_twin(index);
            }
            self.write_stride(index, made.stride_word);
            self.write_tag_base(index, made.tag_info);
            if let Some(old) = self.replace_kept_ref(index, made.kept.as_ref()) {
                batch.retired.push(old);
            }
            let info = need_view(made.listed).then(|| ReadableInfo::resolve(&made.view));
            Some((made.listed, info))
        })
    }

    /// Executes all queued [`ListViews`] / [`SharedViewPool`] descriptor copies
    /// in a single D3D12 call with contiguous destination ranges (`main` then
    /// `twin`) and retires all replaced slot resources under one `RETIRED` lock.
    pub(crate) fn flush_table_batch(&self, batch: &mut TableBatch) {
        let total = batch.dsts.len() + batch.twin_dsts.len();
        if total > 0 {
            if let Some(host) = host() {
                if total == 1 {
                    let (dst, src) = if !batch.dsts.is_empty() {
                        (batch.dsts[0], batch.srcs[0])
                    } else {
                        (batch.twin_dsts[0], batch.twin_srcs[0])
                    };
                    // SAFETY: valid descriptor handles in our heaps.
                    unsafe {
                        host.device.CopyDescriptorsSimple(
                            1,
                            dst,
                            src,
                            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        );
                    }
                } else {
                    batch.dst_ranges.clear();
                    batch.dst_sizes.clear();
                    let step = self.step as usize;
                    pack_contiguous_dsts(&batch.dsts, step, &mut batch.dst_ranges, &mut batch.dst_sizes);
                    pack_contiguous_dsts(&batch.twin_dsts, step, &mut batch.dst_ranges, &mut batch.dst_sizes);
                    batch.srcs.extend_from_slice(&batch.twin_srcs);
                    // SAFETY: `dst_ranges`/`dst_sizes` sum to `batch.srcs.len()` valid
                    // single-descriptor source handles (`None` source sizes = length 1 each).
                    unsafe {
                        host.device.CopyDescriptors(
                            batch.dst_ranges.len() as u32,
                            batch.dst_ranges.as_ptr(),
                            Some(batch.dst_sizes.as_ptr()),
                            batch.srcs.len() as u32,
                            batch.srcs.as_ptr(),
                            None,
                            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        );
                    }
                }
            }
            batch.dsts.clear();
            batch.srcs.clear();
            batch.twin_dsts.clear();
            batch.twin_srcs.clear();
            batch.dst_ranges.clear();
            batch.dst_sizes.clear();
        }
        batch.clear_pinned();
        if !batch.retired.is_empty() {
            crate::host::retire_resources_from(&mut batch.retired);
        }
    }

    /// As [`HostHeap::copy_to`], from the slot `from`, which the card does not
    /// see.
    #[allow(dead_code)]
    fn copy_from(&self, to: u32, from: D3D12_CPU_DESCRIPTOR_HANDLE) {
        #[cfg(feature = "diagnostics")]
        if let Some(written) = self.written.get(to as usize) {
            written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
        }
        let Some(host) = host() else { return };
        // SAFETY: a slot of our heap, and one of this thread's heap.
        unsafe { host.device.CopyDescriptorsSimple(1, self.cpu(to), from, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    }

    /// Makes slot `index` read nothing: a null view, or a plain sampler.
    pub(crate) fn make_null(&self, index: u32) {
        if let Some(old) = self.make_null_inner(index) {
            crate::host::retire_resource(old);
        }
    }

    /// As [`HostHeap::make_null`], queueing the null descriptor copy, twin
    /// clear, and replaced COM resource retirement into `batch`.
    pub(crate) fn make_null_into(&self, index: u32, batch: &mut TableBatch) {
        if !self.sampler
            && let Some(src) = null_descriptor_handle(1)
        {
            #[cfg(feature = "diagnostics")]
            if let Some(written) = self.written.get(index as usize) {
                written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
            }
            batch.dsts.push(self.cpu(index));
            batch.srcs.push(src);
            self.write_stride(index, 0);
            self.write_tag_base(index, [0, 0]);
            self.clear_twin_into(index, batch);
            if !self.slot_kept_matches(index, 0)
                && let Some(old) = self.replace_kept(index, None)
            {
                batch.retired.push(old);
            }
            return;
        }
        if let Some(old) = self.make_null_inner(index) {
            batch.retired.push(old);
        }
    }

    /// As [`HostHeap::clear_twin`], queueing the null raw-twin copy into `batch`.
    #[inline]
    fn clear_twin_into(&self, index: u32, batch: &mut TableBatch) {
        if let Some(made) = self.twins.get(index as usize)
            && made.swap(false, std::sync::atomic::Ordering::Relaxed)
        {
            if let Some(src) = null_descriptor_handle(0) {
                #[cfg(feature = "diagnostics")]
                if let Some(written) = self.written.get((self.raw + index) as usize) {
                    written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
                }
                batch.twin_dsts.push(self.cpu(self.raw + index));
                batch.twin_srcs.push(src);
            } else {
                null_buffer_view(self.at(self.raw + index));
                self.put(self.raw + index);
            }
        }
    }

    fn make_null_inner(&self, index: u32) -> Option<ID3D12Resource> {
        if self.sampler {
            self.null_sampler(index);
        } else {
            null_view(self.at(index));
            self.put(index);
            self.write_stride(index, 0);
            self.write_tag_base(index, [0, 0]);
        }
        self.clear_twin(index);
        self.replace_kept(index, None)
    }

    /// Where the raw twin of slot `index` is made.
    fn twin(&self, index: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        (index < self.twins.len() as u32).then(|| staged(self.sampler, 1).unwrap_or_else(|| self.cpu(self.raw + index)))
    }

    /// The raw twin of slot `index` was made by this thread ([`make_twinned`]),
    /// or is a null view if it was not.
    fn twin_made(&self, index: u32, made: bool) {
        if !made {
            return self.clear_twin(index);
        }
        if let Some(shown) = self.twins.get(index as usize) {
            self.put_twin(index);
            shown.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// The raw twin of slot `index` is a null view again.
    fn clear_twin(&self, index: u32) {
        if let Some(made) = self.twins.get(index as usize)
            && made.swap(false, std::sync::atomic::Ordering::Relaxed)
        {
            null_buffer_view(self.at(self.raw + index));
            self.put(self.raw + index);
        }
    }

    /// Slot `index` now views `resource` (or nothing of the host's).
    fn keep(&self, index: u32, resource: Option<ID3D12Resource>) {
        // A running submission may still read the old resource through
        // this slot.
        if let Some(old) = self.replace_kept(index, resource) {
            crate::host::retire_resource(old);
        }
    }

    #[inline]
    fn kept_slot(&self, index: u32) -> Option<&Mutex<Option<ID3D12Resource>>> {
        let idx = index as usize;
        if idx < self.kept.len() {
            Some(&self.kept[idx])
        } else {
            self.kept_dynamic.get(idx - self.kept.len()).map(|s| &s.0)
        }
    }

    /// Replaces slot `index`'s retained resource and returns the old one if it
    /// differed by raw COM pointer.
    fn replace_kept(&self, index: u32, resource: Option<ID3D12Resource>) -> Option<ID3D12Resource> {
        use windows::core::Interface;
        let new_raw = resource.as_ref().map_or(0, |r| Interface::as_raw(r) as usize);
        if self.kept_raw.get(index as usize).is_some_and(|a| a.load(std::sync::atomic::Ordering::Acquire) == new_raw) {
            return None;
        }
        let slot = self.kept_slot(index)?;
        let mut slot = slot.lock().unwrap_or_else(|e| e.into_inner());
        // The same again: nothing to retire.
        if slot.as_ref().map_or(0, |r| Interface::as_raw(r) as usize) == new_raw {
            return None;
        }
        self.kept_raw[index as usize].store(new_raw, std::sync::atomic::Ordering::Release);
        std::mem::replace(&mut *slot, resource)
    }

    /// Lock-free check whether slot `index` already holds the exact raw COM
    /// resource pointer `raw` (`0` for `None`), allowing [`SharedViewPool`] and
    /// [`ThreadViewL1`] hits to skip COM `AddRef`/`Release` and slot locking.
    #[inline]
    pub(crate) fn slot_kept_matches(&self, index: u32, raw: usize) -> bool {
        self.kept_raw
            .get(index as usize)
            .is_some_and(|a| a.load(std::sync::atomic::Ordering::Acquire) == raw)
    }

    /// Lock-free read of the raw COM resource pointer currently retained by slot `index`.
    #[inline]
    pub(crate) fn slot_kept_raw(&self, index: u32) -> usize {
        self.kept_raw
            .get(index as usize)
            .map_or(0, |a| a.load(std::sync::atomic::Ordering::Acquire))
    }

    /// As [`HostHeap::replace_kept`], taking a borrowed reference so matching
    /// slots skip COM `AddRef`/`Release` and the slot lock completely.
    fn replace_kept_ref(&self, index: u32, resource: Option<&ID3D12Resource>) -> Option<ID3D12Resource> {
        use windows::core::Interface;
        let new_raw = resource.map_or(0, |r| Interface::as_raw(r) as usize);
        if self.kept_raw.get(index as usize).is_some_and(|a| a.load(std::sync::atomic::Ordering::Acquire) == new_raw) {
            return None;
        }
        let slot = self.kept_slot(index)?;
        let mut slot = slot.lock().unwrap_or_else(|e| e.into_inner());
        if slot.as_ref().map_or(0, |r| Interface::as_raw(r) as usize) == new_raw {
            return None;
        }
        self.kept_raw[index as usize].store(new_raw, std::sync::atomic::Ordering::Release);
        std::mem::replace(&mut *slot, resource.cloned())
    }

    /// What slot `index` views.
    fn kept_in(&self, index: u32) -> Option<ID3D12Resource> {
        self.kept_slot(index)?.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view of `len` bytes
    /// of `buffer` from byte `offset` (a multiple of 16): a root SRV with a
    /// size, whose reads past it return zeros instead of reaching whatever
    /// the host placed after the buffer.
    pub(crate) fn raw_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let Some(range) = raw_view_range(buffer, offset, len, &RAW_SRV_CUTS) else {
            self.null_raw_at(index);
            return;
        };
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: range.first,
                    NumElements: range.elements,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device
                .CreateShaderResourceView(buffer, Some(&desc), self.at(index))
        };
        self.put(index);
        // (Bound by its handle, not read by index.)
        self.clear_twin(index);
        self.write_stride(index, 1);
        self.write_tag_base(index, [0, 0]);
        self.keep(index, Some(buffer.clone()));
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view that reads
    /// zeros.
    pub(crate) fn null_raw_at(&self, index: u32) {
        null_buffer_view(self.at(index));
        self.put(index);
        self.clear_twin(index);
        self.write_stride(index, 0);
        self.write_tag_base(index, [0, 0]);
        self.keep(index, None);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// `len` bytes of `buffer` from byte `offset` (a multiple of 16): a
    /// root UAV with a size, whose accesses past it do nothing instead of
    /// reaching whatever the host placed after the buffer.
    pub(crate) fn raw_uav_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let Some(range) = raw_view_range(buffer, offset, len, &RAW_UAV_CUTS) else {
            self.null_raw_uav_at(index);
            return;
        };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: range.first,
                    NumElements: range.elements,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device.CreateUnorderedAccessView(
                buffer,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.at(index),
            )
        };
        self.put(index);
        self.clear_twin(index);
        self.write_stride(index, 1);
        self.write_tag_base(index, [0, 0]);
        self.keep(index, Some(buffer.clone()));
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// nothing: reads give zeros, writes are dropped.
    pub(crate) fn null_raw_uav_at(&self, index: u32) {
        let Some(host) = host() else { return };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 1,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.at(index),
            )
        };
        self.put(index);
        self.clear_twin(index);
        self.write_stride(index, 0);
        self.write_tag_base(index, [0, 0]);
        self.keep(index, None);
    }

    /// The shader-visible handle of slot `index`.
    pub(crate) fn gpu_handle(&self, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        // SAFETY: a live shader-visible heap.
        let start = unsafe { self.heap.GetGPUDescriptorHandleForHeapStart().ptr };
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: start + u64::from(index) * u64::from(self.step),
        }
    }

    /// Makes slot `index` (a dynamic one) a constant buffer view of host
    /// memory, `size` bytes at `gpu` of `buffer`, which the slot holds.
    ///
    /// The list holds it too, until it is reset; the slot shows it until it
    /// is made again, and a shader that picks the slot by an index it
    /// computes from wrong data reads it through there. The list's scratch
    /// chunks go back to the pool and are freed past its limit: session n02
    /// lost the device to a page fault in the memory of three freed ones.
    /// `VICTORY_SLOT_HOLDS=0`: only the list holds it, as before.
    pub(crate) fn constant_at(&self, index: u32, buffer: &ID3D12Resource, gpu: u64, size: u32) {
        if let Some(old) = self.constant_at_inner(index, buffer, None, gpu, size) {
            crate::host::retire_resource(old);
        }
    }

    /// Writes a CBV directly into dynamic slot `index` (`index >= self.count`)
    /// with zero staging heap and zero `CopyDescriptors` double-copy: dynamic
    /// slots belong exclusively to the open recording list until submission,
    /// so no GPU reader can observe a torn descriptor write. Falls back to
    /// [`HostHeap::constant_at_inner`] for title-visible slots (`index < self.count`).
    pub(crate) fn constant_at_batched(
        &self,
        index: u32,
        buffer: &ID3D12Resource,
        buffer_gpu: Option<u64>,
        gpu: u64,
        size: u32,
        batch: &mut TableBatch,
    ) {
        if self.sampler || index < self.count {
            if let Some(old) = self.constant_at_inner(index, buffer, buffer_gpu, gpu, size) {
                batch.retired.push(old);
            }
            return;
        }
        let Some(host) = host() else {
            return;
        };
        static HOLDS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let holds = *HOLDS.get_or_init(|| std::env::var_os("VICTORY_SLOT_HOLDS").is_none_or(|v| v != "0"));
        let bytes = constant_bytes(size);
        let raw_cbv = victory_shader::emit::table_cbv_raw();
        if raw_cbv {
            if bytes > 0 {
                // SAFETY: live buffer holding `[gpu, gpu + bytes)`.
                let base = buffer_gpu.unwrap_or_else(|| unsafe { buffer.GetGPUVirtualAddress() });
                let first = (gpu - base) / 4;
                let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV {
                            FirstElement: first,
                            NumElements: bytes / 4,
                            StructureByteStride: 0,
                            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                        },
                    },
                };
                // SAFETY: dynamic slot `index >= self.count` exclusively owned by this
                // unsubmitted recording list; valid GPU address.
                unsafe { host.device.CreateShaderResourceView(buffer, Some(&raw), self.cpu(index)) };
                #[cfg(feature = "diagnostics")]
                if let Some(written) = self.written.get(index as usize) {
                    written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
                }
                if (index as usize) < self.twins.len() {
                    // SAFETY: dynamic raw-twin slot exclusively owned by this recording list.
                    unsafe { host.device.CreateShaderResourceView(buffer, Some(&raw), self.cpu(self.raw + index)) };
                    #[cfg(feature = "diagnostics")]
                    if let Some(written) = self.written.get((self.raw + index) as usize) {
                        written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
                    }
                    self.twins[index as usize].store(true, std::sync::atomic::Ordering::Relaxed);
                } else {
                    self.clear_twin_into(index, batch);
                }
            } else {
                null_buffer_view(self.cpu(index));
                self.clear_twin_into(index, batch);
            }
            self.write_stride(index, 16);
        } else {
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: gpu,
                SizeInBytes: bytes,
            };
            // SAFETY: dynamic slot `index >= self.count` exclusively owned by this
            // unsubmitted recording list; valid GPU address.
            unsafe { host.device.CreateConstantBufferView(Some(&desc), self.cpu(index)) };
            #[cfg(feature = "diagnostics")]
            if let Some(written) = self.written.get(index as usize) {
                written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
            }
            if (index as usize) < self.twins.len() && bytes > 0 {
                // SAFETY: live buffer holding `[gpu, gpu + bytes)`.
                let base = buffer_gpu.unwrap_or_else(|| unsafe { buffer.GetGPUVirtualAddress() });
                let first = (gpu - base) / 4;
                let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV {
                            FirstElement: first,
                            NumElements: bytes / 4,
                            StructureByteStride: 0,
                            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                        },
                    },
                };
                // SAFETY: dynamic raw-twin slot exclusively owned by this recording list.
                unsafe { host.device.CreateShaderResourceView(buffer, Some(&raw), self.cpu(self.raw + index)) };
                #[cfg(feature = "diagnostics")]
                if let Some(written) = self.written.get((self.raw + index) as usize) {
                    written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
                }
                self.twins[index as usize].store(true, std::sync::atomic::Ordering::Relaxed);
            } else {
                self.clear_twin_into(index, batch);
            }
            self.write_stride(index, 0);
        }
        self.write_tag_base(index, [0, 0]);
        let new_raw = if holds {
            use windows::core::Interface;
            Interface::as_raw(buffer) as usize
        } else {
            0
        };
        if !self.slot_kept_matches(index, new_raw)
            && let Some(old) = self.replace_kept_ref(index, holds.then_some(buffer))
        {
            batch.retired.push(old);
        }
    }

    /// Writes a Raw SRV (`D3D12_BUFFER_SRV_FLAG_RAW`) for a `View::Constant`
    /// directly into dynamic slot `index` (`index >= self.count`) with zero
    /// staging heap, zero `CopyDescriptors`, zero `GetDesc()`, and zero
    /// `SharedViewPool` contention. Returns `false` if the range is invalid.
    pub(crate) fn raw_cbv_at_batched(
        &self,
        index: u32,
        shadow: &crate::shadow::Shadow,
        offset: u64,
        bytes: u64,
        batch: &mut TableBatch,
    ) -> bool {
        use windows::core::Interface;
        if self.sampler || index < self.count {
            return false;
        }
        let Some(range) = raw_view_range_width(shadow.width(), offset, bytes, &RAW_SRV_CUTS) else {
            return false;
        };
        let Some(host) = host() else {
            return false;
        };
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: range.first,
                    NumElements: range.elements,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: dynamic slot `index >= self.count` exclusively owned by this
        // unsubmitted recording list; `range` validated against `shadow.width()`.
        unsafe { host.device.CreateShaderResourceView(&shadow.buffer, Some(&desc), self.cpu(index)) };
        #[cfg(feature = "diagnostics")]
        if let Some(written) = self.written.get(index as usize) {
            written.store(crate::host::coarse_ms() as u32, Ordering::Relaxed);
        }
        if (index as usize) < self.twins.len() {
            // SAFETY: dynamic raw-twin slot exclusively owned by this recording list.
            unsafe {
                host.device.CreateShaderResourceView(
                    &shadow.buffer,
                    Some(&desc),
                    self.cpu(self.raw + index),
                );
            }
            #[cfg(feature = "diagnostics")]
            if let Some(written) = self.written.get((self.raw + index) as usize) {
                written.store(crate::host::coarse_ms() as u32, Ordering::Relaxed);
            }
            self.twins[index as usize].store(true, Ordering::Relaxed);
        } else {
            self.clear_twin_into(index, batch);
        }
        self.write_stride(index, 16);
        self.write_tag_base(index, [0, 0]);
        let new_raw = Interface::as_raw(&shadow.buffer) as usize;
        if !self.slot_kept_matches(index, new_raw)
            && let Some(old) = self.replace_kept_ref(index, Some(&shadow.buffer))
        {
            batch.retired.push(old);
        }
        true
    }

    /// Writes a scratch-backed constant buffer (Raw SRV when `table_cbv_raw`)
    /// into a title-visible slot `index < self.count`, invalidating `quick`/`made`
    /// so subsequent frames never alias the scratch slice.
    pub(crate) fn constant_at_title_slot(
        &self,
        index: u32,
        buffer: &ID3D12Resource,
        buffer_gpu: Option<u64>,
        gpu: u64,
        size: u32,
    ) {
        if self.sampler || index >= self.count {
            return;
        }
        let stale = {
            let _held = self.made.lock(index);
            let shown = self.made.get(index).unwrap_or(0);
            let stale = if shown == 0 || !super::is_constant_key(shown) {
                self.note_buffer(index, None, true)
            } else {
                Vec::new()
            };
            self.quick_is(index, 0);
            self.made.set(index, 0);
            if let Some(old) = self.constant_at_inner(index, buffer, buffer_gpu, gpu, size) {
                crate::host::retire_resource(old);
            }
            stale
        };
        if !stale.is_empty() {
            self.unmake_stale(index, stale);
        }
    }

    /// Ultra-fast persistent-slot mirroring for `View::Constant` under
    /// `VICTORY_TABLE_CBV_RAW=1`:
    /// - Reuses cached `shadow.width()` (zero `GetDesc()` COM calls)
    /// - Bypasses `note_buffer` / texture queue / `placed` spans / `self.buffers`
    ///   whenever the slot already held a constant buffer (99.9% of ring CBVs)
    /// - Issues ONE `CreateShaderResourceView` via staging (sharing the staged
    ///   descriptor for `raw_views` twin copy when enabled)
    /// - Skips `kept` Mutex & COM AddRef/Release via `slot_kept_matches`.
    pub(crate) fn mirror_raw_cbv(
        &self,
        index: u32,
        words: [u32; 3],
        shadow: &crate::shadow::Shadow,
        offset: u64,
        bytes: u64,
    ) -> bool {
        use windows::core::Interface;
        if self.sampler || index >= self.count {
            return false;
        }
        let key = u64::from(words[2]) << 32 | u64::from(words[1]);
        let buf_raw = Interface::as_raw(&shadow.buffer) as usize;
        if quick_mirror()
            && self.quick.get(index as usize).is_some_and(|k| k.load(Ordering::Acquire) == key)
            && self.slot_kept_matches(index, buf_raw)
        {
            return true;
        }
        let Some(range) = raw_view_range_width(shadow.width(), offset, bytes, &RAW_SRV_CUTS) else {
            return false;
        };
        let Some(host) = host() else {
            return false;
        };
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: range.first,
                    NumElements: range.elements,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        let held = self.made.lock(index);
        let shown = self.made.get(index).unwrap_or(0);
        if shown == key && self.slot_kept_matches(index, buf_raw) {
            return true;
        }
        let was_cbv = shown != 0 && super::is_constant_key(shown);
        let stale = if !was_cbv {
            self.note_buffer(index, None, true)
        } else {
            Vec::new()
        };
        self.quick_is(index, 0);
        self.made.set(index, key);
        if self.twin(index).is_some() {
            let at = self.at(index);
            // SAFETY: `range` was validated against `shadow.width()`; `at` is our
            // CPU staging slot.
            unsafe { host.device.CreateShaderResourceView(&shadow.buffer, Some(&desc), at) };
            self.put(index);
            if let Some(from) = staged(false, 0) {
                #[cfg(feature = "diagnostics")]
                if let Some(written) = self.written.get((self.raw + index) as usize) {
                    written.store(crate::host::coarse_ms() as u32, Ordering::Relaxed);
                }
                // SAFETY: `from` holds the identical Raw SRV just built above.
                unsafe {
                    host.device.CopyDescriptorsSimple(
                        1,
                        self.cpu(self.raw + index),
                        from,
                        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    );
                }
            } else {
                // SAFETY: direct write to raw twin slot.
                unsafe {
                    host.device.CreateShaderResourceView(
                        &shadow.buffer,
                        Some(&desc),
                        self.cpu(self.raw + index),
                    );
                }
            }
            self.twins[index as usize].store(true, Ordering::Relaxed);
        } else {
            // NVIDIA (`raw == 0`): write the Raw SRV directly into the
            // shader-visible slot, skipping staging + `CopyDescriptorsSimple(1)`.
            #[cfg(feature = "diagnostics")]
            if let Some(written) = self.written.get(index as usize) {
                written.store(crate::host::coarse_ms() as u32, Ordering::Relaxed);
            }
            // SAFETY: `range` was validated against `shadow.width()`; `self.cpu(index)`
            // is protected by `self.made.lock(index)`.
            unsafe {
                host.device
                    .CreateShaderResourceView(&shadow.buffer, Some(&desc), self.cpu(index));
            }
        }
        if !was_cbv {
            self.write_stride(index, 16);
            self.write_tag_base(index, [0, 0]);
        }
        if !self.slot_kept_matches(index, buf_raw)
            && let Some(old) = self.replace_kept_ref(index, Some(&shadow.buffer))
        {
            crate::host::retire_resource(old);
        }
        self.quick_is(index, key);
        drop(held);
        if !stale.is_empty() {
            self.unmake_stale(index, stale);
        }
        true
    }

    /// As [`HostHeap::constant_at`], pushing any replaced resource into `retired`,
    /// reusing a caller-hoisted `buffer_gpu = buffer.GetGPUVirtualAddress()`.
    pub(crate) fn constant_at_retiring_with_base(
        &self,
        index: u32,
        buffer: &ID3D12Resource,
        buffer_gpu: u64,
        gpu: u64,
        size: u32,
        retired: &mut Vec<ID3D12Resource>,
    ) {
        if let Some(old) = self.constant_at_inner(index, buffer, Some(buffer_gpu), gpu, size) {
            retired.push(old);
        }
    }

    fn constant_at_inner(
        &self,
        index: u32,
        buffer: &ID3D12Resource,
        buffer_gpu: Option<u64>,
        gpu: u64,
        size: u32,
    ) -> Option<ID3D12Resource> {
        static HOLDS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let holds = *HOLDS.get_or_init(|| std::env::var_os("VICTORY_SLOT_HOLDS").is_none_or(|v| v != "0"));
        let host = host()?;
        let bytes = constant_bytes(size);
        let raw_cbv = victory_shader::emit::table_cbv_raw();
        let raw_desc = (bytes > 0).then(|| {
            // SAFETY: a live buffer that holds the range.
            let base = buffer_gpu.unwrap_or_else(|| unsafe { buffer.GetGPUVirtualAddress() });
            let first = (gpu - base) / 4;
            D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: first,
                        NumElements: bytes / 4,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            }
        });
        if raw_cbv {
            if let Some(raw) = &raw_desc {
                // SAFETY: a slot of our heap; the memory is the caller's.
                unsafe { host.device.CreateShaderResourceView(buffer, Some(raw), self.at(index)) };
            } else {
                null_buffer_view(self.at(index));
            }
        } else {
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: gpu,
                SizeInBytes: bytes,
            };
            // SAFETY: a slot of our heap; the memory is the caller's.
            unsafe {
                host.device
                    .CreateConstantBufferView(Some(&desc), self.at(index))
            };
        }
        self.put(index);
        // A program that reads it as raw bytes reads its twin.
        let twin = self.twin(index).filter(|_| raw_desc.is_some());
        if let (Some(twin), Some(raw)) = (twin, &raw_desc) {
            // SAFETY: as above, and a slot of our heaps.
            unsafe { host.device.CreateShaderResourceView(buffer, Some(raw), twin) };
        }
        self.twin_made(index, twin.is_some());
        self.write_stride(index, if raw_cbv { 16 } else { 0 });
        self.write_tag_base(index, [0, 0]);
        // After the descriptor: what it showed is let go when nothing shows
        // it any more.
        self.replace_kept_ref(index, holds.then_some(buffer))
    }

    /// Where a descriptor for slot `index` is made, then [`HostHeap::put`]:
    /// a slot of this thread's in a heap the card does not see
    /// ([`staged`]), or the slot itself.
    fn at(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        staged(self.sampler, 0).unwrap_or_else(|| self.cpu(index))
    }

    /// The descriptor this thread made last ([`HostHeap::at`]) goes to slot
    /// `index`.
    fn put(&self, index: u32) {
        self.copy_to(index, 0);
    }

    /// The raw twin this thread made last goes to that of slot `index`.
    fn put_twin(&self, index: u32) {
        if self.twin(index).is_some() {
            self.copy_to(self.raw + index, 1);
        }
    }

    fn copy_to(&self, to: u32, which: u32) {
        #[cfg(feature = "diagnostics")]
        if let Some(written) = self.written.get(to as usize) {
            written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
        }
        let (Some(from), Some(host)) = (staged(self.sampler, which), host()) else {
            return; // made in place
        };
        let kind = if self.sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        // SAFETY: a slot of our heap, and one of this thread's heap slots.
        unsafe { host.device.CopyDescriptorsSimple(1, self.cpu(to), from, kind) };
    }

    fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + index as usize * self.step as usize,
        }
    }

    /// The records last seen of the title's heap, `step` bytes each, held for
    /// threads that compare what they read of its changed pages beside one
    /// another ([`Copied::changes`]; `super::sync_heaps`: the title copies
    /// records into its heap as bytes).
    ///
    /// The page says only that something on it was written, and `mirror`
    /// by itself would take every buffer or placed-texture record on it for
    /// newly written each time (it leaves such a slot unmade until a draw
    /// or a pass uses it): the texture queue's entry for the slot would
    /// start again, and the buffer pass would look at 2,048 slots for one
    /// that changed.
    pub(crate) fn copied_begin(&self, step: usize) -> Copied<'_> {
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        if copied.is_empty() {
            // Nothing there: a slot never looked at that holds nothing is
            // as it was.
            copied.resize(self.count as usize * step, 0);
        }
        let (at, len) = (copied.as_mut_ptr(), copied.len());
        Copied { at, len, step, _held: copied }
    }

    /// Whether new records of draws' tables are left to the draws
    /// (`VICTORY_HEAP_SYNC=all`: every new record is mirrored at once, as
    /// it first was).
    ///
    /// The title builds each draw's tables in its heap by copying records
    /// there as bytes: 60,000 to 210,000 a frame in its world (session
    /// play-1125-0127), 0.9 microseconds each on the submitting thread and
    /// 1.4 more in the buffer pass they were all handed to, 120 to 600 ms
    /// of every frame, and the draws make what they read of them anyway.
    pub(crate) fn copied_waits(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "all"))
    }

    /// Whether a draw read title slot `index` through a table within the
    /// last few frames before `frame` ([`HostHeap::tabled`]): what it holds
    /// is such a draw's to make.
    pub(crate) fn copied_tabled(&self, index: u32, frame: u64) -> bool {
        if !self.copied_waits() {
            return false;
        }
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        stamp != 0 && now.wrapping_sub(stamp) & !TABLED_READ <= COPIED_FRAMES
    }

    /// New records the title copied into slots `slots` in `frame` wait for
    /// the draw that may read them through a table.
    pub(crate) fn copied_wait(&self, frame: u64, slots: Vec<u32>) {
        self.waiting.lock().unwrap_or_else(|e| e.into_inner()).push_back((frame, slots));
    }

    /// The slots that have waited long enough at `frame`
    /// ([`HostHeap::copied_wait`]), each once.
    pub(crate) fn copied_before(&self, frame: u64) -> Vec<u32> {
        let mut waiting = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        while waiting.front().is_some_and(|(written, _)| written + COPIED_GRACE <= frame) {
            out.extend(waiting.pop_front().into_iter().flat_map(|(_, slots)| slots));
        }
        drop(waiting);
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Fast lock-free check whether host slot `index` already mirrors the
    /// validated title record `words` (and has not been rewritten or cleared).
    #[inline]
    pub(crate) fn quick_matches(&self, index: u32, words: [u32; 3]) -> bool {
        if words[0] != VIEW_TAG || !quick_mirror() {
            return false;
        }
        let key = u64::from(words[2]) << 32 | u64::from(words[1]);
        self.quick
            .get(index as usize)
            .is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == key)
    }

    /// Lightweight `note_buffer` equivalent for a buffer view resolved via
    /// `SharedViewPool` (no `View` decode, no `VIEWS`/`PLACED_SHAPES` lock).
    fn note_buffer_direct(&self, index: u32, stride_word: u32, frame: u64) -> Vec<(u32, u64)> {
        if self.sampler {
            return Vec::new();
        }
        self.queue_texture(index, false, true, frame);
        let in_spans = {
            let bit = 1u64 << (index % 64);
            self.spanned
                .0
                .get(index as usize / 64)
                .is_none_or(|w| w.load(std::sync::atomic::Ordering::Acquire) & bit != 0)
        };
        if in_spans || !spans_quick() {
            SPANS_QUICK[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            placed.forget(index);
            self.spanned.remove(index);
        } else {
            SPANS_QUICK[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        self.write_stride(index, stride_word);
        let has_stride = (stride_word & !(victory_shader::emit::VIEW_INTEGER | victory_shader::emit::VIEW_SIGNED)) != 0;
        let was = if has_stride {
            self.buffers.put(index);
            true
        } else {
            self.buffers.remove(index)
        };
        if was {
            self.changed.put(index);
        }
        Vec::new()
    }

    /// Fast path for `table_entry_in_heap` (`0..self.count`): performs a
    /// read-only, lock-free probe of `THREAD_VIEW_L1` (never mutating
    /// `SharedViewPool` or evicting overflow views on miss) to avoid
    /// `mirror_words` + `view_at` + `buffer_copy` + per-slot `CreateSRV`.
    ///
    /// - When `already_matched` is true (`quick_matches(index, words)` held),
    ///   returns `(kind, is_texture, ReadableInfo)` completely lock-free for
    ///   both buffers and textures (verifying `slot_kept_matches` in 1 atomic load).
    /// - When `already_matched` is false and the L1 entry is a buffer
    ///   (`!entry.texture`), copies the pre-built CPU staging descriptor into
    ///   `self.cpu(index)` via `CopyDescriptorsSimple(1)` (zero `CreateSRV`!)
    ///   and updates metadata under `made.lock(index)`.
    /// - Returns `None` on any L1 miss or texture rewrite (`!already_matched &&
    ///   entry.texture`) so callers fall back cleanly to `mirror_words` without
    ///   polluting `SharedViewPool` or `THREAD_VIEW_L1`.
    pub(crate) fn direct_lookup_or_mirror(
        &self,
        index: u32,
        words: [u32; 3],
        frame: u64,
        already_matched: bool,
    ) -> Option<(Option<victory_shader::native::ResourceType>, bool, ReadableInfo)> {
        if self.sampler || index >= self.count || words[0] != VIEW_TAG {
            return None;
        }
        if list_view_mode() != ListViewMode::SharedWithL1 {
            return None;
        }
        let key = ListViewKey(words);
        let bgen = crate::shadow::buffer_views_gen();
        let tgen = crate::resource::host_views_gen();
        let entry = THREAD_VIEW_L1.with(|cell| {
            let mut l1 = cell.borrow_mut();
            l1.lookup_entry_only(key, |e| {
                let expected = if e.texture { tgen } else { bgen };
                e.generation == expected && !e.is_stale()
            })
        })?;
        entry.touch_frame(frame);
        if already_matched {
            if entry.kept_raw != 0 && !self.slot_kept_matches(index, entry.kept_raw) {
                // Underlying host buffer or texture was replaced: fall back to
                // `mirror_words` + `ensure_shows` to refresh the host slot.
                return None;
            }
            return Some((entry.kind, entry.texture, entry.readable.clone()));
        }
        // Only mirror buffers via the fast path; texture rewrites stay on
        // `mirror_words` so `show_new_later` / `FLIPS` / `keep_shown` run intact.
        if entry.texture {
            return None;
        }
        let host = host()?;
        let key64 = u64::from(words[2]) << 32 | u64::from(words[1]);
        let held = self.made.lock(index);
        let shown = self.made.get(index).unwrap_or(0);
        if shown != key64 || (entry.kept_raw != 0 && !self.slot_kept_matches(index, entry.kept_raw)) {
            let stale = self.note_buffer_direct(index, entry.stride_word, frame);
            self.quick_is(index, 0);
            self.made.set(index, key64);
            #[cfg(feature = "diagnostics")]
            if let Some(written) = self.written.get(index as usize) {
                written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
            }
            // SAFETY: `&entry.chunk` keeps `entry.slot_main` live; `self.cpu(index)`
            // is protected by `self.made.lock(index)`.
            let _pin = &entry.chunk;
            unsafe {
                host.device.CopyDescriptorsSimple(
                    1,
                    self.cpu(index),
                    entry.slot_main,
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                );
            }
            if (index as usize) < self.twins.len() {
                if entry.twin {
                    #[cfg(feature = "diagnostics")]
                    if let Some(written) = self.written.get((self.raw + index) as usize) {
                        written.store(
                            crate::host::coarse_ms() as u32,
                            std::sync::atomic::Ordering::Relaxed,
                        );
                    }
                    // SAFETY: `&entry.chunk` keeps `entry.slot_twin` live.
                    unsafe {
                        host.device.CopyDescriptorsSimple(
                            1,
                            self.cpu(self.raw + index),
                            entry.slot_twin,
                            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        );
                    }
                    self.twins[index as usize].store(true, std::sync::atomic::Ordering::Relaxed);
                } else {
                    self.clear_twin(index);
                }
            }
            self.write_tag_base(index, entry.tag_info);
            if !self.slot_kept_matches(index, entry.kept_raw)
                && let Some(old) = self.replace_kept_ref(index, entry.kept.as_ref())
            {
                crate::host::retire_resource(old);
            }
            self.quick_is(index, key64);
            drop(held);
            if !stale.is_empty() {
                self.unmake_stale(index, stale);
            }
        }
        Some((entry.kind, false, entry.readable.clone()))
    }

    /// Re-mirrors `index` if its retained COM resource no longer matches
    /// `expected_buffer` (for example, when a title buffer is unregistered and
    /// a new `Shadow` is later created at the same virtual address for a
    /// `View::Constant` or `View::Placed` slot whose record words did not change).
    #[inline]
    pub(crate) fn ensure_shows(
        &self,
        index: u32,
        handle: u64,
        words: [u32; 3],
        expected_buffer: &ID3D12Resource,
    ) {
        use windows::core::Interface;
        let expected = Interface::as_raw(expected_buffer) as usize;
        if self.slot_kept_matches(index, expected) {
            return;
        }
        {
            let _held = self.made.lock(index);
            if self.slot_kept_matches(index, expected) {
                return;
            }
            self.quick_is(index, 0);
            self.made.set(index, 0);
        }
        let _ = self.mirror_words(index, handle, words, true);
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// if it changed since, and returns the view recorded there. Buffer
    /// views are made only for draws (`for_draw`), which also copy their
    /// data: a host copy of a buffer is made on first use.
    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        if index >= self.count {
            // Diagnostic (NVIDIA heap cap): the highest title slot past the
            // host heap seen so far.
            static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if HIGHEST.fetch_max(index, std::sync::atomic::Ordering::Relaxed) < index {
                tracing::warn!(
                    index,
                    count = self.count,
                    for_draw,
                    "title slot past the host heap"
                );
            }
            return None;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        self.mirror_words(index, handle, words, for_draw)
    }

    /// Like [`HostHeap::mirror`], consuming already-validated `words` read from
    /// `handle` so callers avoid double-read TOCTOU races.
    pub(crate) fn mirror_words(
        &self,
        index: u32,
        handle: u64,
        words: [u32; 3],
        for_draw: bool,
    ) -> Option<View> {
        if index >= self.count {
            static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if HIGHEST.fetch_max(index, std::sync::atomic::Ordering::Relaxed) < index {
                tracing::warn!(
                    index,
                    count = self.count,
                    for_draw,
                    "title slot past the host heap"
                );
            }
            return None;
        }
        if let Some(pool) = &self.sampler_pool {
            pool.note_title_write(index);
        }
        let [tag, i, generation] = words;
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        // Made from this record, and nothing has changed it: most of the
        // asks, from five recording threads, behind one lock while another
        // held it to make a descriptor (15 % of a recording thread's time in
        // the opening, profile cpu-1).
        if tag == VIEW_TAG
            && quick_mirror()
            && self.quick.get(index as usize).is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == key)
            && let Some(view) = view_at(i, generation)
        {
            return Some(view);
        }
        let held = self.made.lock(index);
        let shown = self.made.get(index).unwrap_or(0);
        let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
        let Some(view) = view else {
            // Not a view of ours (never written, or of a resource the
            // title released): nothing to read.
            if shown != 0 {
                self.quick_is(index, 0);
                self.made.set(index, 0);
                self.make_null(index);
                let _ = self.note_buffer(index, None, false);
            } else if for_draw {
                // Left for later and stale since: out of the sets and the stride table.
                let _ = self.note_buffer(index, None, false);
            }
            return None;
        };
        if shown != key {
            // Views of other textures in the memory this one describes
            // are stale: their host slots read nothing from here on, and
            // let go of the host copies they held.
            // (When this slot's lock is let go: a lock at a time.)
            let stale = self.note_buffer(index, Some(&view), for_draw);
            // A view of a texture object that has no host copy yet waits
            // for it, as buffer views wait for a draw: the slot is made
            // when the texture is first used (`super::make_waiting`), or
            // here when a draw reads the slot through a table.
            let waiting = if for_draw { None } else { view.waiting_texture() };
            if let Some(texture) = waiting {
                super::wait_for(texture, handle);
            }
            let later = !for_draw && (view.is_buffer() || waiting.is_some());
            // Another view of the placed texture the slot shows already (a
            // title that streams a texture in writes its view again with
            // more mips each time some arrive): the slot goes on showing
            // the old view until a draw or the texture pass makes the new
            // one and uploads what it shows. Made null here, the texture
            // read as nothing for as long as it waited in the queue, every
            // time it got sharper.
            if later
                && keep_views()
                && let Some(old) = view_at(shown as u32, (shown >> 32) as u32)
            {
                let kin = kin(&old, &view);
                if kin == Kin::Same {
                    KEPT_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    drop(held);
                    self.unmake_stale(index, stale);
                    return Some(view);
                }
                // And of another texture that can stand for it
                // ([`keep_shown`]): black, then grey for a frame or two is
                // what popped.
                if is_texture_view(&old) {
                    let kept = kin.kept(keep_shown());
                    rewritten(kin, kept);
                    if kept {
                        drop(held);
                        self.unmake_stale(index, stale);
                        return Some(view);
                    }
                }
            }
            // A texture made while lists sent before it may still run: those
            // read this slot by index, and must not find it ([`show_new_later`]).
            // The slot shows what it showed (or the neutral texture), and the
            // new view when they have all run.
            if !later
                && !self.sampler
                && show_new_later()
                && is_texture_view(&view)
                && let Some(after) = begun_before(&view)
            {
                // Asked again (each draw that reads the slot, each pass)
                // while it waits: nothing more to do.
                let own = (std::ptr::from_ref(self) as usize, index, key);
                if !NEW_PENDING.lock().unwrap_or_else(|e| e.into_inner()).insert(own) {
                    drop(held);
                    self.unmake_stale(index, stale);
                    return Some(view);
                }
                let old = view_at(shown as u32, (shown >> 32) as u32);
                let kept = old.is_some_and(|old| match kin(&old, &view) {
                    Kin::Same => true,
                    kin => kin.kept(keep_shown()),
                });
                if shown == 0 || !kept {
                    #[cfg(feature = "diagnostics")]
                    note_before(index, shown, "neutral, new texture");
                    self.quick_is(index, 0);
                    self.made.set(index, 0);
                    let kept = neutral_for(&view, self.at(index));
                    self.put(index);
                    self.clear_twin(index);
                    self.keep(index, kept);
                }
                let late = Some(crate::frame::current());
                let flip = Flip { after, heap: std::ptr::from_ref(self) as usize, index, handle, key, late };
                FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip);
                NEW_LATER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                drop(held);
                self.unmake_stale(index, stale);
                return Some(view);
            }
            #[cfg(feature = "diagnostics")]
            if !self.sampler && is_texture_view(&view) {
                note_before(index, shown, if later { "null, waits" } else { "at once" });
            }
            self.quick_is(index, 0);
            self.made.set(index, if later { 0 } else { key });
            let kept = if later {
                None
            } else {
                make_twinned(&view, self.at(index), self.twin(index))
            };
            if kept.is_none() && !self.sampler {
                null_for(&view, self.at(index));
            }
            if kept.is_some() || !self.sampler {
                self.put(index);
            }
            self.twin_made(index, kept.is_some() && twinned(&view));
            self.write_tag_base(index, if kept.is_some() { view_tag_info(&view) } else { [0, 0] });
            self.keep(index, kept.flatten());
            self.quick_is(index, if later { 0 } else { key });
            drop(held);
            self.unmake_stale(index, stale);
        }
        Some(view)
    }

    /// Whether slot `index` was made from no record: what [`HostHeap::mirror`]
    /// would find before it did nothing for one that holds no view.
    pub(crate) fn shows_none(&self, index: u32) -> bool {
        self.made.get(index).unwrap_or(0) == 0
    }

    /// Slot `index` is made from record `key` and stays so (0: not). Under
    /// the lock of `made`.
    fn quick_is(&self, index: u32, key: u64) {
        if let Some(quick) = self.quick.get(index as usize) {
            quick.store(key, std::sync::atomic::Ordering::Release);
        }
        if key == 0 {
            self.v_quick_is(index, 0);
        }
    }

    /// Whether slot `index` is backed by a made host descriptor (tests).
    #[cfg(test)]
    pub(crate) fn made(&self, index: u32) -> bool {
        self.made.get(index).is_some_and(|key| key != 0)
    }

    /// Whether host slot `index` shows `buffer`; `None` if it shows no
    /// resource (diagnostics: a buffer view's slot must show the host copy
    /// that is brought up to date for it).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn shows(&self, index: u32, buffer: &ID3D12Resource) -> Option<bool> {
        let shown = self.kept_in(index)?;
        Some(windows::core::Interface::as_raw(&shown) == windows::core::Interface::as_raw(buffer))
    }

    /// What the queue of textures picked by index knows of title slot
    /// `index` at `frame`, in a few words (diagnostics).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn texture_slot_state(&self, index: u32, frame: u64) -> String {
        let textures = self.queue(super::queue_site::OTHER);
        match textures.slots.get(&index) {
            None => "not queued".into(),
            Some(w) => format!(
                "queued due={} written@{} looks={} part_mapped={} recheck={}",
                if w.due <= frame { "now".to_string() } else { format!("@{}", w.due) },
                w.written,
                w.looks,
                w.mapped,
                w.checked.2 != 0
            ),
        }
    }

    /// The view host slot `index` was made from, in a few words, with the
    /// title and host addresses of a buffer view (diagnostics). "null" for
    /// a slot never made or left null.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_slot(&self, index: u32) -> Option<String> {
        let key = self.made.get(index)?;
        if key == 0 {
            return Some("null".into());
        }
        let view = view_at(key as u32, (key >> 32) as u32)?;
        let mut text: String = format!("{view:?}").chars().take(120).collect();
        if let Some((address, len)) = buffer_range(&view) {
            let host = crate::shadow::find(address, len.max(1)).map(|s| s.gpu(address));
            text.push_str(&format!(" title {address:#x}+{len:#x} host {host:#x?}"));
        }
        Some(text)
    }
}

