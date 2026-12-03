//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::resource::RootIndexedView;
use victory_shader::{ResourceType, RootType, UsedResource};

use crate::descriptor::View;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;


macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

mod heap_buffers;
mod heap_textures;
mod tables;

pub(crate) use heap_buffers::{
    BufferSweep, HEAP_BUFFER_MICROS, HEAP_BUFFER_PASSES,
};
pub(crate) use tables::{
    DIRECT_MISS_WHY, DIRECT_SPLIT_CNT, DIRECT_SPLIT_NS, MISS_LOOP_SPLIT_CNT, MISS_LOOP_SPLIT_NS,
    TABLES_SPLIT_CNT, TABLES_SPLIT_NS, overflow_slots_line,
};
#[cfg(feature = "diagnostics")]
pub(crate) use heap_buffers::{HEAP_SPLIT, HEAP_VIEWS_ELSEWHERE};
use heap_buffers::heap_buffer_pass;
pub(crate) use heap_textures::{
    BAKE_PIXEL_SHADERS, HEAP_TEXTURES, HEAP_TEXTURES_AWAY, HEAP_TEXTURES_PARTLY,
    HEAP_TEXTURES_QUEUE, HEAP_TEXTURES_SAME, HEAP_TEXTURES_TABLED, HEAP_TEXTURES_WAITING,
    HEAP_TEXTURE_BEFORE, HEAP_TEXTURE_BYTES, HEAP_TEXTURE_NANOS, HEAP_TEXTURE_NOTHING,
    HEAP_TEXTURE_PASSES, HEAP_TEXTURE_REST, HEAP_TEXTURE_SHOWN, HEAP_TEXTURE_SLOTS,
};
#[cfg(feature = "diagnostics")]
pub(crate) use heap_textures::HEAP_TEXTURES_FULL;
pub(crate) use tables::TablePlan;

#[derive(Debug, Clone, Default, PartialEq)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address.
    View(u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// Phase A X-ray: `[0]=total_bind_ns, [1]=early_tex_ns, [2]=tables_ns, [3]=heap_bufs_ns, [4]=bind_calls`.
pub(crate) static DRAW_BIND_SPLIT: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Host states of a depth target, and of a texture shaders read.
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;
const SHADER_RESOURCE: u32 = 0x40 | 0x80;

thread_local! {
    /// While a draw is prepared (`State::bind`, then its targets' states):
    /// the depth target the draw only tests (0: none, or one it writes),
    /// and whether a view its shaders read is of that same texture.
    static TESTED_DEPTH: std::cell::Cell<(usize, bool)> =
        const { std::cell::Cell::new((0, false)) };
    /// While a stage's tables are walked (`State::tables`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Whether a buffer range a shader names through an unordered access view
/// is given to shaders as written (snapshot before the submission, compare
/// and write back after) only if that shader's code can store to buffers.
/// The title binds buffers its shaders only read through such views, and
/// every range declared costs a snapshot and a compare of its bytes: 3.97
/// GB a frame in 31 submissions, 0.49 s of snapshots and 0.28 s of
/// comparing (run 28). On by default; `VICTORY_WRITE_SKIP=0` declares
/// every such range, as before.
fn write_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WRITE_SKIP").is_none_or(|v| v != "0"))
}

/// A run of indirect records clamped in one pass ([`windows`]): the host
/// copy they came from (its number), their kind and stride, the offset of
/// the first in that copy, how many, and the list's scratch buffer that
/// holds them clamped, record `i` at `i * step`.
#[derive(Clone)]
struct Window {
    copy: u64,
    kind: u32,
    stride: u32,
    /// How far apart the records are in the copy, and in the scratch
    /// buffer: what the title walks them by ([`windows`]).
    step: u32,
    base: u64,
    records: u32,
    scratch: ID3D12Resource,
}

/// The most records clamped in one pass ([`windows`]).
const WINDOW_MOST: u64 = 64;

/// Whether indirect draws that read record after record of one argument
/// buffer are clamped a window at a time (`VICTORY_INDIRECT_WINDOW=1`; off
/// by default).
///
/// The title issues its mesh draws one record per call, each from the next
/// slot of the same argument buffer: 3,460 a frame in gameplay, and before
/// each our clamp ran as a compute dispatch of its own between two waits,
/// so the card went from drawing to compute and back for every record. In
/// the timing run of the lit scene (run 79) a shadow draw of next to
/// nothing cost 14-16 microseconds, 4,126 records a frame.
///
/// With the switch, when a draw asks for a record a short step after the
/// one drawn before, the clamp takes that record and the ones that step
/// apart after it (16, then twice as many each time, [`WINDOW_MOST`] at
/// most, never past the buffer) into
/// the list's scratch buffer in one pass, and the draws that follow read
/// their record there with no pass of ours and no barrier (the scratch
/// buffer stays readable as arguments until the next clamp), until one of
/// these: a compute
/// dispatch, a direct draw, an indirect call with a count buffer or more
/// than one record, a draw whose shaders can store to buffers, a record
/// outside the window, another host list.
///
/// The step is the one the title is seen to take, not the stride its
/// command signature names: it draws one record a call, for which the
/// stride means nothing, and the title names 12 bytes (the three
/// words of a mesh dispatch) for records it keeps 32 bytes apart (2,173 of
/// a frame's 3,349 mesh records in run 87's listed frame; 283 are 16
/// apart, which ends a window). Walked by the named stride the window
/// never opened: run 87, with the switch, still clamped 5,068 records a
/// frame one at a time.
///
/// What it costs the guard against garbage records: nothing against a
/// hang (every record is bounded as before and charged to the list's
/// budget as before), but the budget is charged when a window is clamped,
/// so also for records of the window's tail that are never drawn. Those
/// hold garbage in this title (slots of all ones: run 93 spent lists'
/// budgets on them and emptied the draws after), so in a window a record
/// that asks for more than can run is left empty and charges nothing
/// (`crate::indirect::bound_ahead`); a tail record that looks real is
/// charged what it asks, a few thousand of 2^27. And arguments the title's CPU side changes are seen as
/// before, at the next submission.
fn windows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_WINDOW").is_some_and(|v| v == "1"))
}

/// Whether indirect executions of one record are clamped in batches
/// (`crate::indirect::batch`; `VICTORY_INDIRECT_BATCH=0`: each on its own,
/// or in windows ([`windows`])).
///
/// A frame of gameplay has 4,809 indirect executions (a capture: 3,523 mesh
/// draws, 948 dispatches, 338 draws), and with the windows still 2,355
/// clamps: each a dispatch between two full waits, with the scratch buffer
/// moved twice. The replayed frame's 84.6 ms are 75.3 ms with the clamps in
/// 133 passes, and 77.7 ms in the 980 of this.
///
/// A batch is opened by the first execution after a point where arguments
/// may have changed, and all executions up to the next such point read
/// theirs from it, each exactly the record it asks for (windows guess which
/// are next, and clamp what they do not know). Arguments in buffers change
/// by dispatches and by draws whose shaders store to buffers; those end the
/// batch, so the record an execution reads is clamped after all that was
/// recorded before it, and the pass waits for all of it, exactly as the
/// clamp of its own did. Between two executions of a batch is no wait of
/// ours: there is nothing between them to wait for but draws that store to
/// no buffer.
///
/// `VICTORY_INDIRECT_BATCH=2`: a dispatch does not end the batch before the
/// title waits for it (a barrier, or a pipeline sync) or draws: what a
/// dispatch writes is not there for a later command without a wait, and
/// dispatches the title runs side by side (its tile classes, up to 92 at a
/// time) are not held up by waits of ours. Off: whether the title has ways
/// to wait that do not pass through its lists' methods is not known.
fn batches() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_INDIRECT_BATCH").as_deref() {
        Ok("0") => 0,
        Ok("2") => 2,
        _ => 1,
    })
}

/// The records clamped by the pass opened last ([`batches`]).
struct Batch {
    table: crate::indirect::batch::Table,
    scratch: ID3D12Resource,
    /// Dispatches since, which may have written arguments
    /// (`VICTORY_INDIRECT_BATCH=2`).
    wrote: bool,
}

/// The host copies arguments were read from last: what a batch opens with,
/// as the executions after the first may read theirs from another one.
static ARGUMENT_COPIES: std::sync::Mutex<Vec<std::sync::Weak<crate::shadow::Shadow>>> = std::sync::Mutex::new(Vec::new());

/// [`ARGUMENT_COPIES`] that live, and `first` put in front of them.
fn argument_copies(first: &std::sync::Arc<crate::shadow::Shadow>) -> Vec<(u64, ID3D12Resource)> {
    let mut copies = ARGUMENT_COPIES.lock().unwrap_or_else(|e| e.into_inner());
    let live: Vec<_> = copies.iter().filter_map(std::sync::Weak::upgrade).filter(|s| s.id() != first.id()).collect();
    *copies = std::iter::once(first)
        .chain(&live)
        .take(crate::indirect::batch::SOURCES)
        .map(std::sync::Arc::downgrade)
        .collect();
    live.iter().map(|s| (s.id(), s.buffer.clone())).collect()
}

/// `VICTORY_ROOT_BIND_CACHE=0` disables D3D12 root-parameter bind deduplication.
#[inline]
fn root_bind_cache_on() -> bool {
    crate::toggled!("VICTORY_ROOT_BIND_CACHE")
}

/// `[skipped, issued]` D3D12 `Set{Graphics,Compute}Root*` calls since last X-ray line.
pub(crate) static ROOT_BIND_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum CachedRoot {
    #[default]
    Empty,
    Cbv(u64),
    Srv(u64),
    Uav(u64),
    Table(u64),
    Constants(u8),
}

struct RootBindCache {
    entries: [CachedRoot; 32],
    const_slots: [([u32; 64], u32); 4],
    const_used: u8,
}

impl Default for RootBindCache {
    fn default() -> Self {
        Self {
            entries: [CachedRoot::Empty; 32],
            const_slots: [([0u32; 64], 0); 4],
            const_used: 0,
        }
    }
}

impl RootBindCache {
    #[inline]
    fn clear(&mut self) {
        self.entries = [CachedRoot::Empty; 32];
        self.const_used = 0;
    }

    #[inline]
    fn check_scalar(&mut self, param: u32, want: CachedRoot) -> bool {
        let p = param as usize;
        if p < self.entries.len() {
            if self.entries[p] == want {
                if crate::list::thin::xray_thin() {
                    ROOT_BIND_STATS[0].fetch_add(1, Ordering::Relaxed);
                }
                return true;
            }
            self.entries[p] = want;
        }
        if crate::list::thin::xray_thin() {
            ROOT_BIND_STATS[1].fetch_add(1, Ordering::Relaxed);
        }
        false
    }

    #[inline]
    fn check_constants(&mut self, param: u32, values: &[u32]) -> bool {
        let p = param as usize;
        let len = values.len();
        if p < self.entries.len() && len <= 64 {
            let slot_idx = match self.entries[p] {
                CachedRoot::Constants(idx) => {
                    let (buf, cur_len) = &mut self.const_slots[idx as usize];
                    if *cur_len as usize == len && buf[..len] == *values {
                        if crate::list::thin::xray_thin() {
                            ROOT_BIND_STATS[0].fetch_add(1, Ordering::Relaxed);
                        }
                        return true;
                    }
                    buf[..len].copy_from_slice(values);
                    *cur_len = len as u32;
                    if crate::list::thin::xray_thin() {
                        ROOT_BIND_STATS[1].fetch_add(1, Ordering::Relaxed);
                    }
                    return false;
                }
                _ => {
                    if (self.const_used as usize) < self.const_slots.len() {
                        let idx = self.const_used;
                        self.const_used += 1;
                        self.entries[p] = CachedRoot::Constants(idx);
                        Some(idx)
                    } else {
                        self.entries[p] = CachedRoot::Empty;
                        None
                    }
                }
            };
            if let Some(idx) = slot_idx {
                let (buf, cur_len) = &mut self.const_slots[idx as usize];
                buf[..len].copy_from_slice(values);
                *cur_len = len as u32;
            }
        }
        if crate::list::thin::xray_thin() {
            ROOT_BIND_STATS[1].fetch_add(1, Ordering::Relaxed);
        }
        false
    }
}

/// Per-command-list cache of up to 8 pinned `Arc<Shadow>` instances, cleared
/// immediately in `State::tables_done()`, `State::take_tables_done()`, and
/// `State::reset()` (never held globally/in TLS, so `VBufPool` and `Shadow`
/// reclamation is never blocked). Eliminates tens of thousands of cross-core
/// atomic `Weak::upgrade()` / `Arc::clone()` / `Arc::drop()` RMWs per frame on
/// GTA6's shared heap `Shadow`s across parallel `VICTORY_THIN=1` workers.
#[derive(Default)]
struct ShadowPinCache {
    slots: [Option<(usize, std::sync::Arc<crate::shadow::Shadow>)>; 8],
    next: u8,
}

impl ShadowPinCache {
    #[inline]
    fn clear(&mut self) {
        for slot in &mut self.slots {
            *slot = None;
        }
        self.next = 0;
    }

    /// Returns `true` iff `ptr` is already pinned and not stale (zero atomics on strong count).
    #[inline]
    fn contains_live(&self, ptr: usize) -> bool {
        if ptr == 0 {
            return false;
        }
        for slot in &self.slots {
            if let Some((p, s)) = slot
                && *p == ptr
            {
                return !s.stale.load(Ordering::Relaxed);
            }
        }
        false
    }

    #[inline]
    fn get_live(&self, ptr: usize) -> Option<&std::sync::Arc<crate::shadow::Shadow>> {
        if ptr == 0 {
            return None;
        }
        for slot in &self.slots {
            if let Some((p, s)) = slot
                && *p == ptr
            {
                return (!s.stale.load(Ordering::Relaxed)).then_some(s);
            }
        }
        None
    }

    /// Zero-atomic lookup via TLS `FOUND_RANGES` (`found_cached_ptr`) + pinned slot.
    #[inline]
    fn get_cached(&self, address: u64, bytes: u64) -> Option<&std::sync::Arc<crate::shadow::Shadow>> {
        let ptr = crate::shadow::found_cached_ptr(address, bytes)?;
        self.get_live(ptr)
    }

    /// Pins `shadow` into this list's cache and returns a borrow of the pinned `Arc`.
    #[inline]
    fn pin(&mut self, shadow: std::sync::Arc<crate::shadow::Shadow>) -> &std::sync::Arc<crate::shadow::Shadow> {
        let ptr = std::sync::Arc::as_ptr(&shadow) as usize;
        for i in 0..self.slots.len() {
            if self.slots[i].as_ref().is_some_and(|(p, _)| *p == ptr) {
                return &self.slots[i].as_ref().unwrap().1;
            }
        }
        for i in 0..self.slots.len() {
            if self.slots[i].is_none() {
                self.slots[i] = Some((ptr, shadow));
                return &self.slots[i].as_ref().unwrap().1;
            }
        }
        let idx = (self.next as usize) & 7;
        self.next = self.next.wrapping_add(1);
        self.slots[idx] = Some((ptr, shadow));
        &self.slots[idx].as_ref().unwrap().1
    }
}

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Dirty / cached host VB views (`vb_valid_mask` tracks slots resolved and
    /// bound on `vb_host_list` at `vb_cache_bgen`).
    vb_dirty_mask: u32,
    vb_valid_mask: u32,
    vb_cache_bgen: u64,
    vb_host_list: usize,
    vb_host_views: [D3D12_VERTEX_BUFFER_VIEW; 32],
    vb_host_shadow_ptrs: [usize; 32],
    /// Dirty / cached host IB view bound on `ib_host_list` at `ib_cache_bgen`.
    ib_dirty: bool,
    ib_host_valid: bool,
    ib_cache_bgen: u64,
    ib_host_list: usize,
    ib_host_view: D3D12_INDEX_BUFFER_VIEW,
    ib_host_shadow_ptr: usize,
    /// Per-list pinned `Shadow`s (cleared on `tables_done` / `reset`).
    shadow_pin: ShadowPinCache,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// The host state the bound depth view needs ([`depth_state`]).
    depth_state: u32,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the title set that goes straight onto the host list, kept for
    /// the host list that continues this one after a cut ([`State::replay`]):
    /// whether a topology was set, the render target and depth handles, the
    /// viewports, the scissors, the blend factor and the stencil reference.
    topology_set: bool,
    target_handles: Vec<u64>,
    depth_handle: u64,
    targets_set: bool,
    /// The render target views and the depth view the host list has, once
    /// it has any ([`State::set_targets`]): per view the host texture (0:
    /// a null view) and what its descriptor says.
    host_targets: Option<(Vec<TargetKey>, Option<TargetKey>)>,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// The indirect records clamped last, if later draws may still read
    /// them ([`windows`]).
    window: Option<Window>,
    /// The records clamped in a batch, if later executions may still read
    /// them ([`batches`]).
    batch: Option<Batch>,
    /// The user data bound last, of the last stage that has some (for the
    /// report of a removed device, `crate::host::indirects`).
    #[cfg(feature = "diagnostics")]
    user: Vec<u32>,
    /// The tables the last bind made afresh for a program the stand-in for
    /// the indirect light follows (`crate::ambient`): root parameter, bytes
    /// into the view heap.
    ambient_tables: Vec<(u8, u32)>,
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    host_heaps: [usize; 2],
    host_heaps_set: bool,
    /// Whether the currently bound host sampler heap on this list is
    /// `Host::immediate_sampler_heap()` (dedicated 2048-slot dynamic sampler
    /// heap) rather than the title's heap or the 1-slot `fallback_sampler_heap`.
    host_sampler_dedicated: bool,
    /// Last bound dynamic immediate-sampler descriptor tables per
    /// `[compute][stage]` (`(root_param, gpu_handle_ptr)`), cleared whenever
    /// the corresponding root signature or descriptor heaps change.
    host_sampler_tables: [[(u32, u64); 2]; 2],
    /// Per-`[graphics, compute]` D3D12 root parameter bind cache (`VICTORY_ROOT_BIND_CACHE`),
    /// invalidated whenever the corresponding root signature or descriptor heaps change.
    root_cache: [RootBindCache; 2],
    /// Tables made afresh in this list: (table, slot count, contents) → first
    /// dynamic slot.
    fresh_tables: std::collections::HashMap<(u64, u32, u64), FreshTable, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// The dynamic slots the list holds: title heap, host heap id, first,
    /// count; given back when the list has run, is reset or released.
    dynamic: Vec<(usize, u64, u32, u32)>,
    /// Root SRVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none) → dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    root_srv_slots: std::collections::HashMap<(usize, u64), RootSlot, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// Root UAVs bound as one-view tables in this list, likewise.
    root_uav_slots: std::collections::HashMap<(usize, u64), RootSlot, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
    /// This recording, for [`crate::descriptor::host::HostHeap::make_listed`]
    /// (0: it has none yet).
    recording: u64,
    /// Last `(list_ptr, list.epoch(), depth_read_as_srv)` for which all bound
    /// render targets and depth target were ensured in state and twin-synced.
    /// Reset whenever `set_targets` or `reset` runs, and invalidated whenever
    /// any state/barrier/twin change advances `list.epoch()`.
    targets_ready: (usize, u64, bool),
    /// Direct-mapped 256-slot dedup cache for `plan.direct` SRV entries already
    /// mirrored and made readable within the current `list.epoch()` (or
    /// `list.refresh_epoch()` for read-only Buffer SRVs).
    direct_ready: DirectReadyCache,
    /// Thread-local lock-free 256-slot cache of `(shadow_ptr, address, len,
    /// refresh_epoch)` already refreshed in this list, skipping
    /// `list.deferred.lock()` on repeat Buffer SRV draws across `list.epoch()` bumps.
    buf_refreshed: BufRefreshCache,
    /// See [`State::rebinds`].
    rebinds: [u64; 2],
}

impl Drop for State {
    fn drop(&mut self) {
        if !self.dynamic.is_empty() {
            crate::descriptor::release_dynamic_batch(&self.dynamic);
        }
    }
}

impl State {
    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its tables were made in are given back, not kept
    /// until the title resets the list. A frame of the opening cutscene
    /// asks for 12,500 tables; held until the resets they ran the 131,072
    /// slots out, and up to 4,900 draws a frame went without their tables.
    /// shortcut: a list the title runs a second time without a reset then
    /// reads slots others may have taken (logged once).
    pub(crate) fn tables_done(&mut self) {
        if self.tables_gone && self.dynamic.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a list ran again after its descriptor tables were given back"));
        }
        if !self.dynamic.is_empty() {
            crate::descriptor::release_dynamic_batch(&self.dynamic);
            self.dynamic.clear();
        }
        self.fresh_tables.clear();
        self.direct_ready.clear();
        self.buf_refreshed.clear();
        self.shadow_pin.clear();
        self.vb_valid_mask = 0;
        self.vb_host_list = 0;
        self.ib_host_valid = false;
        self.ib_host_list = 0;
        self.recording = 0;
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.tables_gone = true;
    }

    /// Like [`State::tables_done`], but appends this list's dynamic slot ranges
    /// into `out` so a landing batch can release many lists under a single
    /// `SHADER_HEAPS` + `HostHeap` lock cycle.
    pub(crate) fn take_tables_done(&mut self, out: &mut Vec<(usize, u64, u32, u32)>) {
        if self.tables_gone && self.dynamic.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a list ran again after its descriptor tables were given back"));
        }
        if !self.dynamic.is_empty() {
            out.append(&mut self.dynamic);
        }
        self.fresh_tables.clear();
        self.direct_ready.clear();
        self.buf_refreshed.clear();
        self.shadow_pin.clear();
        self.vb_valid_mask = 0;
        self.vb_host_list = 0;
        self.ib_host_valid = false;
        self.ib_host_list = 0;
        self.recording = 0;
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.tables_gone = true;
    }
}

/// An experiment on the title's scissor rectangles (`VICTORY_SCISSOR_TEST=full`):
/// they are all widened to the whole target. The title's room at
/// the start of the prologue lost its walls in five runs of seven, and in
/// those runs the player's body and the world outside were cut by one
/// rectangle around the window (run 85, frame 2046): one run with this on
/// says whether the walls are drawn and cut away by such a rectangle, or
/// not drawn at all. Off by default: a rectangle the title sets is part of
/// its picture.
fn scissor_test() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SCISSOR_TEST").as_deref() == Ok("full"))
}

/// An experiment on mesh draws (`VICTORY_MESH_TEST`): 1 for `skip` (none
/// is issued), 2 for `scissor` (each runs its shaders but rasterises one
/// pixel), 0 otherwise. It tells a card hung by a mesh shader from one hung
/// by what the shader's triangles cover.
fn mesh_test() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_MESH_TEST").as_deref() {
        Ok("skip") => 1,
        Ok("scissor") => 2,
        _ => 0,
    })
}

/// `VICTORY_MESH_TEST=keep:<hex digits>[:<hex digits>]`: only the mesh
/// draws whose mesh shader's hash ends in one of the first digits (and
/// whose digit before it is one of the second, if given) are issued: a
/// search for the shaders that stop the card.
fn mesh_kept(pipeline: usize) -> bool {
    static KEEP: std::sync::OnceLock<Option<(String, String)>> = std::sync::OnceLock::new();
    let Some((last, before)) = KEEP.get_or_init(|| {
        let value = std::env::var("VICTORY_MESH_TEST").ok()?;
        let mut parts = value.strip_prefix("keep:")?.split(':');
        Some((parts.next()?.to_owned(), parts.next().unwrap_or("").to_owned()))
    }) else {
        return true;
    };
    let Some(p) = crate::pipeline::host_pipeline(pipeline as This) else {
        return true;
    };
    let Some(at) = p.name.find("mesh ") else {
        return true;
    };
    let hash = p.name[at + 5..].as_bytes();
    if hash.len() < 16 {
        return true;
    }
    last.as_bytes().contains(&hash[15]) && (before.is_empty() || before.as_bytes().contains(&hash[14]))
}

/// Draws recorded on the host GPU since the last frame line.
static DRAWN: AtomicU64 = AtomicU64::new(0);

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// The draws dropped since [`take_dropped`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn dropped_now() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::Relaxed)
}
/// A root SRV's dynamic slot in a list, and the host copy it shows.
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>);

static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

/// Dispatches run on the host so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// What a render target or depth view of the host is made from: the host
/// texture, and [`crate::descriptor::RtvRecord::key`].
type TargetKey = (usize, (usize, [u32; 7]));

/// The host address of a root view: its buffer's host copy, or for a
/// constant buffer not 256-byte aligned there (the console needs 16) a
/// copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end), other views as all that is left of their
/// buffer. (They were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
/// streams of a cutscene frame reach further, and what lay past the first
/// megabyte was never brought up to date - meshes without bodies, exploded
/// triangles. `VICTORY_ROOT_VIEW_MB` sets a limit again.)
fn root_view_limit() -> u64 {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("VICTORY_ROOT_VIEW_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(u64::MAX, |mb| mb << 20)
    })
}

/// Sets root argument `slot`: whether that changed it.
fn set(roots: &mut Vec<Root>, slot: u32, root: Root) -> bool {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    let changed = roots[slot] != root;
    roots[slot] = root;
    changed
}

/// [`State::rebinds`]'s counts: of root constants, of the rest.
const CONSTANTS: usize = 0;
const OTHERS: usize = 1;

impl State {
    pub(crate) fn reset(&mut self, pipeline: This) {
        *self = State::default();
        self.pipeline = pipeline as usize;
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        self.topology = topology;
        self.topology_set = true;
        let host = match topology {
            RECTANGLES => 4,
            TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
                once!(topology, "console topology drawn as a triangle list");
                4
            }
            t => t,
        };
        // SAFETY: an open list.
        unsafe {
            list.list
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
        };
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.rebound(OTHERS, self.pipeline != pipeline as usize);
        self.pipeline = pipeline as usize;
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        let was = std::mem::take(&mut self.heaps);
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                self.heaps[usize::from(samplers)] = h as usize;
            }
        }
        self.rebound(OTHERS, was != self.heaps);
    }

    /// The title changed (`changed`) what the next draw or dispatch binds:
    /// root constants ([`CONSTANTS`]) or the rest ([`OTHERS`]).
    fn rebound(&mut self, what: usize, changed: bool) {
        self.rebinds[what] += u64::from(changed);
    }

    /// The times the title changed what the next draw or dispatch binds:
    /// root constants, and the rest (pipeline, heaps, tables, root views,
    /// vertex and index buffers). Setting what is set changes nothing
    /// ([`crate::indirect::merge`]).
    pub(crate) fn rebinds(&self) -> [u64; 2] {
        self.rebinds
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        let changed = set(self.roots(compute), slot, Root::Table(handle));
        self.rebound(OTHERS, changed);
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        let changed = set(self.roots(compute), slot, Root::View(address));
        self.rebound(OTHERS, changed);
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        let mut changed = false;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            changed = set(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
                changed = true;
            }
            changed |= c[offset as usize..end] != *values;
            c[offset as usize..end].copy_from_slice(values);
        }
        self.rebound(CONSTANTS, changed);
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        let mut changed = false;
        for (i, v) in views.iter().enumerate() {
            let idx = start as usize + i;
            if let Some(slot) = self.vertex.get_mut(idx)
                && *slot != *v
            {
                changed = true;
                *slot = *v;
                let bit = 1u32 << idx;
                self.vb_dirty_mask |= bit;
                self.vb_valid_mask &= !bit;
            }
        }
        self.rebound(OTHERS, changed);
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        let mut changed = false;
        let first = start as usize;
        let last = first.saturating_add(count as usize).min(self.vertex.len());
        for idx in first..last {
            if self.vertex[idx] != VertexView::default() {
                changed = true;
                self.vertex[idx] = VertexView::default();
                let bit = 1u32 << idx;
                self.vb_dirty_mask |= bit;
                self.vb_valid_mask &= !bit;
            }
        }
        self.rebound(OTHERS, changed);
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        let index = view.copied().unwrap_or_default();
        let changed = self.index != index;
        self.rebound(OTHERS, changed);
        if changed {
            self.index = index;
            self.ib_dirty = true;
            self.ib_host_valid = false;
        }
    }

    /// Render targets and depth, set on the host list at once, unless it has
    /// the same ones already: the title sets the same targets again and
    /// again, each time a host view per target and a call of the driver
    /// (25,662 times in a frame of another fork). `VICTORY_BIND_CACHE=0`
    /// sets them every time.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        let Some(host) = crate::host::host() else {
            return;
        };
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        self.targets_ready = (0, 0, false);
        self.targets.clear();
        let mut views = Vec::with_capacity(handles.len());
        let mut keys = Vec::with_capacity(handles.len());
        for &h in handles {
            let Some(record) = crate::descriptor::rtv_record(h) else {
                once!(
                    handle = format_args!("{h:#x}"),
                    "render target without a recorded view"
                );
                continue;
            };
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets.
                // shortcut: a view without a description or a format has no
                // null view to stand for it and is left out, as before.
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    views.push((None, Some(desc)));
                    keys.push((0, record.key()));
                }
                continue;
            };
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            views.push((Some(texture), record.desc()));
            keys.push((texture.as_raw() as usize, record.key()));
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        let dsv = crate::descriptor::dsv_record(depth).and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            self.depth = record.resource as usize;
            self.depth_state = depth_state(texture, record.depth_desc().as_ref());
            if crate::resource::depth_and_unordered(record.resource) {
                crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            Some((texture, record))
        });
        let now = (keys, dsv.as_ref().map(|(texture, record)| (texture.as_raw() as usize, record.key())));
        static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *CACHE.get_or_init(|| std::env::var("VICTORY_BIND_CACHE").map_or(true, |v| v != "0"))
            && self.host_targets.as_ref() == Some(&now)
        {
            return;
        }
        self.host_targets = Some(now);
        let rtvs: Vec<_> = views.iter().map(|(texture, desc)| host.rtv(*texture, desc.as_ref())).collect();
        let dsv = dsv.map(|(texture, record)| host.dsv(texture, record.depth_desc().as_ref()));
        // SAFETY: an open list; the views were just made.
        unsafe {
            list.list.OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(std::ptr::from_ref),
            )
        };
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list at once, and kept for [`State::replay`].
    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        #[cfg(feature = "diagnostics")]
        if let Some(v) = viewports.first() {
            crate::host::spans::viewport(v.Width as u32, v.Height as u32);
        }
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        crate::draw::viewports(list, viewports);
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        if scissor_test() {
            // The experiment: every rectangle the title sets is widened to
            // the largest target there is, so nothing is cut by one. What
            // the listing shows (`op_text`) stays the title's own.
            let full = RECT {
                left: 0,
                top: 0,
                right: 16384,
                bottom: 16384,
            };
            crate::draw::scissors(list, &vec![full; rects.len()]);
            return;
        }
        crate::draw::scissors(list, rects);
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        self.blend = factor.copied();
        crate::draw::blend_factor(list, factor);
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        self.stencil = Some(reference);
        crate::draw::stencil_ref(list, reference);
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        self.depth_bounds = Some([min, max]);
        crate::draw::depth_bounds(list, min, max);
    }

    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is set again.
    /// The pipeline, the root signatures and the heaps are set by the next
    /// draw or dispatch (`bind`, which is told here that the host list has
    /// none); root arguments, vertex and index buffers are set by every
    /// draw anyway. The dynamic descriptor slots and the tables made in
    /// them stay: the parts before the cut have not run yet, and they are
    /// given back when the title's list is reset.
    /// shortcut: the render target views are made again from the handles'
    /// descriptors as they are now, not as they were when the title set
    /// the targets (a descriptor rewritten in between names another view).
    pub(crate) fn replay(&mut self, list: &HostList) {
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.host_heaps_set = false;
        self.host_sampler_dedicated = false;
        self.host_sampler_tables = [[(0, 0); 2]; 2];
        self.root_cache[0].clear();
        self.root_cache[1].clear();
        self.vb_valid_mask = 0;
        self.vb_host_list = 0;
        self.ib_host_valid = false;
        self.ib_host_list = 0;
        if self.topology_set {
            self.set_topology(list, self.topology);
        }
        self.host_targets = None;
        if self.targets_set {
            let handles = std::mem::take(&mut self.target_handles);
            self.set_targets(list, &handles, self.depth_handle);
        }
        if !self.viewports.is_empty() {
            crate::draw::viewports(list, &self.viewports);
        }
        if !self.scissors.is_empty() {
            let rects = std::mem::take(&mut self.scissors);
            self.set_scissors(list, &rects);
        }
        if let Some(factor) = self.blend {
            crate::draw::blend_factor(list, Some(&factor));
        }
        if let Some(reference) = self.stencil {
            crate::draw::stencil_ref(list, reference);
        }
        if let Some([min, max]) = self.depth_bounds {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table outside the bound heaps"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "a shader reads a root argument the title did not set"
                );
                0
            }
        }
    }

    /// A user-data dword the host computes for a translated shader
    /// (`victory_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
        list: Option<&HostList>,
    ) -> u32 {
        use victory_shader::emit::{
            TAG_BASE_MASK, TAG_ELEM_SHIFT, USER_BUF_BASE, USER_FLIGHT_STAMP, USER_MEMORY_BASE,
            USER_ROOT_ADDRESS, USER_ROOT_TAG_BASE, USER_ROOT_TAG_OFF, USER_VIEW_ADDRESS,
            USER_VIEW_BIAS,
        };
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        if kind == USER_BUF_BASE {
            return self.heap_vbuf_base();
        }
        if kind == USER_FLIGHT_STAMP {
            return list.map_or(0, HostList::write_tag_stamp);
        }
        if kind == USER_ROOT_TAG_BASE {
            if !crate::host::write_tag::active() {
                return 0;
            }
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) => crate::shadow::find(address, 1).map_or(0, |s| {
                    let base = s.tag_base();
                    if base == 0 || s.is_wc_no_back() {
                        0
                    } else {
                        (4u32 << TAG_ELEM_SHIFT) | (base & TAG_BASE_MASK)
                    }
                }),
                _ => 0,
            };
        }
        if kind == USER_ROOT_TAG_OFF {
            if !crate::host::write_tag::active() {
                return 0;
            }
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) => crate::shadow::find(address, 1)
                    .map_or(0, |s| s.tag_view_offset(address & !15)),
                _ => 0,
            };
        }
        // All of every group, unless the dispatch says otherwise.
        if kind == victory_shader::emit::USER_DISPATCH_THREADS_X {
            return 0;
        }
        if kind == USER_ROOT_ADDRESS || kind == USER_ROOT_ADDRESS + 1 {
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) if kind == USER_ROOT_ADDRESS => address as u32,
                Some(&Root::View(address)) => (address >> 32) as u32,
                _ => 0,
            };
        }
        if kind == USER_VIEW_BIAS {
            // The view begins on 16 bytes of the copy the address finds
            // (`root_uav`, `root_srv_table`).
            // shortcut: found again here, not taken from the list's slot.
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) => crate::shadow::find(address, 1).map_or(0, |s| {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    ((s.gpu(address) - base) & 15) as u32
                }),
                _ => 0,
            };
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "a shader reads a host value this build does not know");
            return 0;
        }
        let address = self.view_address(compute, slot, dword);
        if address == 0 {
            // The first few say what lies there instead.
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                let view = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
                    _ => None,
                };
                tracing::warn!(slot, dword, ?view, "a shader takes the address of a buffer view that is not there: it reads 0");
            }
        }
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// The title address the view at dword `dword` of the table in root
    /// slot `slot` starts at, 0 without one.
    fn view_address(&self, compute: bool, slot: u8, dword: u32) -> u64 {
        match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4)
                .and_then(|view| crate::descriptor::host::view_address(&view))
                .unwrap_or(0),
            _ => 0,
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages made ready of the root views the list has set and of
    /// the views whose addresses it takes (`t`: the ray-tracing structures
    /// it walks).
    fn memory_ready(
        &self,
        list: &HostList,
        t: &crate::pipeline::Translated,
        compute: bool,
        use_: crate::memory::Use,
    ) -> Option<crate::memory::Ready> {
        let heap = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }?;
        let (mut addresses, mut constants) = (Vec::new(), Vec::new());
        // (What it may write: its root views of unordered access.)
        let written: Vec<u64> = t
            .used
            .iter()
            .filter(|u| u.kind == ResourceType::Uav && u.root == RootType::Descriptor)
            .filter_map(|u| match self.roots_ref(compute).get(usize::from(u.slot)) {
                Some(&Root::View(address)) => Some(address),
                _ => None,
            })
            .collect();
        for root in self.roots_ref(compute) {
            match root {
                // (Of a program that only walks structures, the structures'
                // views below: its root views are constants and tables.)
                Root::View(address) if use_ != crate::memory::Use::Reads => addresses.push(*address),
                Root::Constants(values) => constants.extend_from_slice(values),
                _ => {}
            }
        }
        for u in &t.host.user_data {
            if u.root == RootType::Other(victory_shader::emit::USER_VIEW_ADDRESS) {
                addresses.push(self.view_address(compute, u.slot, u.dword));
            }
        }
        crate::memory::ready(list, heap, &addresses, &written, &constants, use_, t.threads)
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// Brings the host list up to date for a draw; `None` if the draw cannot
    /// run on the host.
    fn prepare(&mut self, list: &HostList, indexed: bool) -> Option<&'static HostPipeline> {
        self.prepare_for(list, indexed, false)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    fn prepare_for(&mut self, list: &HostList, indexed: bool, mesh: bool) -> Option<&'static HostPipeline> {
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return None;
        }
        let p = crate::pipeline::host_pipeline(self.pipeline as This)?;
        self.prepare_with(list, p, indexed, mesh).then_some(p)
    }

    /// As [`State::prepare_for`] when the caller already resolved `p`.
    fn prepare_with(&mut self, list: &HostList, p: &HostPipeline, indexed: bool, mesh: bool) -> bool {
        if p.compute || p.mesh != mesh {
            once!(mesh, "a draw or mesh dispatch with another kind of pipeline");
            return false;
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("a rectangle pipeline drawn with another topology");
        }
        if !self.bind(list, p, false) {
            return false;
        }
        let l = &list.list;
        let list_ptr = std::ptr::from_ref(list) as usize;
        let refresh_epoch = list.refresh_epoch();
        // Vertex buffers the input layout reads (mesh pipelines have `slots == 0`).
        // Dirty-mask caching skips `shadow::find_any`, `list.deferred.lock()`, and
        // redundant `IASetVertexBuffers` across draws that reuse the same VBs.
        if p.slots != 0 {
            let bgen = crate::shadow::buffer_views_gen();
            if self.vb_host_list != list_ptr || self.vb_cache_bgen != bgen {
                self.vb_valid_mask = 0;
                self.vb_host_list = list_ptr;
                self.vb_cache_bgen = bgen;
            }
            let need_resolve = p.slots & (!self.vb_valid_mask | self.vb_dirty_mask);
            let mut dirty_min = 32usize;
            let mut dirty_max = 0usize;
            let mut slots_mask = p.slots;
            while slots_mask != 0 {
                let slot = slots_mask.trailing_zeros() as usize;
                slots_mask &= slots_mask - 1;
                let bit = 1u32 << slot;
                let v = self.vertex[slot];
                if need_resolve & bit != 0 {
                    if v.address == 0 || v.size == 0 {
                        self.vb_host_views[slot] = D3D12_VERTEX_BUFFER_VIEW::default();
                        self.vb_host_shadow_ptrs[slot] = 0;
                    } else {
                        let size_u64 = u64::from(v.size);
                        let shadow = if let Some(s) = self.shadow_pin.get_cached(v.address, size_u64) {
                            Some(s)
                        } else if let Some(s) = crate::shadow::find_any(v.address, size_u64) {
                            Some(self.shadow_pin.pin(s))
                        } else {
                            None
                        };
                        if let Some(shadow) = shadow {
                            let sptr = std::sync::Arc::as_ptr(shadow) as usize;
                            if !self.buf_refreshed.hit_or_insert(sptr, v.address, size_u64, refresh_epoch) {
                                shadow.refresh(list, v.address, size_u64);
                            }
                            self.vb_host_views[slot] = D3D12_VERTEX_BUFFER_VIEW {
                                BufferLocation: shadow.gpu(v.address),
                                SizeInBytes: v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                                StrideInBytes: v.stride,
                            };
                            self.vb_host_shadow_ptrs[slot] = sptr;
                        } else {
                            self.vb_host_views[slot] = D3D12_VERTEX_BUFFER_VIEW::default();
                            self.vb_host_shadow_ptrs[slot] = 0;
                        }
                    }
                    self.vb_valid_mask |= bit;
                    self.vb_dirty_mask &= !bit;
                    dirty_min = dirty_min.min(slot);
                    dirty_max = dirty_max.max(slot);
                } else {
                    let sptr = self.vb_host_shadow_ptrs[slot];
                    if sptr != 0 {
                        let size_u64 = u64::from(v.size);
                        if !self.buf_refreshed.hit_or_insert(sptr, v.address, size_u64, refresh_epoch) {
                            if let Some(shadow) = self.shadow_pin.get_live(sptr) {
                                shadow.refresh(list, v.address, size_u64);
                            } else if let Some(shadow) = crate::shadow::find_any(v.address, size_u64) {
                                let shadow = self.shadow_pin.pin(shadow);
                                shadow.refresh(list, v.address, size_u64);
                            }
                        }
                    }
                }
            }
            if dirty_min <= dirty_max {
                // SAFETY: an open list; the views name live host buffers.
                unsafe {
                    l.IASetVertexBuffers(
                        dirty_min as u32,
                        Some(&self.vb_host_views[dirty_min..=dirty_max]),
                    );
                }
            }
        }
        if indexed {
            let v = self.index;
            let bgen = crate::shadow::buffer_views_gen();
            let size_u64 = u64::from(v.size);
            if self.ib_host_valid
                && !self.ib_dirty
                && self.ib_host_list == list_ptr
                && self.ib_cache_bgen == bgen
            {
                let sptr = self.ib_host_shadow_ptr;
                if sptr != 0
                    && !self.buf_refreshed.hit_or_insert(sptr, v.address, size_u64, refresh_epoch)
                {
                    if let Some(shadow) = self.shadow_pin.get_live(sptr) {
                        shadow.refresh(list, v.address, size_u64);
                    } else if let Some(shadow) = crate::shadow::find_any(v.address, size_u64) {
                        let shadow = self.shadow_pin.pin(shadow);
                        shadow.refresh(list, v.address, size_u64);
                    }
                }
            } else {
                let shadow = if let Some(s) = self.shadow_pin.get_cached(v.address, size_u64) {
                    s
                } else if let Some(s) = crate::shadow::find_any(v.address, size_u64) {
                    self.shadow_pin.pin(s)
                } else {
                    self.ib_host_valid = false;
                    return false;
                };
                let sptr = std::sync::Arc::as_ptr(shadow) as usize;
                if !self.buf_refreshed.hit_or_insert(sptr, v.address, size_u64, refresh_epoch) {
                    shadow.refresh(list, v.address, size_u64);
                }
                let view = D3D12_INDEX_BUFFER_VIEW {
                    BufferLocation: shadow.gpu(v.address),
                    SizeInBytes: v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                    Format: DXGI_FORMAT(v.format as i32),
                };
                self.ib_host_view = view;
                self.ib_host_shadow_ptr = sptr;
                self.ib_host_valid = true;
                self.ib_dirty = false;
                self.ib_host_list = list_ptr;
                self.ib_cache_bgen = bgen;
                // SAFETY: an open list; the view names a live host buffer.
                unsafe { l.IASetIndexBuffer(Some(&self.ib_host_view)) };
            }
        }
        let depth_read_as_srv = self.depth != 0
            && self.depth_state == DEPTH_READ
            && {
                let (tested, read) = TESTED_DEPTH.get();
                read && tested == self.depth
            };
        let epoch = list.epoch();
        if epoch == 0 || self.targets_ready != (list_ptr, epoch, depth_read_as_srv) {
            const RENDER_TARGET: u32 = 0x4;
            let mut batch: [(This, u32); 16] = [(std::ptr::null(), 0); 16];
            let mut n = 0usize;
            for &t in &self.targets {
                if n < batch.len() {
                    batch[n] = (t as This, RENDER_TARGET);
                    n += 1;
                } else {
                    crate::list::ensure_state(list, t as This, RENDER_TARGET);
                }
            }
            if self.depth != 0 {
                // A depth texture shaders also write: what they wrote, first.
                list.twin_use(self.depth as This, false, true);
                // A view that writes neither plane keeps the texture readable:
                // the depth read state, together with the shader read states
                // if this draw's shaders read the same texture (the write state
                // put it out of the state those views need, and a move to it
                // and back for every such draw).
                let state = if self.depth_state == DEPTH_READ {
                    if depth_read_as_srv {
                        DEPTH_READ | SHADER_RESOURCE
                    } else {
                        DEPTH_READ
                    }
                } else {
                    DEPTH_WRITE
                };
                if n < batch.len() {
                    batch[n] = (self.depth as This, state);
                    n += 1;
                } else {
                    crate::list::ensure_state(list, self.depth as This, state);
                }
            }
            if n > 0 {
                crate::list::ensure_states(list, &batch[..n]);
            }
            self.targets_ready = (list_ptr, list.epoch(), depth_read_as_srv);
        }
        true
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    /// Phase A X-ray: `[0]=total_bind_ns, [1]=early_tex_ns, [2]=tables_ns, [3]=heap_bufs_ns, [4]=bind_calls`.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        struct BindXray {
            t0: Option<std::time::Instant>,
            early_ns: u64,
            tables_ns: u64,
            heap_bufs_ns: u64,
        }
        impl Drop for BindXray {
            fn drop(&mut self) {
                let Some(t0) = self.t0 else { return };
                let total = t0.elapsed().as_nanos() as u64;
                DRAW_BIND_SPLIT[0].fetch_add(total, Ordering::Relaxed);
                DRAW_BIND_SPLIT[1].fetch_add(self.early_ns, Ordering::Relaxed);
                DRAW_BIND_SPLIT[2].fetch_add(self.tables_ns, Ordering::Relaxed);
                DRAW_BIND_SPLIT[3].fetch_add(self.heap_bufs_ns, Ordering::Relaxed);
                DRAW_BIND_SPLIT[4].fetch_add(1, Ordering::Relaxed);
            }
        }
        let xray_on = crate::list::thin::xray_thin();
        let mut xray = BindXray {
            t0: xray_on.then(std::time::Instant::now),
            early_ns: 0,
            tables_ns: 0,
            heap_bufs_ns: 0,
        };
        let l = &list.list;
        // Textures picked by index, before anything asks for them.
        let t_early = xray_on.then(std::time::Instant::now);
        self.early_textures(list, p, compute);
        if let Some(t) = t_early {
            xray.early_ns = t.elapsed().as_nanos() as u64;
        }
        if crate::host::walls_trace() {
            self.walls_census(p, compute);
        }
        // A list without a view heap: one of the title's for the views the
        // host itself puts into heap slots.
        if self.heaps[0] == 0
            && p.stages.iter().any(|s| !s.root_uavs.is_empty() || !s.root_srvs.is_empty())
            && let Some(heap) = crate::descriptor::lent_heap()
        {
            once!("a dispatch without a view heap that needs one gets the title's");
            self.heaps[0] = heap;
        }
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them, with both a view heap and a sampler heap bound.
        // When the title omitted a sampler heap and dynamic samplers are on,
        // ALWAYS bind the dedicated 2048-slot dynamic sampler heap (slot 0
        // holds the exact same default point-clamp fallback) so draws with and
        // without immediate samplers never ping-pong `SetDescriptorHeaps`.
        let title_sampler_host = (self.heaps[1] != 0)
            .then(|| crate::descriptor::heap(self.heaps[1] as This).host())
            .flatten();
        let use_dedicated_sampler = if title_sampler_host.is_none() {
            crate::pipeline::host::dynamic_samplers()
        } else {
            p.has_immediate_samplers
                && title_sampler_host
                    .and_then(|h| h.sampler_pool())
                    .is_none_or(|pool| pool.is_exhausted())
        };
        if !self.host_heaps_set
            || self.host_heaps != self.heaps
            || self.host_sampler_dedicated != use_dedicated_sampler
        {
            let mut view_heap: Option<ID3D12DescriptorHeap> = None;
            let mut sampler_heap: Option<ID3D12DescriptorHeap> = None;
            for &h in &self.heaps {
                if h == 0 {
                    continue;
                }
                let title_heap = crate::descriptor::heap(h as This);
                if let Some(host_heap) = title_heap.host() {
                    if title_heap.samplers() {
                        if !use_dedicated_sampler {
                            sampler_heap = Some(host_heap.heap.clone());
                        }
                    } else {
                        view_heap = Some(host_heap.heap.clone());
                    }
                }
            }
            if view_heap.is_none() {
                view_heap = crate::host::host().and_then(|h| h.fallback_view_heap().cloned());
            }
            if use_dedicated_sampler {
                sampler_heap = crate::host::host()
                    .and_then(|h| h.immediate_sampler_heap().map(|d| d.heap().clone()));
            } else if sampler_heap.is_none() {
                sampler_heap = crate::host::host().and_then(|h| h.fallback_sampler_heap().cloned());
            }
            let mut heaps: Vec<Option<ID3D12DescriptorHeap>> = Vec::with_capacity(2);
            if let Some(h) = view_heap {
                list.keep(&h);
                heaps.push(Some(h));
            }
            if let Some(h) = sampler_heap {
                list.keep(&h);
                heaps.push(Some(h));
            }
            if !heaps.is_empty() {
                // SAFETY: an open list and shader-visible heaps.
                unsafe { l.SetDescriptorHeaps(&heaps) };
            }
            self.host_heaps = self.heaps;
            self.host_heaps_set = true;
            self.host_sampler_dedicated = use_dedicated_sampler;
            self.host_roots = [0; 2];
            self.host_sampler_tables = [[(0, 0); 2]; 2];
            self.root_cache[0].clear();
            self.root_cache[1].clear();
        }
        // The depth target a draw only tests, for the views of it that the
        // draw's shaders read (`readable`).
        let tested = if !compute && self.depth_state == DEPTH_READ {
            self.depth
        } else {
            0
        };
        TESTED_DEPTH.set((tested, false));
        let root = p.root.as_raw() as usize;
        let kind_idx = usize::from(compute);
        if self.host_roots[kind_idx] != root {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
            self.host_roots[kind_idx] = root;
            self.host_sampler_tables[kind_idx] = [(0, 0); 2];
            self.root_cache[kind_idx].clear();
        }
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        if self.host_pipeline != p.pso.as_raw() as usize {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(&p.pso) };
            self.host_pipeline = p.pso.as_raw() as usize;
            // The title may release the pipeline before it submits the list.
            list.bind_pipeline(&p.name, &p.pso, &p.root);
        }
        let sampler_pool = if p.has_immediate_samplers {
            if !self.host_sampler_dedicated {
                title_sampler_host.and_then(|h| h.sampler_pool())
            } else {
                crate::host::host().and_then(|h| h.immediate_sampler_heap().map(|d| d.pool()))
            }
        } else {
            None
        };
        for (stage_idx, stage) in p.stages.iter().enumerate() {
            if let Some(imm) = &stage.immediate_samplers {
                let (Some(pool), Some(host)) = (sampler_pool, crate::host::host()) else {
                    once!("a draw with dynamic immediate samplers had no sampler table pool");
                    return false;
                };
                let Some(gpu) = imm.resolve_gpu(pool, &host.device) else {
                    once!("a draw whose dynamic sampler table could not be allocated is dropped");
                    return false;
                };
                let key = (imm.param, gpu);
                let cached_slot = self.host_sampler_tables[kind_idx].get_mut(stage_idx);
                if cached_slot.as_deref() != Some(&key) {
                    // SAFETY: an open list, matching shader-visible sampler heap bound
                    // above, and `gpu` points to a valid sampler descriptor table in it.
                    unsafe {
                        let handle = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu };
                        if compute {
                            l.SetComputeRootDescriptorTable(imm.param, handle);
                        } else {
                            l.SetGraphicsRootDescriptorTable(imm.param, handle);
                        }
                    }
                    if let Some(slot) = cached_slot {
                        *slot = key;
                    }
                }
            }
            let t = stage.translated();
            STORES.set(t.stores);
            if t.stores && crate::picked::on() && crate::picked::picks(&stage.shader, &t.picks) {
                crate::picked::runs_in(list);
            }
            let t_tbl = xray_on.then(std::time::Instant::now);
            let made = self.tables(list, &t.tables, compute);
            if let Some(t) = t_tbl {
                xray.tables_ns += t.elapsed().as_nanos() as u64;
            }
            STORES.set(true);
            if made.iter().any(|m| m.1 == u32::MAX) {
                once!("a draw whose descriptor table found no free slots is dropped");
                return false;
            }
            if stage.shader.ambient.is_some() {
                self.ambient_tables.clear();
                self.ambient_tables.extend(made.iter().copied());
            }
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let writes = (t.stores || !write_skip())
                && !crate::pipeline::builder_quarantined(self.pipeline as This);
            // Title memory by address: what the shader finds it by.
            let memory = if t.host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY) {
                // Only through a store by address: what it stores through
                // views is declared with them.
                let use_ = if crate::pipeline::is_builder(self.pipeline as This) || writes && t.stores_by_address {
                    crate::memory::Use::Builds { back: writes }
                } else {
                    crate::memory::Use::Reads
                };
                let Some(ready) = self.memory_ready(list, &t, compute, use_) else {
                    once!("a shader that reads title memory by address without a view heap to hold its views: the draw is dropped");
                    return false;
                };
                Some(ready)
            } else {
                None
            };
            if let Some((param, dwords)) = stage.user_data {
                // (A root signature holds 64 dwords.)
                let mut room = [0u32; 64];
                let mut more = Vec::new();
                let values: &mut [u32] = match room.get_mut(..dwords as usize) {
                    Some(values) => values,
                    None => {
                        more.resize(dwords as usize, 0);
                        &mut more
                    }
                };
                // O(1) lookup table for freshly materialized table offsets
                // instead of an O(U * M) `made.iter().find(...)` per user-data dword.
                let mut made_mask = 0u64;
                let mut made_off = [0u32; 64];
                for &(slot, offset) in made.iter() {
                    let s = slot as usize;
                    if s < 64 && (made_mask & (1u64 << s)) == 0 {
                        made_mask |= 1u64 << s;
                        made_off[s] = offset;
                    }
                }
                for u in &t.host.user_data {
                    if let RootType::Other(kind) = u.root {
                        values[u.index as usize] =
                            self.host_word(compute, kind, u.slot, u.dword, memory.as_ref(), Some(list));
                        continue;
                    }
                    values[u.index as usize] = if u.root == RootType::Table && (u.slot as usize) < 64 {
                        if (made_mask >> u.slot) & 1 != 0 {
                            made_off[u.slot as usize]
                        } else {
                            self.user_value(compute, u.slot, u.root, u.dword)
                        }
                    } else if u.root == RootType::Table {
                        match made.iter().find(|m| m.0 == u.slot) {
                            Some(&(_, offset)) => offset,
                            None => self.user_value(compute, u.slot, u.root, u.dword),
                        }
                    } else {
                        self.user_value(compute, u.slot, u.root, u.dword)
                    };
                }
                #[cfg(feature = "diagnostics")]
                {
                    self.user.clear();
                    self.user.extend_from_slice(values);
                }
                let root_cache_on = root_bind_cache_on();
                if !root_cache_on || !self.root_cache[kind_idx].check_constants(param, values) {
                    // SAFETY: an open list; `values` covers the parameter.
                    unsafe {
                        if compute {
                            l.SetComputeRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                        } else {
                            l.SetGraphicsRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                        }
                    }
                }
            }
            let root_cache_on = root_bind_cache_on();
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for &(slot, param) in views {
                    if srv && slot == victory_shader::emit::SLOT_MEMORY {
                        // Ours: the directory of title memory by address.
                        if let Some(m) = &memory
                            && (!root_cache_on
                                || !self.root_cache[kind_idx]
                                    .check_scalar(param, CachedRoot::Srv(m.directory)))
                        {
                            // SAFETY: an open list; the directory lives as
                            // long as the process and the list holds it.
                            unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, m.directory);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, m.directory);
                                }
                            }
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_STRIDES {
                        // Ours, not the title's: the shader picks buffers
                        // from the view heap by an index it computes.
                        let t_hb = xray_on.then(std::time::Instant::now);
                        let hb = self.heap_buffers(list);
                        if let Some(t) = t_hb {
                            xray.heap_bufs_ns += t.elapsed().as_nanos() as u64;
                        }
                        match hb {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => {
                                if !root_cache_on
                                    || !self.root_cache[kind_idx]
                                        .check_scalar(param, CachedRoot::Srv(gpu))
                                {
                                    unsafe {
                                        if compute {
                                            l.SetComputeRootShaderResourceView(param, gpu);
                                        } else {
                                            l.SetGraphicsRootShaderResourceView(param, gpu);
                                        }
                                    }
                                }
                            }
                            None => once!("a shader picks buffers from a view heap that is not set"),
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_TABLE_STRIDES {
                        // Ours: the shader inspects typed view kinds for its
                        // descriptor tables only (already mirrored by `tables`),
                        // so bind the strides buffer without sweeping the heap.
                        match self.heap_strides(list) {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => {
                                if !root_cache_on
                                    || !self.root_cache[kind_idx]
                                        .check_scalar(param, CachedRoot::Srv(gpu))
                                {
                                    unsafe {
                                        if compute {
                                            l.SetComputeRootShaderResourceView(param, gpu);
                                        } else {
                                            l.SetGraphicsRootShaderResourceView(param, gpu);
                                        }
                                    }
                                }
                            }
                            None => once!("a shader inspects table view kinds without a view heap set"),
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_TAG_BASES {
                        match self.heap_tag_bases(list) {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => {
                                if !root_cache_on
                                    || !self.root_cache[kind_idx]
                                        .check_scalar(param, CachedRoot::Srv(gpu))
                                {
                                    unsafe {
                                        if compute {
                                            l.SetComputeRootShaderResourceView(param, gpu);
                                        } else {
                                            l.SetGraphicsRootShaderResourceView(param, gpu);
                                        }
                                    }
                                }
                            }
                            None => list.mark_untagged_write(),
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_V_HEAP {
                        match self.heap_v_heap(list) {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => {
                                if !root_cache_on
                                    || !self.root_cache[kind_idx]
                                        .check_scalar(param, CachedRoot::Srv(gpu))
                                {
                                    unsafe {
                                        if compute {
                                            l.SetComputeRootShaderResourceView(param, gpu);
                                        } else {
                                            l.SetGraphicsRootShaderResourceView(param, gpu);
                                        }
                                    }
                                }
                            }
                            None => once!("a shader reads SLOT_V_HEAP without a virtual CBV view heap set"),
                        }
                        continue;
                    }
                    let tabled = srv && crate::pipeline::host::bounded_root_srvs();
                    let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot))
                    else {
                        once!(slot, "a shader reads a root view the title did not set");
                        // A table left unset is undefined: a null view.
                        if tabled && !self.root_srv_table(list, None, param, compute, false) {
                            return false;
                        }
                        continue;
                    };
                    // The shader adds the bytes a raw view begins early by.
                    let biased = srv
                        && t.host.user_data.iter().any(|u| {
                            u.slot == slot
                                && u.root == RootType::Other(victory_shader::emit::USER_VIEW_BIAS)
                        });
                    if tabled {
                        if !self.root_srv_table(list, Some(address), param, compute, biased) {
                            return false;
                        }
                        continue;
                    }
                    let Some(mut gpu) = self.root_view(list, address, srv) else {
                        continue;
                    };
                    if biased {
                        gpu -= u64::from(self.host_word(
                            compute,
                            victory_shader::emit::USER_VIEW_BIAS,
                            slot,
                            0,
                            None,
                            Some(list),
                        ));
                    }
                    let want = if srv { CachedRoot::Srv(gpu) } else { CachedRoot::Cbv(gpu) };
                    if !root_cache_on || !self.root_cache[kind_idx].check_scalar(param, want) {
                        // SAFETY: an open list; the address is in live memory.
                        unsafe {
                            match (compute, srv) {
                                (false, false) => l.SetGraphicsRootConstantBufferView(param, gpu),
                                (false, true) => l.SetGraphicsRootShaderResourceView(param, gpu),
                                (true, false) => l.SetComputeRootConstantBufferView(param, gpu),
                                (true, true) => l.SetComputeRootShaderResourceView(param, gpu),
                            }
                        }
                    }
                }
            }
            if crate::host::write_tag::active() {
                static DRAW_ISOLATE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let isolate = *DRAW_ISOLATE
                    .get_or_init(|| std::env::var_os("VICTORY_WRITE_TAG_DRAW_ISOLATE").is_none_or(|v| v != "0"));
                // Shaders that only read `SLOT_MEMORY` (e.g. BVH traversal with
                // `Use::Reads`) still write-tag all of their buffer UAV stores;
                // only raw-address writers (`stores_by_address` / `is_builder`)
                // bypass write-tagging and require `card_pass` fallback.
                let untagged_stage = if isolate {
                    let raw_addr_writes =
                        crate::pipeline::is_builder(self.pipeline as This) || (writes && t.stores_by_address);
                    !victory_shader::emit::write_tag_emit()
                        || (t.host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY) && raw_addr_writes)
                } else {
                    !t.host.write_tagged()
                };
                if untagged_stage {
                    list.mark_untagged_write();
                }
            }
            for &(slot, param) in &stage.root_uavs {
                if slot == victory_shader::emit::SLOT_DIRTY_TAGS {
                    let gpu = crate::host::write_tag::uav_gpu();
                    if gpu != 0 {
                        if !root_cache_on
                            || !self.root_cache[kind_idx]
                                .check_scalar(param, CachedRoot::Uav(gpu))
                        {
                            // SAFETY: an open list; global DIRTY_TAGS lives for the process.
                            unsafe {
                                if compute {
                                    l.SetComputeRootUnorderedAccessView(param, gpu);
                                } else {
                                    l.SetGraphicsRootUnorderedAccessView(param, gpu);
                                }
                            }
                        }
                    } else {
                        list.mark_untagged_write();
                    }
                    continue;
                }
                if slot == victory_shader::emit::SLOT_FAULTS {
                    // Ours: where shaders note the pages they found empty.
                    if let Some(m) = &memory
                        && (!root_cache_on
                            || !self.root_cache[kind_idx]
                                .check_scalar(param, CachedRoot::Uav(m.faults)))
                    {
                        // SAFETY: an open list; the buffer lives as long as
                        // the process and the list holds it.
                        unsafe {
                            if compute {
                                l.SetComputeRootUnorderedAccessView(param, m.faults);
                            } else {
                                l.SetGraphicsRootUnorderedAccessView(param, m.faults);
                            }
                        }
                    }
                    continue;
                }
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(address)) => Some(address),
                    _ => {
                        once!(slot, "a shader writes through a root view the title did not set");
                        None
                    }
                };
                if !self.root_uav(list, address, param, compute, writes) {
                    return false;
                }
            }
        }
        // Depth textures it writes through unordered access: their colour
        // twins hold what they lack from here on.
        list.twins_written();
        true
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes), or as a root descriptor with
    /// `VICTORY_ROOT_SRV_DIRECT=1` (the dispatch is dropped then if there
    /// is nothing to bind). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer
    /// (`VICTORY_ROOT_UAV_MB` sets a limit for all three).
    fn root_uav(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        writes: bool,
    ) -> bool {
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let limit = *LIMIT.get_or_init(|| {
            std::env::var("VICTORY_ROOT_UAV_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(u64::MAX, |mb| mb << 20)
        });
        let find = |a: u64| {
            let s = crate::shadow::find(a, 1)?;
            // SAFETY: a live buffer.
            let flags = unsafe { s.buffer.GetDesc() }.Flags;
            if flags.0 & UNORDERED == 0 {
                once!("a root UAV of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a).min(limit);
            s.refresh(list, a, len);
            if writes {
                #[cfg(feature = "diagnostics")]
                crate::host::wide_write(a, len, self.pipeline);
                s.gpu_writes(list, a, len);
            }
        };
        if !crate::pipeline::host::bounded_root_srvs() {
            let Some((a, s)) = address.and_then(|a| Some((a, find(a)?))) else {
                once!("a root UAV with nothing to bind: the draw is dropped");
                return false;
            };
            ready(a, &s);
            // From the 16 bytes below: the shader adds the rest.
            // SAFETY: a live buffer.
            let base = unsafe { s.buffer.GetGPUVirtualAddress() };
            let gpu = base + ((s.gpu(a) - base) & !15);
            if !root_bind_cache_on()
                || !self.root_cache[usize::from(compute)]
                    .check_scalar(param, CachedRoot::Uav(gpu))
            {
                // SAFETY: an open list; the address is in a live buffer.
                unsafe {
                    if compute {
                        list.list.SetComputeRootUnorderedAccessView(param, gpu);
                    } else {
                        list.list.SetGraphicsRootUnorderedAccessView(param, gpu);
                    }
                }
            }
            return true;
        }
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root UAV without a bound view heap: the draw is dropped");
            return false;
        };
        let key = (std::ptr::from_ref(heap) as usize, address.unwrap_or(0));
        let (index, shadow) = match self.root_uav_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
                let Some(index) = host.dynamic(1).or_else(|| {
                    crate::host::settle_for_fence();
                    host.dynamic(1)
                }) else {
                    return false;
                };
                self.dynamic.push((key.0, host.id(), index, 1));
                if let Some((a, s)) = &shadow {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    let offset = s.gpu(*a) - base;
                    // Raw views start on 16 bytes: from the 16 bytes
                    // below, and the shader adds the rest to its offsets
                    // (`victory_shader::emit::USER_VIEW_BIAS`). (An address
                    // not on 16 bytes got a null view at first: the
                    // builder's counters are at such addresses.)
                    let bias = offset & 15;
                    host.raw_uav_at(index, &s.buffer, offset - bias, s.left(*a).min(limit) + bias);
                }
                if shadow.is_none() {
                    host.null_raw_uav_at(index);
                }
                self.root_uav_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                (index, shadow)
            }
        };
        if let Some((a, s)) = &shadow {
            ready(*a, s);
        }
        let handle = host.gpu_handle(index);
        if !root_bind_cache_on()
            || !self.root_cache[usize::from(compute)]
                .check_scalar(param, CachedRoot::Table(handle.ptr))
        {
            // SAFETY: an open list; the slot is in the bound view heap.
            unsafe {
                if compute {
                    list.list.SetComputeRootDescriptorTable(param, handle);
                } else {
                    list.list.SetGraphicsRootDescriptorTable(param, handle);
                }
            }
        }
        true
    }

    fn root_view(&mut self, list: &HostList, address: u64, srv: bool) -> Option<u64> {
        let limit = root_view_limit();
        let shadow = if let Some(s) = self.shadow_pin.get_cached(address, 1) {
            s
        } else {
            let s = crate::shadow::find(address, 1)?;
            self.shadow_pin.pin(s)
        };
        let len = shadow
            .left(address)
            .min(if srv { limit } else { 1 << 16 });
        let gpu = shadow.gpu(address);
        if srv || gpu % 256 == 0 {
            let sptr = std::sync::Arc::as_ptr(shadow) as usize;
            if !self.buf_refreshed.hit_or_insert(sptr, address, len, list.refresh_epoch()) {
                shadow.refresh(list, address, len);
            }
            #[cfg(feature = "diagnostics")]
            crate::book::root(gpu, len);
            return Some(gpu);
        }
        if let Some((_, gpu)) = list.place_constant(address as usize, len as usize) {
            return Some(gpu);
        }
        list.fill_scratch(address as *const u8, len)
    }

    /// Binds a root SRV as a one-view table
    /// ([`crate::pipeline::host::bounded_root_srvs`]): a raw view of the
    /// title buffer's host copy from `address` to the copy's end, or a null
    /// view (no address, no host copy, or an address not on 16 bytes). One
    /// dynamic slot per address per list, given back with the list's
    /// others. False if no slot could be had or no view heap is bound.
    fn root_srv_table(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        biased: bool,
    ) -> bool {
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root SRV without a bound view heap: the draw is dropped");
            return false;
        };
        // A view that begins early is another view than one that does not
        // (title addresses stay below bit 63).
        let key = (
            std::ptr::from_ref(heap) as usize,
            address.unwrap_or(0) | u64::from(biased) << 63,
        );
        let refresh_epoch = list.refresh_epoch();
        let index = if let Some((index, shadow)) = self.root_srv_slots.get(&key) {
            let index = *index;
            if let (Some(a), Some(s)) = (address, shadow) {
                let len = s.left(a);
                if !self.buf_refreshed.hit_or_insert(
                    std::sync::Arc::as_ptr(s) as usize,
                    a,
                    len,
                    refresh_epoch,
                ) {
                    s.refresh(list, a, len);
                }
            }
            index
        } else {
            let shadow = address.and_then(|a| crate::shadow::find(a, 1).map(|s| (a, s)));
            let Some(index) = host.dynamic(1).or_else(|| {
                crate::host::settle_for_fence();
                host.dynamic(1)
            }) else {
                return false;
            };
            self.dynamic.push((key.0, host.id(), index, 1));
            match &shadow {
                Some((a, s)) => {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    let offset = s.gpu(*a) - base;
                    if biased {
                        // From the 16 bytes below; the shader adds the
                        // rest (`victory_shader::emit::USER_VIEW_BIAS`).
                        let bias = offset & 15;
                        host.raw_at(index, &s.buffer, offset - bias, s.left(*a) + bias);
                    } else if offset.is_multiple_of(16) {
                        host.raw_at(index, &s.buffer, offset, s.left(*a));
                    } else {
                        // Raw views start on 16 bytes; one from the
                        // aligned start would shift every read.
                        once!(
                            address = format_args!("{a:#x}"),
                            "a root SRV not on 16 bytes reads zeros"
                        );
                        host.null_raw_at(index);
                    }
                    let len = s.left(*a);
                    if !self.buf_refreshed.hit_or_insert(
                        std::sync::Arc::as_ptr(s) as usize,
                        *a,
                        len,
                        refresh_epoch,
                    ) {
                        s.refresh(list, *a, len);
                    }
                }
                None => host.null_raw_at(index),
            }
            self.root_srv_slots
                .insert(key, (index, shadow.map(|(_, s)| s)));
            index
        };
        let handle = host.gpu_handle(index);
        if !root_bind_cache_on()
            || !self.root_cache[usize::from(compute)]
                .check_scalar(param, CachedRoot::Table(handle.ptr))
        {
            // SAFETY: an open list; the slot is in the bound view heap.
            unsafe {
                if compute {
                    list.list.SetComputeRootDescriptorTable(param, handle);
                } else {
                    list.list.SetGraphicsRootDescriptorTable(param, handle);
                }
            }
        }
        true
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    fn heap_buffers(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        // Stride buffers have aligned GPU addresses. Tag the list key so it
        // is distinct from aligned guest resource pointers.
        if !list.first_use(gpu as usize | 1) {
            return Some(gpu);
        }
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        // The pass itself once per frame: per list it ran up to 51 times a
        // frame over 81,000 views and 4,100 host copies, 18 s of every
        // frame (2026-11-24, run 11).
        // shortcut: what the title writes into such buffers between lists
        // of one frame is seen a frame late.
        let frame = crate::frame::current();
        if host.buffer_frame.swap(frame, Ordering::Relaxed) == frame {
            return Some(gpu);
        }
        let started = std::time::Instant::now();
        let mut stage = crate::timeline::span("the heap pass: begun, or done here");
        if crate::host::aside::on() {
            let at = std::ptr::from_ref(heap) as usize;
            list.refreshes_coming(move || {
                crate::descriptor::with_heap(at, |heap| {
                    // The list retains the original stride buffer. A newly
                    // allocated heap at the same CPU address has another one.
                    heap.host().filter(|h| h.strides_gpu() == Some(gpu)).map(|h| heap_buffer_pass(heap, h, frame))
                })
                    .flatten()
                    .unwrap_or_default()
            });
        } else {
            for (shadow, from, to) in heap_buffer_pass(heap, host, frame) {
                shadow.refresh(list, from, to - from);
            }
        }
        #[cfg(feature = "diagnostics")]
        let refreshed = std::time::Instant::now();
        stage.next("the heap pass: textures");
        let _ = self.heap_textures(list, heap, host, None);
        stage.end();
        #[cfg(feature = "diagnostics")]
        HEAP_SPLIT[2].fetch_add(refreshed.elapsed().as_nanos() as u64, Ordering::Relaxed);
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        Some(gpu)
    }

    /// The GPU address of the bound view heap's stride/kind table without
    /// running the bindless heap buffer/texture sweep (for shaders that only
    /// inspect descriptors already mirrored via their descriptor tables).
    fn heap_strides(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        // Tag bit 1 (distinct from `heap_buffers`'s `| 1` and aligned guest pointers).
        if list.first_use(gpu as usize | 2)
            && let Some(buffer) = host.strides_buffer()
        {
            list.keep(buffer);
        }
        Some(gpu)
    }

    /// Binds and pins the view heap's per-slot write-tag base table
    /// (`SLOT_TAG_BASES`) without sweeping the heap.
    fn heap_tag_bases(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.tag_bases_gpu()?;
        if list.first_use(gpu as usize | 3)
            && let Some(buffer) = host.tag_bases_buffer()
        {
            list.keep(buffer);
        }
        Some(gpu)
    }

    /// Binds and pins the view heap's per-slot virtual CBV descriptor table
    /// (`SLOT_V_HEAP`, `VICTORY_VIRTUAL_CBV=1`).
    fn heap_v_heap(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.v_heap_gpu()?;
        if list.first_use(gpu as usize | 4)
            && let Some(buffer) = host.v_heap_buffer()
        {
            list.keep(buffer);
        }
        Some(gpu)
    }

    /// Starting view-heap slot of the active view heap's persistent Raw SRV run
    /// (`USER_BUF_BASE`).
    #[inline]
    fn heap_vbuf_base(&self) -> u32 {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
            .and_then(|h| h.host())
            .map_or(0, |host| host.vbuf_base())
    }


    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written (the
    /// ray-tracing structure builder passes its buffers this way).
    #[cfg(feature = "diagnostics")]
    fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants(v) => {
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    /// Runs a dispatch on the host.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32, flags: u32) {
        // It may write the arguments a window holds clamped.
        self.window = None;
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        }
        // The ray-tracing structure builder's stages run all or none.
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_why("a stage of the ray-tracing structure builder, which is off".to_owned());
                self.list_dropped_roots([x, y, z]);
            }
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "a dispatch without a host pipeline dropped"
            );
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_drop(self.pipeline as This);
                self.list_dropped_roots([x, y, z]);
            }
            return;
        };
        if !p.compute {
            once!("a dispatch with a graphics pipeline");
            return;
        }
        if !self.bind(list, p, true) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            // A stage of the structure builder that cannot be bound is a
            // dropped stage: the others stop too.
            if crate::pipeline::is_builder(self.pipeline as This) {
                crate::pipeline::builder_rests("one of its dispatches could not be bound");
            }
            return;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z}"), true));
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_builder(self.pipeline as This) {
            crate::capture::op(list as *const _ as usize, || format!("builder {}", p.name));
            self.list_dropped_roots([x, y, z]);
        }
        // Counted in threads: whole groups of them, and the program is told
        // how many of the last one run, where it asks (its `bind` set that to
        // all of them).
        let size = (flags & THREAD_DIMENSIONS != 0 && thread_dimensions())
            .then(|| p.stages.first().and_then(|s| s.translated().threads))
            .flatten();
        let threads = [x, y, z];
        let [x, y, z] = size.map_or(threads, |size| dispatch_groups(threads, size));
        if size.is_some() {
            if !crate::pipeline::is_builder(self.pipeline as This) {
                once!(pipeline = p.name, "a dispatch counted in threads that is not the structure builder's");
            }
            if let Some((param, word)) = compute_word(p, victory_shader::emit::USER_DISPATCH_THREADS_X) {
                // SAFETY: an open list; the root signature has the word.
                unsafe { list.list.SetComputeRoot32BitConstant(param, threads[0], word) };
            }
        }
        // SAFETY: an open list with everything set.
        unsafe { list.list.Dispatch(x, y, z) };
        list.mark_uav_dirty();
        self.buffers_written();
        DISPATCHED.fetch_add(1, Ordering::Relaxed);
        if let Some(role) = p.stages.first().and_then(|s| s.shader.ambient)
            && crate::ambient::on()
            && self.ambient(list, p, role)
        {
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
        }
    }

    /// The stand-in for the indirect light after a dispatch of `p`
    /// (`crate::ambient`). Whether it recorded anything.
    fn ambient(&self, list: &HostList, p: &HostPipeline, role: crate::ambient::Role) -> bool {
        use crate::ambient::{AIR, DEPTH, LIGHT, MISS_DEPTH, MISS_LIGHT, MissNote, RADIANCE, Role, Views};
        let Some(t) = p.stages.first().map(|s| s.translated()) else {
            return false;
        };
        // Which surfaces the miss program's rays are of (its first root
        // constant): water's reflections are left as they are (the depth
        // here is of what lies under it).
        let layer = match role {
            Role::Miss => t
                .used
                .iter()
                .find(|u| u.root == RootType::Constants)
                .and_then(|u| match self.roots_ref(true).get(usize::from(u.slot)) {
                    Some(Root::Constants(c)) => c.first().copied(),
                    _ => None,
                })
                .unwrap_or(u32::MAX),
            _ => 0,
        };
        // The alpha layer only with VICTORY_AMBIENT_SPECULAR_ALPHA=1: its pixels
        // are of transparent surfaces (glass, foam, wakes on water) and the
        // depth read is the opaque one behind them; outdoors on water that is
        // the bottom, the reflected direction is wrong and the estimate dark
        // (play session 2026-11-27: dark patches on the water around a boat).
        // On again by default (2026-11-27): those dark patches were water tiles the tile
        // list had dropped (`VICTORY_LOOPS_WAVE`), not this; without it glass in a dark room
        // mirrors the bright sky (run fix2, spectacles 75 s into the opening). `=0`: off.
        let alpha_too = !std::env::var("VICTORY_AMBIENT_SPECULAR_ALPHA").is_ok_and(|v| v.trim() == "0");
        if role == Role::Miss
            && !(layer == crate::ambient::MISS_OPAQUE || (alpha_too && layer == crate::ambient::MISS_ALPHA))
        {
            crate::ambient::note_miss(MissNote::Water);
            return false;
        }
        let Some(heap) = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This).host()).flatten()
        else {
            return false;
        };
        let entry = |kind: ResourceType, (slot, offset): (u8, u32)| {
            t.used.iter().find(|u| {
                u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
            })?;
            let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return None;
            };
            // A view of a texture the title placed in its memory is a placed
            // record; its host texture is the one placed_texture names (run
            // final-3: the miss program's depth and most of its textures).
            let view = crate::descriptor::view(table + u64::from(offset) * 4)?;
            let view = crate::descriptor::host::placed_texture(&view).unwrap_or(view);
            let resource = match view {
                View::Shader(r, _) | View::Unordered(r, ..) => r,
                _ => return None,
            };
            let start = match self.ambient_tables.iter().find(|m| m.0 == slot) {
                Some(m) => m.1,
                None => self.user_value(true, slot, RootType::Table, 0),
            };
            let host = crate::resource::host_resource(resource as This)?;
            // SAFETY: a live resource.
            let desc = unsafe { host.GetDesc() };
            Some((desc, heap.gpu_handle((start + offset * 4) / 32)))
        };
        let at = match role {
            Role::Resolve => LIGHT,
            Role::Radiance => RADIANCE,
            Role::Air => AIR,
            Role::Miss => MISS_LIGHT,
        };
        // Variants of the miss program bind the rays' image and the depth at
        // other places of their tables than the one found first (run
        // final-1: 416 of 472 dispatches had "other tables"): where the
        // usual place has none, the first table entry of that kind that
        // fits (a 2D R11G11B10 image; a 2D 32-bit depth at least its size).
        // A depth-stencil texture's view of its stencil plane (formats
        // X32_TYPELESS_G8X24_UINT, X24_TYPELESS_G8_UINT, or a 2D view of plane
        // 1) is no depth: the estimate made of it puts every point far away
        // with its normal to the camera (flat floors). Seen in the capture
        // haze2: after the _ReflectiveCaustics variant 34fb51b8a0312e82 the
        // place (0,464) named #6481's stencil plane.
        // (The description's words are D3D12_SHADER_RESOURCE_VIEW_DESC's: its
        // union starts at word 4, so a 2D view's plane is word 6; word 5 is
        // its levels, which run final-3 mistook for the plane.)
        fn stencil_view(view: Option<View>) -> bool {
            let view = view.map(|v| crate::descriptor::host::placed_texture(&v).unwrap_or(v));
            match view {
                Some(View::Shader(_, Some(d))) => {
                    matches!(crate::resource::pc_format(d[0]), 22 | 47) || (d[1] == 4 && d[6] == 1)
                }
                _ => false,
            }
        }
        let stencil_at = |(slot, offset): (u8, u32)| {
            let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return false;
            };
            stencil_view(crate::descriptor::view(table + u64::from(offset) * 4))
        };
        let depth_like = |d: &D3D12_RESOURCE_DESC| {
            use windows::Win32::Graphics::Dxgi::Common::{
                DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
                DXGI_FORMAT_R24G8_TYPELESS, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS,
            };
            d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                && matches!(
                    d.Format,
                    DXGI_FORMAT_R32_TYPELESS
                        | DXGI_FORMAT_D32_FLOAT
                        | DXGI_FORMAT_R32G8X24_TYPELESS
                        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                        | DXGI_FORMAT_R24G8_TYPELESS
                        | DXGI_FORMAT_D24_UNORM_S8_UINT
                )
        };
        let scan = |kind: ResourceType, fits: &dyn Fn(&D3D12_RESOURCE_DESC) -> bool| {
            t.used
                .iter()
                .filter(|u| u.kind == kind && u.root == RootType::Table)
                .filter(|u| kind != ResourceType::Srv || !stencil_at((u.slot, u.table_offset_dwords)))
                .filter_map(|u| entry(kind, (u.slot, u.table_offset_dwords)))
                .find(|(desc, _)| fits(desc))
        };
        let image = match role {
            Role::Miss => entry(ResourceType::Uav, at).or_else(|| {
                scan(ResourceType::Uav, &|d| {
                    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.Format.0 == 26
                })
            }),
            _ => entry(ResourceType::Uav, at),
        };
        let usual_depth = |at: (u8, u32)| {
            if stencil_at(at) {
                static STENCIL: AtomicU64 = AtomicU64::new(0);
                if STENCIL.fetch_add(1, Ordering::Relaxed) == 0 {
                    tracing::info!(?role, ?at, "stand-in: the depth place names a stencil plane; another depth view of the tables is taken (counted once)");
                }
                None
            } else {
                entry(ResourceType::Srv, at)
            }
        };
        let depth = match role {
            Role::Resolve => usual_depth(DEPTH).or_else(|| {
                let size = image.as_ref().map(|(d, _)| (d.Width, d.Height));
                scan(ResourceType::Srv, &|d| depth_like(d) && size == Some((d.Width, d.Height)))
            }),
            Role::Miss => usual_depth(MISS_DEPTH)
                .filter(|(d, _)| {
                    image.as_ref().is_some_and(|(i, _)| {
                        d.Width.abs_diff(i.Width * 2) <= 1 && u64::from(d.Height).abs_diff(u64::from(i.Height) * 2) <= 1
                    })
                })
                .or_else(|| {
                let half = image.as_ref().map(|(d, _)| (d.Width, d.Height));
                // The picture's depth: twice the rays' image each way (run
                // final-4: a looser match took another depth texture, which the
                // size check then refused, "another image").
                scan(ResourceType::Srv, &|d| {
                    use windows::Win32::Graphics::Dxgi::Common::{
                        DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32_TYPELESS,
                        DXGI_FORMAT_R32G8X24_TYPELESS,
                    };
                    depth_like(d)
                        && matches!(
                            d.Format,
                            DXGI_FORMAT_R32_TYPELESS
                                | DXGI_FORMAT_D32_FLOAT
                                | DXGI_FORMAT_R32G8X24_TYPELESS
                                | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                        )
                        && half.is_some_and(|(w, h)| {
                            d.Width.abs_diff(w * 2) <= 1 && u64::from(d.Height).abs_diff(u64::from(h) * 2) <= 1
                        })
                })
            })
            .or_else(|| {
                // In the opening's cutscenes the miss program's own places hold no depth of
                // the picture (its usual place a 1x1 texture; run loops1: no stand-in for 80 s,
                // reflections of the bright sky in dark rooms and on eyes). The picture's
                // depth is still in the frame's table, at a place this program does not read
                // (capture haze2: place 752 of table 0, the depth plane of the depth-stencil
                // target; place 448 its stencil plane). So: every place of that table, the
                // depth-stencil target's depth plane first, then any 32-bit depth of that size.
                use windows::Win32::Graphics::Dxgi::Common::{
                    DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32_TYPELESS,
                    DXGI_FORMAT_R32G8X24_TYPELESS,
                };
                let (w, h) = image.as_ref().map(|(d, _)| (d.Width, d.Height))?;
                let Some(Root::Table(table)) = self.roots_ref(true).first() else { return None };
                let start = match self.ambient_tables.iter().find(|m| m.0 == 0) {
                    Some(m) => m.1,
                    None => self.user_value(true, 0, RootType::Table, 0),
                };
                let mut plain = None;
                for offset in (0..1600u32).step_by(8) {
                    let Some(view) = crate::descriptor::view(table + u64::from(offset) * 4) else { continue };
                    if stencil_view(Some(view.clone())) {
                        continue;
                    }
                    let view = crate::descriptor::host::placed_texture(&view).unwrap_or(view);
                    let View::Shader(resource, _) = view else { continue };
                    let Some(host) = crate::resource::host_resource(resource as This) else { continue };
                    // SAFETY: a live resource.
                    let d = unsafe { host.GetDesc() };
                    let fits = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                        && d.Width.abs_diff(w * 2) <= 1
                        && u64::from(d.Height).abs_diff(u64::from(h) * 2) <= 1;
                    if !fits {
                        continue;
                    }
                    let found = (d, heap.gpu_handle((start + offset * 4) / 32));
                    match d.Format {
                        DXGI_FORMAT_R32G8X24_TYPELESS | DXGI_FORMAT_D32_FLOAT_S8X24_UINT => {
                            static WIDE: AtomicU64 = AtomicU64::new(0);
                            if WIDE.fetch_add(1, Ordering::Relaxed) == 0 {
                                tracing::info!(offset, "reflections stand-in: the picture's depth taken from the frame's table, a place the miss program does not read (counted once)");
                            }
                            return Some(found);
                        }
                        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_D32_FLOAT if plain.is_none() => plain = Some(found),
                        _ => {}
                    }
                }
                plain
            }),
            Role::Radiance | Role::Air => image,
        };
        let (Some((of, image)), Some((seen, depth))) = (image, depth) else {
            once!(?role, "no stand-in for the indirect light: other tables");
            if role == Role::Miss {
                crate::ambient::note_miss(MissNote::NotReady);
                // Once per program: what its tables hold, so one run names
                // the place of the rays' image and of the depth.
                static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
                let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                if seen.len() < 16 && !seen.contains(&p.name) {
                    seen.push(p.name.clone());
                    let held: Vec<String> = t
                        .used
                        .iter()
                        .filter(|u| u.root == RootType::Table && matches!(u.kind, ResourceType::Uav | ResourceType::Srv))
                        .map(|u| {
                            let at = (u.slot, u.table_offset_dwords);
                            match entry(u.kind, at) {
                                Some((d, _)) => format!(
                                    "{:?}{:?} {}x{} f{} dim{}{}",
                                    u.kind,
                                    at,
                                    d.Width,
                                    d.Height,
                                    d.Format.0,
                                    d.Dimension.0,
                                    if stencil_at(at) { " stencil" } else { "" }
                                ),
                                None => format!("{:?}{:?} -", u.kind, at),
                            }
                        })
                        .collect();
                    tracing::info!(program = %p.name, tables = %held.join("; "), "reflections stand-in: a miss program whose rays' image or depth was not found");
                }
            }
            return false;
        };
        // (R32_UINT holding R9G9B9E5; R11G11B10_FLOAT.)
        let format = if role == Role::Resolve { 42 } else { 26 };
        let volume = of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        // The miss program's image is of half the picture's size, its depth
        // (32-bit) of the whole.
        let sizes = match role {
            Role::Miss => {
                use windows::Win32::Graphics::Dxgi::Common::{
                    DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32_FLOAT,
                    DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS,
                };
                matches!(
                    seen.Format,
                    DXGI_FORMAT_R32_TYPELESS
                        | DXGI_FORMAT_R32_FLOAT
                        | DXGI_FORMAT_D32_FLOAT
                        | DXGI_FORMAT_R32G8X24_TYPELESS
                        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                ) && seen.Width >= of.Width
                    && seen.Height >= of.Height
                    && seen.Width <= of.Width * 4
            }
            _ => (seen.Width, seen.Height) == (of.Width, of.Height),
        };
        if of.Format.0 != format || !sizes || volume != (role == Role::Air) {
            once!(?role, format = of.Format.0, "no stand-in for the indirect light: another image");
            if role == Role::Miss {
                crate::ambient::note_miss(MissNote::NotReady);
            }
            return false;
        }
        let ran = crate::ambient::after(list, role, &Views {
            image,
            depth,
            size: [of.Width as u32, of.Height],
            slices: u32::from(of.DepthOrArraySize),
            depth_size: [seen.Width as u32, seen.Height],
        });
        if ran && role == Role::Miss {
            crate::ambient::note_miss(MissNote::Ran(layer));
        }
        ran
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it draws into (a dispatch writes through its views below).
        if !compute {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{t:#x} {}x{} f{}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(text, " targets {targets:?} depth {:?} state [{}]", described(self.depth), p.state);
            // The title's scissor and viewport at this draw (the first of
            // each): the title draws what it sees through a
            // portal (a window, from inside a room) under the portal's
            // rectangle, and the listing did not say which draws those are.
            if let Some(r) = self.scissors.first() {
                let _ = write!(text, " scissor [{} {} {} {}]", r.left, r.top, r.right, r.bottom);
            }
            if let Some(v) = self.viewports.first() {
                let _ = write!(
                    text,
                    " viewport [{} {} {} {} depth {}..{}]",
                    v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
                );
            }
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                let v = match u.root {
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None, None),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                if let Some(Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = crate::shadow::find(*address, 1)
                        .map(|s| (s.gpu(*address), s.left(*address)));
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        if !compute && !list_slots().is_empty() {
            text.push_str(&self.slots_text());
        }
        text
    }

    /// For the frame listing, after a draw whose shader `VICTORY_LIST_SLOTS`
    /// names: the heap slots it will pick textures from by index, and what
    /// the title and the host hold there (one `~slot` line each), with the
    /// words they were read from (`~raw` lines, to decode offline what is
    /// not decoded here).
    ///
    /// Where the slots are, for the title's character shaders
    /// (`PS_DeferredPedTexturedNC`, from their native code): in the small
    /// buffers and constants of the draw's own table (every word of those
    /// that names a texture view gets a line); in the material record, at
    /// the byte offset the draw's constants (table 1, dword 56) hold at
    /// 0x1c, of the buffer at table 0, dword 160; and in the record at the
    /// byte offset the second root constant holds of the buffer at table 0,
    /// dword 688. A word that is a small number by chance and names a
    /// texture gets a line too.
    #[cfg(feature = "diagnostics")]
    fn slots_text(&self) -> String {
        use std::fmt::Write;
        const MATERIALS: u32 = 160;
        const GLOBAL: u32 = 688;
        const DRAW_CONSTANTS: u32 = 56;
        let wanted = list_slots();
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return String::new();
        };
        let Some(stage) = p.stages.iter().find(|s| wanted.iter().any(|w| s.shader.hash.starts_with(w.as_str())))
        else {
            return String::new();
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return String::new();
        };
        let t = stage.translated();
        let mut text = String::new();
        let entry = |slot: u8, dwords: u32| -> Option<View> {
            let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(dwords) * 4)
        };
        let mut material = None;
        for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
            let label = format!("s{}+{}", u.slot, u.table_offset_dwords);
            let Some(view) = entry(u.slot, u.table_offset_dwords) else {
                let _ = write!(text, "\n    ~table {label} no view");
                continue;
            };
            let range = match &view {
                View::Constant(address, size) => Some((*address, u64::from(*size))),
                other => crate::descriptor::host::buffer_range(other),
            };
            match range {
                // A small buffer or constants: its words.
                Some((address, len)) if len <= 2048 => {
                    Self::slot_words(&mut text, heap, &label, address, len as usize);
                    if u.slot == 1 && u.table_offset_dwords == DRAW_CONSTANTS && len >= 0x20 {
                        let mut word = [0u8; 4];
                        if crate::host::read_into((address + 0x1c) as *const u8, &mut word) {
                            material = Some(u32::from_le_bytes(word));
                        }
                    }
                }
                Some(_) => {}
                // A texture read through the table: the title slot it sits in.
                None => {
                    let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                        continue;
                    };
                    match heap.index(table + u64::from(u.table_offset_dwords) * 4) {
                        Some(index) => text.push_str(&Self::slot_line(heap, &format!("table:{label}"), 0, index)),
                        None => {
                            let _ = write!(text, "\n    ~table {label} title=[{}]", view_state(Some(&view)));
                        }
                    }
                }
            }
        }
        let uses = |slot: u8, dwords: u32| {
            t.used.iter().any(|u| u.root == RootType::Table && u.slot == slot && u.table_offset_dwords == dwords)
        };
        if let Some(at) = material
            && uses(0, MATERIALS)
            && let Some((base, len)) = entry(0, MATERIALS).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~material record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "M", base + at, 64);
            }
            if at + 1936 + 512 <= len {
                Self::slot_words(&mut text, heap, "M+1936", base + at + 1936, 512);
            }
        }
        if uses(0, GLOBAL)
            && let Some(slot) = t.used.iter().find(|u| u.root == RootType::Constants).map(|u| u.slot)
            && let Some(Root::Constants(words)) = self.roots_ref(false).get(usize::from(slot))
            && let Some(&at) = words.get(1)
            && let Some((base, len)) = entry(0, GLOBAL).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~root constants {words:08x?}: record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "G", base + at, 64);
            }
        }
        text
    }

    /// Up to 512 bytes of title memory at `address` as hex words (a `~raw`
    /// line), and a `~slot` line for every word of them that names a
    /// texture view in `heap`.
    #[cfg(feature = "diagnostics")]
    fn slot_words(text: &mut String, heap: &crate::descriptor::Heap, label: &str, address: u64, len: usize) {
        use std::fmt::Write;
        let mut bytes = vec![0u8; len.min(512) & !3];
        if bytes.is_empty() || !crate::host::read_into(address as *const u8, &mut bytes) {
            let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}: unreadable");
            return;
        }
        let words: Vec<u32> =
            bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
        let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}:");
        for w in &words {
            let _ = write!(text, " {w:08x}");
        }
        for (i, &index) in words.iter().enumerate() {
            let names = index != 0
                && heap
                    .handle(index)
                    .and_then(crate::descriptor::view)
                    .as_ref()
                    .is_some_and(crate::descriptor::host::is_texture_view);
            if names {
                text.push_str(&Self::slot_line(heap, label, i * 4, index));
            }
        }
    }

    /// One `~slot` line: where the slot number was read (`from`, byte
    /// `at`), what the title's heap holds in slot `index` with the state
    /// of that texture ([`view_state`]), what the host slot was made from,
    /// and what the queue of textures picked by index knows of it.
    #[cfg(feature = "diagnostics")]
    fn slot_line(heap: &crate::descriptor::Heap, from: &str, at: usize, index: u32) -> String {
        let title = heap.handle(index).and_then(crate::descriptor::view);
        let host: String = heap
            .host()
            .and_then(|h| h.describe_slot(index))
            .unwrap_or_else(|| "none".into())
            .chars()
            .take(90)
            .collect();
        let queue = match heap.host() {
            Some(h) => h.texture_slot_state(index, crate::frame::current()),
            None => "no host heap".into(),
        };
        format!(
            "\n    ~slot from={from}+{at:#x} slot={index} title=[{}] host=[{host}] queue=[{queue}]",
            view_state(title.as_ref())
        )
    }

    /// A mesh draw under `VICTORY_MESH_TEST=scissor` rasterises one pixel:
    /// the scissors before it (`on`), the title's after it.
    fn mesh_scissor(&self, list: &HostList, on: bool) {
        if mesh_test() != 2 {
            return;
        }
        if on {
            let one = RECT { left: 0, top: 0, right: 1, bottom: 1 };
            crate::draw::scissors(list, &vec![one; self.scissors.len().max(1)]);
        } else if !self.scissors.is_empty() {
            crate::draw::scissors(list, &self.scissors);
        }
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        let ran = if mesh_test() != 1
            && mesh_kept(self.pipeline)
            && let Some(p) = self.prepare_for(list, false, true)
            && let Some(l6) = list.list6.as_ref()
        {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("mesh {x}"), false));
            self.mesh_scissor(list, true);
            #[cfg(feature = "diagnostics")]
            list.ran_indirect(p.pso.as_raw() as usize, &p.name, crate::host::indirects::DIRECT, x, &self.user);
            // (The host takes 65,535 groups in a dimension: more is
            // undefined there.)
            if x > 65_535 {
                once!(x, "a mesh dispatch of more groups than the host takes: cut");
            }
            // SAFETY: an open list with everything set.
            unsafe { l6.DispatchMesh(x.min(65_535), 1, 1) };
            list.mark_uav_dirty();
            self.drew(Some(p));
            self.mesh_scissor(list, false);
            DRAWN.fetch_add(1, Ordering::Relaxed);
            true
        } else {
            false
        };
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// The walls trace (`crate::host::walls_trace`): one log line per
    /// frame with the draws of its main pass (four or more colour targets)
    /// by scissor rectangle, and how often each of the title's culling
    /// programs was dispatched. The title clips what it draws
    /// through a window or door to that opening's rectangle while it holds
    /// the camera to be in a room (run 182, frame 1529: 1,386 draws under
    /// `531 0 1789 1337`); in a launch without the room's walls the same
    /// shot has no such rectangle (run 187, frame 1414). The line shows
    /// the frame in which that changes.
    fn walls_census(&self, p: &HostPipeline, compute: bool) {
        const CULL: [(&str, &str); 9] = [
            ("55679a0547649d0b", "tree"),
            ("89d08e561897d4e5", "tree_imposter"),
            ("9209777e8face9dd", "grass"),
            ("17af15c4015cb4b6", "prop"),
            ("fdd56d97a806bcca", "prop_nocull"),
            ("42f717f1b4d18e94", "simple"),
            ("1c4b3c0547e3e6fa", "slod"),
            ("9146291b38ea9ce1", "meshlet_args"),
            ("42683eebec081520", "depth_pyramid_cpu_occlusion"),
        ];
        type Census = (u64, std::collections::BTreeMap<[i32; 4], u32>, [u32; 9]);
        static CENSUS: std::sync::Mutex<Census> =
            std::sync::Mutex::new((u64::MAX, std::collections::BTreeMap::new(), [0; 9]));
        let frame = crate::frame::current();
        let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
        if census.0 != frame {
            let draws: u32 = census.1.values().sum();
            if draws > 0 {
                let mut rects: Vec<([i32; 4], u32)> = census.1.iter().map(|(r, n)| (*r, *n)).collect();
                rects.sort_unstable_by(|a, b| b.1.cmp(&a.1));
                let scissors: Vec<String> = rects
                    .iter()
                    .take(5)
                    .map(|(r, n)| format!("{} {} {} {} x{n}", r[0], r[1], r[2], r[3]))
                    .collect();
                let counts = census.2;
                let culling: Vec<String> = CULL
                    .iter()
                    .zip(counts)
                    .filter(|(_, n)| *n > 0)
                    .map(|(c, n)| format!("{}={n}", c.1))
                    .collect();
                tracing::info!(
                    frame = census.0,
                    main_pass_draws = draws,
                    rectangles = rects.len(),
                    scissors = ?scissors,
                    culling = ?culling,
                    "walls trace: the frame's main pass by scissor rectangle, and its culling dispatches"
                );
            }
            census.0 = frame;
            census.1.clear();
            census.2 = [0; 9];
        }
        if compute {
            for (i, c) in CULL.iter().enumerate() {
                if p.stages.iter().any(|s| s.shader.hash.as_str() == c.0) {
                    census.2[i] += 1;
                }
            }
        } else if self.targets.iter().filter(|&&t| t != 0).count() >= 4 {
            let r = self.scissors.first().map_or([0; 4], |r| [r.left, r.top, r.right, r.bottom]);
            *census.1.entry(r).or_insert(0) += 1;
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    pub(super) fn table_entry_in_heap(
        &mut self,
        list: &HostList,
        heap: &'static crate::descriptor::Heap,
        host: &'static crate::descriptor::host::HostHeap,
        handle: u64,
        declared_kind: Option<ResourceType>,
        ctx: &mut DirectBatchCtx,
    ) {
        let t0 = ctx.xray.then(std::time::Instant::now);
        let Some(index) = heap.index(handle) else {
            ctx.record_xray(7, t0);
            return;
        };
        let step = if heap.samplers() { 16u64 } else { 32u64 };
        if index >= host.count() || (handle - heap.start) % step + 12 > step {
            ctx.record_xray(7, t0);
            return;
        }
        // SAFETY: `handle` lies within a validated descriptor slot of `heap`
        // with at least 12 readable bytes remaining inside that slot.
        let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let raw_cbv = ctx.raw_cbv;
        let is_readonly = |k: ResourceType| k == ResourceType::Srv || (raw_cbv && k == ResourceType::Cbv);
        let dedup = ctx.dedup_enabled && declared_kind.is_some_and(is_readonly);
        let refresh_epoch = ctx.refresh_epoch;
        let quick_hit = host.quick_matches(index, words);
        let v_quick_hit = ctx.virtual_cbv && host.v_quick_matches(index, words);
        let (gens, tested) = if dedup {
            let gens = ctx.gens;
            let tested = TESTED_DEPTH.get();
            if (quick_hit || v_quick_hit)
                && let Some(depth_hit) = self.direct_ready.hit(
                    handle,
                    words,
                    ctx.tex_srv_epoch,
                    refresh_epoch,
                    gens,
                    tested.0,
                    quick_hit,
                    v_quick_hit,
                )
            {
                if depth_hit {
                    TESTED_DEPTH.set((tested.0, true));
                }
                ctx.record_xray(0, t0);
                return;
            }
            (gens, tested)
        } else {
            (0, (0, false))
        };
        if ctx.xray {
            if !dedup {
                ctx.xray_why[0] += 1;
            } else if !quick_hit && !v_quick_hit {
                ctx.xray_why[1] += 1;
            } else {
                ctx.xray_why[2] += 1;
            }
        }
        if ctx.virtual_cbv {
            let cbv = crate::descriptor::constant_from_words(words).or_else(|| {
                if declared_kind == Some(ResourceType::Cbv)
                    && crate::descriptor::is_view_record(words)
                {
                    match crate::descriptor::view_from_words(words) {
                        Some(crate::descriptor::View::Constant(a, s)) => Some((a, s)),
                        _ => None,
                    }
                } else {
                    None
                }
            });
            if let Some((address, size)) = cbv {
                let req_bytes = u64::from(size.min(64 << 10)).next_multiple_of(4);
                // Zero-atomic fast path: 16B-aligned offset in a verified non-overlapped
                // pinned shadow guarantees `view_home` is a no-op.
                let resolved_cbv = if size > 0
                    && let Some(pinned) = self.shadow_pin.get_cached(address, req_bytes)
                    && let Some(offset) = pinned.offset_in(address).map(|_| pinned.offset(address))
                    && offset.is_multiple_of(16)
                {
                    Some((std::sync::Arc::as_ptr(pinned) as usize, offset, req_bytes))
                } else {
                    crate::descriptor::host::resolve_virtual_cbv(address, size).map(|(s, off, b)| {
                        let s = self.shadow_pin.pin(s);
                        (std::sync::Arc::as_ptr(s) as usize, off, b)
                    })
                };
                if let Some((sptr, offset, bytes)) = resolved_cbv
                    && let Some(shadow) = self.shadow_pin.get_live(sptr)
                    && host.mirror_virtual_cbv(index, words, shadow, offset, bytes)
                {
                    if !self
                        .buf_refreshed
                        .hit_or_insert(sptr, address, bytes, refresh_epoch)
                    {
                        shadow.refresh(list, address, bytes);
                    }
                    host.slot_tabled_in(index, ctx.frame);
                    if dedup {
                        self.direct_ready.insert(
                            handle,
                            words,
                            refresh_epoch,
                            gens,
                            0,
                            false,
                            true,
                            QUICK_VIRTUAL,
                        );
                    }
                    ctx.record_xray(1, t0);
                    return;
                }
                if size == 0 {
                    host.write_vcbv_null(index);
                    host.slot_tabled_in(index, ctx.frame);
                    ctx.record_xray(1, t0);
                    return;
                }
                if let Some((buffer, base_gpu, gpu, to)) = list.scratch_held_with_base(u64::from(size))
                    && let Some((copy_slot, local_off, clamped)) =
                        host.vbuf_slot_for_resource(&buffer, gpu - base_gpu, u64::from(size))
                {
                    list.defer_fill(to, address as *const u8, size as usize);
                    host.write_vcbv(index, copy_slot, local_off, clamped);
                    host.v_quick_is(index, 0);
                    crate::descriptor::host::VCBV_STATS[1].fetch_add(1, Ordering::Relaxed);
                    host.slot_tabled_in(index, ctx.frame);
                    ctx.record_xray(1, t0);
                    return;
                }
                host.write_vcbv_null(index);
                host.slot_tabled_in(index, ctx.frame);
                ctx.record_xray(1, t0);
                return;
            } else if declared_kind == Some(ResourceType::Cbv)
                && !crate::descriptor::is_view_record(words)
            {
                host.write_vcbv_null(index);
                host.slot_tabled_in(index, ctx.frame);
                ctx.record_xray(1, t0);
                return;
            }
        }
        if raw_cbv
            && let Some((address, size)) = crate::descriptor::constant_from_words(words)
        {
            if let Some((shadow, offset, bytes, _)) = crate::descriptor::host::resolve_raw_cbv(address, size)
                && host.mirror_raw_cbv(index, words, &shadow, offset, bytes)
            {
                if !self.buf_refreshed.hit_or_insert(
                    std::sync::Arc::as_ptr(&shadow) as usize,
                    address,
                    bytes,
                    refresh_epoch,
                ) {
                    shadow.refresh(list, address, bytes);
                }
                host.slot_tabled_in(index, ctx.frame);
                if dedup {
                    self.direct_ready
                        .insert(handle, words, refresh_epoch, gens, 0, false, true, QUICK_D3D);
                }
                ctx.record_xray(1, t0);
                return;
            }
            // Fallback for zero-sized, unbacked, or non-16B-aligned CBVs: copy
            // into 256B-aligned list scratch and bind as a Raw SRV.
            if size > 0
                && let Some((buffer, base_gpu, gpu, to)) = list.scratch_held_with_base(u64::from(size))
            {
                let heap_ptr = std::ptr::from_ref(heap) as usize;
                list.defer_constants_batch(&[(to as usize, address as usize, size as usize, (heap_ptr, index))]);
                host.constant_at_title_slot(index, &buffer, Some(base_gpu), gpu, size);
                host.slot_tabled_in(index, ctx.frame);
                ctx.record_xray(1, t0);
                return;
            }
            let _ = host.mirror_words(index, handle, words, true);
            host.slot_tabled_in(index, ctx.frame);
            ctx.record_xray(1, t0);
            return;
        }
        // Ultra-fast lock-free thread-local metadata cache for already-mirrored
        // direct Texture SRVs (`quick_hit == true`): avoids `mirror_words` ->
        // `view_at` -> `View::clone` -> `placed_texture` -> `host_copy` locks
        // on the first read of each texture in a new command list.
        if dedup
            && quick_hit
            && declared_kind == Some(ResourceType::Srv)
            && let Some(meta) = direct_tex_meta_lookup(words, gens)
            && meta.kept_raw != 0
            && host.slot_kept_matches(index, meta.kept_raw)
        {
            let _ = crate::residency::take_staging_deferred();
            TESTED_DEPTH.set((tested.0, false));
            let info = crate::descriptor::host::ReadableInfo::TextureSrv {
                resource: meta.resource,
                title_written: meta.title_written,
                first_mip: meta.first_mip,
            };
            readable_fast_cached(
                list,
                ResourceType::Srv,
                &info,
                &mut self.buf_refreshed,
                refresh_epoch,
            );
            ctx.tex_srv_epoch = list.tex_srv_epoch();
            ctx.refresh_epoch = list.refresh_epoch();
            host.texture_slot_tabled_in(index, true, ctx.frame);
            let depth_hit = TESTED_DEPTH.get().1;
            TESTED_DEPTH.set((tested.0, tested.1 || depth_hit));
            if !crate::residency::take_staging_deferred() {
                self.direct_ready.insert(
                    handle,
                    words,
                    ctx.tex_srv_epoch,
                    gens,
                    tested.0,
                    depth_hit,
                    false,
                    QUICK_D3D,
                );
            }
            ctx.record_xray(2, t0);
            return;
        }
        // Stage C2: lock-free virtual Read-Only Buffer SRV mirror directly into
        // `SLOT_V_HEAP[index]` using `VBufPool` (zero `CreateShaderResourceView`,
        // zero `CopyDescriptorsSimple`, zero `made.lock`, zero `kept` refcounts).
        let mut quick_mask = QUICK_D3D;
        if ctx.virtual_buf_srv && declared_kind == Some(ResourceType::Srv) {
            if !crate::descriptor::is_view_record(words) {
                host.write_vcbv_null(index);
            } else {
                use crate::descriptor::host::VirtualBufSrvLookup;
                match crate::descriptor::host::lookup_virtual_buf_srv_words(words, |ptr| {
                    self.shadow_pin.contains_live(ptr)
                }) {
                    VirtualBufSrvLookup::VirtualOnlyPinned {
                        shadow_ptr,
                        address,
                        offset,
                        bytes,
                    } => {
                        if let Some(shadow) = self.shadow_pin.get_live(shadow_ptr)
                            && host.mirror_virtual_buf(index, words, shadow, offset, bytes)
                        {
                            if !self.buf_refreshed.hit_or_insert(
                                shadow_ptr,
                                address,
                                bytes,
                                refresh_epoch,
                            ) {
                                shadow.refresh(list, address, bytes);
                            }
                            host.slot_tabled_in(index, ctx.frame);
                            if dedup {
                                self.direct_ready.insert(
                                    handle,
                                    words,
                                    refresh_epoch,
                                    gens,
                                    0,
                                    false,
                                    true,
                                    QUICK_VIRTUAL,
                                );
                            }
                            ctx.record_xray(3, t0);
                            return;
                        }
                        host.mirror_virtual_buf_null(index, words);
                        host.slot_tabled_in(index, ctx.frame);
                        ctx.record_xray(3, t0);
                        return;
                    }
                    VirtualBufSrvLookup::VirtualOnly {
                        shadow,
                        address,
                        offset,
                        bytes,
                    } => {
                        let sptr = std::sync::Arc::as_ptr(&shadow) as usize;
                        let shadow = self.shadow_pin.pin(shadow);
                        if host.mirror_virtual_buf(index, words, shadow, offset, bytes) {
                            if !self
                                .buf_refreshed
                                .hit_or_insert(sptr, address, bytes, refresh_epoch)
                            {
                                shadow.refresh(list, address, bytes);
                            }
                            host.slot_tabled_in(index, ctx.frame);
                            if dedup {
                                self.direct_ready.insert(
                                    handle,
                                    words,
                                    refresh_epoch,
                                    gens,
                                    0,
                                    false,
                                    true,
                                    QUICK_VIRTUAL,
                                );
                            }
                            ctx.record_xray(3, t0);
                            return;
                        }
                        host.mirror_virtual_buf_null(index, words);
                        host.slot_tabled_in(index, ctx.frame);
                        ctx.record_xray(3, t0);
                        return;
                    }
                    VirtualBufSrvLookup::VirtualNull => {
                        host.mirror_virtual_buf_null(index, words);
                        host.slot_tabled_in(index, ctx.frame);
                        if dedup {
                            self.direct_ready.insert(
                                handle,
                                words,
                                refresh_epoch,
                                gens,
                                0,
                                false,
                                true,
                                QUICK_VIRTUAL,
                            );
                        }
                        ctx.record_xray(3, t0);
                        return;
                    }
                    VirtualBufSrvLookup::TypedAlsoPinned {
                        shadow_ptr,
                        offset,
                        bytes,
                    } => {
                        if let Some(shadow) = self.shadow_pin.get_live(shadow_ptr)
                            && let Some((copy_slot, local_off, clamped)) =
                                host.vbuf_slot_for_shadow(shadow, offset, bytes)
                        {
                            host.write_vcbv(index, copy_slot, local_off, clamped);
                            let key = u64::from(words[2]) << 32 | u64::from(words[1]);
                            host.v_quick_is(index, key);
                            quick_mask = QUICK_BOTH;
                            crate::descriptor::host::VBUF_SRV_STATS[3]
                                .fetch_add(1, Ordering::Relaxed);
                        } else {
                            host.write_vcbv_null(index);
                        }
                        // Fall through to standard D3D12 Typed SRV mirroring.
                    }
                    VirtualBufSrvLookup::TypedAlso {
                        shadow,
                        offset,
                        bytes,
                    } => {
                        let shadow = self.shadow_pin.pin(shadow);
                        if let Some((copy_slot, local_off, clamped)) =
                            host.vbuf_slot_for_shadow(shadow, offset, bytes)
                        {
                            host.write_vcbv(index, copy_slot, local_off, clamped);
                            let key = u64::from(words[2]) << 32 | u64::from(words[1]);
                            host.v_quick_is(index, key);
                            quick_mask = QUICK_BOTH;
                            crate::descriptor::host::VBUF_SRV_STATS[3]
                                .fetch_add(1, Ordering::Relaxed);
                        } else {
                            host.write_vcbv_null(index);
                        }
                        // Fall through to standard D3D12 Typed SRV mirroring.
                    }
                    VirtualBufSrvLookup::NotBuffer => {}
                }
            }
        }
        // Fast path through lock-free `THREAD_VIEW_L1` / `SharedViewPool`:
        // avoids `mirror_words` + `view_at` + `buffer_copy` + per-slot `CreateSRV`
        // for already-mirrored views and cached buffer overwrites.
        if let Some((entry_kind, is_tex, info)) =
            host.direct_lookup_or_mirror(index, words, ctx.frame, quick_hit)
        {
            if dedup {
                let _ = crate::residency::take_staging_deferred();
                TESTED_DEPTH.set((tested.0, false));
            }
            let kind = declared_kind.or(entry_kind);
            if let Some(k) = kind {
                readable_fast_cached(list, k, &info, &mut self.buf_refreshed, refresh_epoch);
                if is_tex || !is_readonly(k) {
                    ctx.tex_srv_epoch = list.tex_srv_epoch();
                    ctx.refresh_epoch = list.refresh_epoch();
                }
            }
            if is_tex {
                host.texture_slot_tabled_in(index, true, ctx.frame);
            } else {
                host.slot_tabled_in(index, ctx.frame);
            }
            if dedup {
                let depth_hit = TESTED_DEPTH.get().1;
                TESTED_DEPTH.set((tested.0, tested.1 || depth_hit));
                if !crate::residency::take_staging_deferred() {
                    let is_buffer = !is_tex;
                    let store_epoch = if is_buffer { ctx.refresh_epoch } else { ctx.tex_srv_epoch };
                    self.direct_ready.insert(
                        handle,
                        words,
                        store_epoch,
                        gens,
                        if is_buffer { 0 } else { tested.0 },
                        !is_buffer && depth_hit,
                        is_buffer,
                        quick_mask,
                    );
                }
            }
            ctx.record_xray(2, t0);
            return;
        }
        if let Some(view) = host.mirror_words(index, handle, words, true) {
            if ctx.xray && quick_hit {
                ctx.xray_why[3] += 1;
            }
            if dedup {
                let _ = crate::residency::take_staging_deferred();
                TESTED_DEPTH.set((tested.0, false));
            }
            let kind = declared_kind.or_else(|| view_kind(&view));
            let is_tex = crate::descriptor::host::is_texture_view(&view);
            let mut has_buf_copy = false;
            if !is_tex
                && let Some((shadow, address, len)) = crate::descriptor::host::buffer_copy(&view)
            {
                has_buf_copy = true;
                host.ensure_shows(index, handle, words, &shadow.buffer);
                if kind.is_some_and(is_readonly) {
                    if !self.buf_refreshed.hit_or_insert(
                        std::sync::Arc::as_ptr(&shadow) as usize,
                        address,
                        len,
                        refresh_epoch,
                    ) {
                        shadow.refresh(list, address, len);
                    }
                } else if let Some(k) = kind {
                    readable(list, k, &view);
                    ctx.tex_srv_epoch = list.tex_srv_epoch();
                    ctx.refresh_epoch = list.refresh_epoch();
                }
            } else if is_tex && kind == Some(ResourceType::Srv) {
                let info = crate::descriptor::host::ReadableInfo::resolve(&view);
                readable_fast_cached(
                    list,
                    ResourceType::Srv,
                    &info,
                    &mut self.buf_refreshed,
                    refresh_epoch,
                );
                ctx.tex_srv_epoch = list.tex_srv_epoch();
                ctx.refresh_epoch = list.refresh_epoch();
                if dedup
                    && let crate::descriptor::host::ReadableInfo::TextureSrv {
                        resource,
                        title_written,
                        first_mip,
                    } = info
                {
                    let kept_raw = host.slot_kept_raw(index);
                    if kept_raw != 0 {
                        direct_tex_meta_insert(
                            words,
                            gens,
                            kept_raw,
                            resource,
                            title_written,
                            first_mip,
                        );
                    }
                }
            } else if let Some(k) = kind {
                readable(list, k, &view);
                ctx.tex_srv_epoch = list.tex_srv_epoch();
                ctx.refresh_epoch = list.refresh_epoch();
            }
            // Up to date by this draw: not the texture pass's to make.
            if is_tex {
                host.texture_slot_tabled_in(index, true, ctx.frame);
            } else {
                host.slot_tabled_in(index, ctx.frame);
            }
            if dedup {
                let depth_hit = TESTED_DEPTH.get().1;
                TESTED_DEPTH.set((tested.0, tested.1 || depth_hit));
                if !crate::residency::take_staging_deferred() {
                    let is_buffer = !is_tex;
                    let store_epoch = if is_buffer { ctx.refresh_epoch } else { ctx.tex_srv_epoch };
                    self.direct_ready.insert(
                        handle,
                        words,
                        store_epoch,
                        gens,
                        if is_buffer { 0 } else { tested.0 },
                        !is_buffer && depth_hit,
                        is_buffer,
                        quick_mask,
                    );
                }
            }
            if ctx.xray {
                let bucket = if !is_tex && has_buf_copy && kind.is_some_and(is_readonly) {
                    3
                } else if is_tex && kind.is_some_and(is_readonly) {
                    4
                } else if kind.is_some_and(|k| !is_readonly(k)) {
                    5
                } else {
                    6
                };
                ctx.record_xray(bucket, t0);
            }
        } else if ctx.xray {
            ctx.record_xray(7, t0);
        }
    }


    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view(handle).as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        if crate::streamline::hudless_wanted() {
            self.before_shown_target(list, vertices == 3 && instances == 1);
        }
        let p = self.prepare(list, false);
        // A pipeline with the rectangle geometry stage draws the title's
        // vertices as they are; any other gets its rectangles expanded.
        let rects = self.topology == RECTANGLES && !p.is_some_and(|p| p.rects);
        let ran = p.is_some() && (!rects || self.rectangles(list, vertices, first));
        if ran {
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (vertices / 3 * 6, 0)
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            let frontend = if count == 3 && instances == 1 { self.native_frontend_viewport() } else { None };
            if let Some(viewport) = frontend {
                viewports(list, &[viewport]);
            }
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawInstanced(count, instances, from, first_instance)
            };
            list.mark_uav_dirty();
            if frontend.is_some() {
                viewports(list, &self.viewports);
            }
            self.drew(p);
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// With frame generation (`crate::streamline`), before a draw into one
    /// colour target without depth: if the target is one the title presents,
    /// the draw is told there, where the colour without the interface is
    /// copied in front of the title's interface composite. `triangle`: one
    /// triangle, one instance (the composite's shape). Only copies and
    /// barriers are recorded; the target is moved back to a render target by
    /// the draw's own preparation.
    fn before_shown_target(&self, list: &HostList, triangle: bool) {
        if self.depth != 0 {
            return;
        }
        let &[target] = self.targets.as_slice() else {
            return;
        };
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return;
        };
        if p.compute || p.mesh {
            return;
        }
        crate::streamline::before_target_draw(list, target as This, p, triangle);
    }

    /// Whether the bound pipeline completes rectangles itself, in the
    /// geometry stage rectangle pipelines get (`HostPipeline::rects`).
    fn completes_rects(&self) -> bool {
        crate::pipeline::host_pipeline(self.pipeline as This).is_some_and(|p| p.rects)
    }

    /// With a 1440p output (`VICTORY_NATIVE_1440P=1`, set by the runner when
    /// it patches the image for it): the frontend's last triangle is drawn
    /// in output pixels, but some screens project it against the legacy
    /// 3840x2160 canvas; for that draw the viewport is the canvas, so that
    /// the projection lands on the 2560x1440 target. The scissor and target
    /// stay 1440p. From DexNom's fork (`State::native_frontend_viewport`,
    /// GPL-3.0-or-later).
    fn native_frontend_viewport(&self) -> Option<D3D12_VIEWPORT> {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ENABLED.get_or_init(|| std::env::var("VICTORY_NATIVE_1440P").as_deref() == Ok("1"))
            || self.depth != 0
        {
            return None;
        }
        let [viewport] = self.viewports.as_slice() else {
            return None;
        };
        if (viewport.TopLeftX, viewport.TopLeftY, viewport.Width, viewport.Height) != (0.0, 0.0, 2560.0, 1440.0) {
            return None;
        }
        let pipeline = crate::pipeline::host_pipeline(self.pipeline as This)?;
        if !pipeline.stages.iter().any(|stage| stage.shader.hash == "0602c2384acbb3b2")
            || !pipeline.stages.iter().any(|stage| stage.shader.hash == "a78d088fa55aa495")
        {
            return None;
        }
        let Root::Table(table) = self.roots_ref(false).first()? else {
            return None;
        };
        let View::Constant(address, 480) = crate::descriptor::view(table.checked_add(64)?)? else {
            return None;
        };
        let mut matrix = [0u8; 64];
        if !crate::host::read_into(address.checked_add(64)? as *const u8, &mut matrix) {
            return None;
        }
        #[rustfmt::skip]
        let legacy_projection: [f32; 16] = [
            2.0 / 3840.0, 0.0, 0.0, 0.0,
            0.0, -2.0 / 2160.0, 0.0, 0.0,
            0.0, 0.0, -1.0, 0.0,
            -1.0, 1.0, 0.0, 1.0,
        ];
        if !matrix.as_chunks::<4>().0.iter().zip(legacy_projection).all(|(word, expected)| f32::from_le_bytes(*word) == expected)
        {
            return None;
        }
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| tracing::info!("the frontend's legacy 4K projection drawn on the 1440p target"));
        Some(D3D12_VIEWPORT { Width: 3840.0, Height: 2160.0, ..*viewport })
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&self, list: &HostList, count: u32, first: u32) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            if v.address == 0
                || stride == 0
                || u64::from(first + count) * stride > u64::from(v.size)
                || crate::shadow::find(from, rects * 3 * stride).is_none()
            {
                once!(slot, "rectangle vertices outside their buffer");
                return false;
            }
            let Some((gpu, to)) = list.scratch(rects * 6 * stride) else {
                return false;
            };
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            list.defer_host_read(from, n * 3 * stride, move || {
                // The vertices are read through the kernel, at submission; in
                // place only if that fails, with no change of mapping under
                // the read (see `crate::watch::title_memory_reading`): while
                // the world streams a change is under way most of the time,
                // and this is the thread that submits.
                let mut read = vec![0u8; n * 3 * stride];
                let held = (!crate::host::read_into(from as *const u8, &mut read)).then(crate::watch::title_memory_reading);
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded) and the scratch memory is the list's.
                let (src, dst) = unsafe {
                    (
                        if held.is_some() { std::slice::from_raw_parts(from as *const u8, n * 3 * stride) } else { &read[..] },
                        std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride),
                    )
                };
                crate::primitive::expand_rects(src, dst, stride, &elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: (rects * 6 * stride as u64) as u32,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.IASetVertexBuffers(slot, Some(&[view])) };
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        if crate::streamline::hudless_wanted() {
            self.before_shown_target(list, false);
        }
        // Indexed rectangles are drawn by the rectangle geometry stage
        // alone (nothing expands them on the CPU).
        let lost = self.topology == RECTANGLES && !self.completes_rects();
        if lost {
            once!("indexed rectangles not drawn");
        }
        let p = if !lost { self.prepare(list, true) } else { None };
        let ran = p.is_some();
        if ran {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawIndexedInstanced(indices, instances, first, base, first_instance)
            };
            list.mark_uav_dirty();
            self.drew(p);
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }
}

impl State {
    /// Shaders that can write buffers were recorded: arguments may be others
    /// from here on.
    fn buffers_written(&mut self) {
        match &mut self.batch {
            Some(batch) if batches() == 2 => batch.wrote = true,
            batch => *batch = None,
        }
    }

    /// A draw with the pipeline `p` was recorded (as [`State::buffers_written`]
    /// if its shaders can store to buffers).
    fn drew(&mut self, p: Option<&HostPipeline>) {
        if p.is_none_or(|p| p.stages.iter().any(|stage| stage.translated().stores)) {
            self.batch = None;
        }
    }

    /// A buffer was copied to: what was clamped of it ahead is clamped anew.
    pub(crate) fn copied(&mut self) {
        self.window = None;
        self.batch = None;
    }

    /// The title waits for earlier work (a barrier or a pipeline sync).
    pub(crate) fn synced(&mut self) {
        if self.batch.as_ref().is_some_and(|b| b.wrote) {
            self.batch = None;
        }
    }

    /// Where the clamped record of `kind` at `arguments` of the copy `args`
    /// is, from the open batch or a new one ([`batches`]): the scratch
    /// buffer, the offset, the step between records there (a slot), and
    /// whether the pass of a new batch was recorded for it. `None` if it
    /// cannot be clamped in one.
    fn batched(
        &mut self,
        list: &HostList,
        args: &std::sync::Arc<crate::shadow::Shadow>,
        arguments: u64,
        kind: u32,
    ) -> Option<(ID3D12Resource, u64, u32, bool)> {
        const SLOT: u32 = crate::indirect::batch::SLOT;
        const BATCH_USE: usize = usize::MAX - 0x78;
        const DISPATCH: u32 = 2;
        // Another host list, or this one after its reset ([`windows`]).
        if list.first_use(BATCH_USE) {
            self.batch = None;
        }
        // A draw after dispatches waits for them.
        if kind != DISPATCH {
            self.synced();
        }
        let (id, offset) = (args.id(), args.offset(arguments));
        if let Some(b) = &mut self.batch
            && let Some(at) = b.table.place(id, offset, kind)
        {
            return Some((b.scratch.clone(), at, SLOT, false));
        }
        self.batch = None;
        // What is held back runs before the new batch's pass.
        unsettle_indirect(list);
        let (mut table, scratch) = crate::indirect::open_batch(list, (id, &args.buffer), &argument_copies(args))?;
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
        let at = table.place(id, offset, kind)?;
        self.batch = Some(Batch { table, scratch: scratch.clone(), wrote: false });
        Some((scratch, at, SLOT, true))
    }

    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        // Skip before the argument clamp can mutate the indirect buffer.
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        }
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        };
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed by the pipeline's geometry stage: the
        // arguments stay the title's, three vertices a rectangle. They
        // cannot be expanded on the CPU, which does not know their count.
        // shortcut: in a pipeline without that stage, a rectangle with no
        // per-vertex inputs is drawn as its first triangle (three vertices,
        // half of it), and one with vertex buffers is not drawn.
        let made_rects = !p.rects
            && kind == DRAW
            && self.topology == RECTANGLES
            && !p.inputs.iter().any(|e| !e.per_instance);
        if made_rects {
            once!("indirect rectangles without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return false;
        }
        let len = u64::from(stride) * u64::from(max.max(1));
        let Some(args) = crate::shadow::find_any(arguments, len) else {
            why("arguments outside title buffers");
            return false;
        };
        let counter = match count {
            Some(at) => match crate::shadow::find_any(at, 4) {
                Some(s) => Some((s, at)),
                None => {
                    why("count outside title buffers");
                    return false;
                }
            },
            None => None,
        };
        let Some(signature) = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            .then(|| host_signature(kind, stride))
            .flatten()
        else {
            why("no host signature");
            return false;
        };
        if kind == MESH && (mesh_test() == 1 || !mesh_kept(self.pipeline)) {
            why("mesh draws are switched off (VICTORY_MESH_TEST=skip)");
            return false;
        }
        // One record without a count: clamped in a batch (`batches`).
        let batch = if batches() > 0 && max == 1 && count.is_none() {
            args.refresh(list, arguments, len);
            self.batched(list, &args, arguments, kind)
        } else {
            None
        };
        if batch.is_some() {
            self.window = None;
        }
        // A window of records clamped in one pass (`windows`): for single
        // records without a count buffer, drawn by shaders that store to no
        // buffer. Anything else ends the window: it uses the scratch buffer
        // or may write the arguments.
        const WINDOW_USE: usize = usize::MAX - 0x77;
        let offset = args.offset(arguments);
        let windowed = windows()
            && kind != DISPATCH
            && max == 1
            && count.is_none()
            && !p.stages.iter().any(|stage| stage.translated().stores);
        // Another host list (a new one after a cut, or this one after its
        // reset) has another scratch buffer, or this one's with old bytes.
        if !windowed || list.first_use(WINDOW_USE) {
            self.window = None;
        }
        let same = |w: &Window| w.copy == args.id() && w.kind == kind && w.stride == stride;
        let hit = self
            .window
            .as_ref()
            .filter(|w| same(w) && offset >= w.base)
            .filter(|w| (offset - w.base) % u64::from(w.step) == 0 && (offset - w.base) / u64::from(w.step) < u64::from(w.records))
            .map(|w| (w.scratch.clone(), offset - w.base, w.step, false));
        // The scratch buffer, the record's offset there, the step to the
        // next record there, and whether a clamp pass was recorded for it.
        let (bounded, at, step, clamped) = match batch.or(hit) {
            Some(hit) => hit,
            None => {
                // A record a short step after the last window's last one
                // (the same step as that window's, if it had one): the
                // title walks the buffer, so the ones that step apart
                // after it are clamped with it.
                let (step, records) = match &self.window {
                    Some(w) if windowed && same(w) => {
                        let last = w.base + u64::from(w.records - 1) * u64::from(w.step);
                        let step = offset.saturating_sub(last);
                        let walks = step >= u64::from(stride)
                            && step <= 256
                            && step % 4 == 0
                            && (w.records == 1 || step == u64::from(w.step));
                        if walks {
                            let fit = (args.left(arguments) / step).min(WINDOW_MOST) as u32;
                            (step as u32, (if w.records == 1 { 16 } else { w.records * 2 }).min(fit).max(1))
                        } else {
                            (stride, max)
                        }
                    }
                    _ => (stride, max),
                };
                args.refresh(list, arguments, len.max(u64::from(step) * u64::from(records)));
                if let Some((s, at)) = &counter {
                    s.refresh(list, *at, 4);
                }
                // Bounded first: the clamp binds a compute pipeline of its
                // own and copies clamped active records into a scratch
                // buffer at offset 0. What is held back runs before it.
                unsettle_indirect(list);
                let count_arg = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
                // More than the record asked for: a window clamped ahead,
                // whose unfilled slots must not spend the list's budget.
                let bounded = if windowed && records > 1 {
                    crate::indirect::bound_ahead(list, (&args.buffer, offset), (kind, step, records))
                } else {
                    crate::indirect::bound(list, (&args.buffer, offset), count_arg, (kind, step, records))
                };
                let Some(bounded) = bounded else {
                    self.window = None;
                    why("not bounded (no clamp, or arguments not 4-byte aligned)");
                    return false;
                };
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
                self.window = windowed.then(|| Window {
                    copy: args.id(),
                    kind,
                    stride,
                    step,
                    base: offset,
                    records,
                    scratch: bounded.clone(),
                });
                (bounded, 0, step, true)
            }
        };
        // Joined to the run before it, or weighed for the frame line
        // (`crate::indirect::merge`). When merge is off in non-diagnostics
        // builds, skip the two per-draw `list.indirect_run()` Mutex locks
        // (~8,500 locks/frame).
        use crate::indirect::merge;
        let joining = merge::on();
        let track_merge = joining || cfg!(feature = "diagnostics");
        let mut call = None;
        let mut verdict = merge::Verdict::First;
        let joined = if track_merge {
            let c = merge::Call {
                calls: list.title_calls(),
                rebinds: self.rebinds(),
                kind,
                pipeline: p.pso.as_raw() as usize,
                single: max == 1 && count.is_none(),
                alone: crate::pipeline::is_builder(self.pipeline as This) || kind == MESH && mesh_test() == 2,
                clamped,
                epoch: list.epoch(),
                buffer: bounded.as_raw() as usize,
                at,
                step,
            };
            let joined = {
                let mut run = list.indirect_run();
                verdict = merge::verdict(run.as_ref().map(|(r, _)| r), &c);
                // One record more for the execution held back, recorded with a
                // signature of the run's step; this one's binding would be the
                // same as the run's.
                let joined = verdict == merge::Verdict::Joins
                    && joining
                    && match run.as_mut() {
                        Some((r, Some(held))) => match host_signature(kind, r.step) {
                            Some(signature) => {
                                held.signature = signature;
                                r.join(&c, c.epoch);
                                true
                            }
                            None => false,
                        },
                        _ => false,
                    };
                if !joined {
                    // What is held back runs before this binding; a binding
                    // that fails halfway leaves the list as no run's.
                    list.record_held(&mut run);
                    if let Some((r, _)) = run.as_mut() {
                        r.settled = false;
                    }
                }
                joined
            };
            merge::count(verdict, joined);
            call = Some(c);
            joined
        } else {
            false
        };
        if !joined {
            let ran = match kind {
                DRAW | INDEXED => self.prepare_with(list, p, kind == INDEXED, false),
                MESH => self.prepare_with(list, p, false, true),
                DISPATCH => self.bind(list, p, true),
                _ => false,
            };
            if !ran {
                why("prepare failed");
                return false;
            }
            #[cfg(feature = "diagnostics")]
            list.note_op(|| {
                self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}"), kind == DISPATCH)
            });
            if let Some(c) = call
                && joining
                && c.single
                && !c.alone
            {
                let epoch = list.epoch();
                // Held back for the next ones to join.
                *list.indirect_run() = Some((
                    merge::Run::of(&c, epoch),
                    Some(merge::Held { signature: signature.clone(), buffer: bounded.clone() }),
                ));
                list.hold_indirect();
            } else {
                if kind == MESH {
                    self.mesh_scissor(list, true);
                }
                // SAFETY: an open list with everything set; the scratch buffer and
                // host copies are kept alive by the list, and the signature is cached.
                unsafe {
                    list.list.ExecuteIndirect(
                        &signature,
                        max,
                        &bounded,
                        at,
                        counter.as_ref().map(|(s, _)| &s.buffer),
                        counter.as_ref().map_or(0, |(s, at)| s.offset(*at)),
                    )
                };
                list.mark_uav_dirty();
                if kind == MESH {
                    self.mesh_scissor(list, false);
                }
                if let Some(c) = call {
                    let epoch = list.epoch();
                    let mut run = list.indirect_run();
                    match run.as_mut() {
                        Some((r, _)) if verdict == merge::Verdict::Joins => r.join(&c, epoch),
                        _ => *run = Some((merge::Run::of(&c, epoch), None)),
                    }
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        list.ran_indirect(p.pso.as_raw() as usize, &p.name, kind, max, &self.user);
        if kind == DISPATCH {
            self.buffers_written();
        } else {
            self.drew(Some(p));
        }
        // The stand-in for reflections after the program that gives rays
        // that found nothing the sky (`crate::ambient`, `Role::Miss`): the
        // execution held back is recorded first. (Not after one joined to
        // the run before: the tables noted are another program's.)
        if kind == DISPATCH
            && !joined
            && let Some(role @ crate::ambient::Role::Miss) = p.stages.first().and_then(|s| s.shader.ambient)
            && crate::ambient::on()
        {
            unsettle_indirect(list);
            if self.ambient(list, p, role) {
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
            }
        }
        // The scratch buffer stays readable as arguments: the next draw of
        // the window reads it with no barrier, and the next clamp moves it
        // back (`crate::indirect`).
        if kind == DISPATCH {
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
        } else {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        true
    }
}

/// Before something is recorded into `list` for an indirect execution (a
/// clamp pass, a binding): the execution held back is recorded first, and
/// the list's run is no longer one the next execution can join without
/// binding again ([`crate::indirect::merge`]).
fn unsettle_indirect(list: &HostList) {
    list.flush_indirect();
    if let Some((run, _)) = list.indirect_run().as_mut() {
        run.settled = false;
    }
}

/// `DispatchX`: the counts are threads (the console's dispatch initiator bit
/// "use thread dimensions"; DexNom/VIctory bc3cd4b0). Taken for groups, a
/// rehydration stage of the structure builder ran up to 64 times its threads
/// and stored over the structures after its own (runs light-1 to light-9).
const THREAD_DIMENSIONS: u32 = 0x20;

/// `VICTORY_THREAD_DIMENSIONS=0`: such counts are taken for groups, as before.
fn thread_dimensions() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THREAD_DIMENSIONS").is_none_or(|v| v != "0"))
}

/// The groups of `size` threads that hold `threads`.
fn dispatch_groups(threads: [u32; 3], size: [u32; 3]) -> [u32; 3] {
    std::array::from_fn(|i| threads[i].div_ceil(size[i]))
}

/// Where a compute pipeline's user data has a word the host computes: the
/// root parameter and the dword in it.
fn compute_word(p: &HostPipeline, kind: u32) -> Option<(u32, u32)> {
    let stage = p.stages.first().filter(|_| p.compute)?;
    let (param, _) = stage.user_data?;
    let word = stage.translated().host.user_data.iter().find(|u| u.root == RootType::Other(kind))?;
    Some((param, word.index))
}

#[cfg(test)]
mod thread_tests {
    use super::*;

    #[test]
    fn threads_are_counted_in_the_programs_groups() {
        assert_eq!(dispatch_groups([8847, 1, 1], [64, 1, 1]), [139, 1, 1]);
        assert_eq!(dispatch_groups([74, 1, 1], [64, 1, 1]), [2, 1, 1]);
        assert_eq!(dispatch_groups([32, 1, 1], [32, 1, 1]), [1, 1, 1]);
        assert_eq!(dispatch_groups([0, 12, 9], [64, 4, 4]), [0, 3, 3]);
    }
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once and cached per thread so indirect draws avoid global mutex contention.
fn host_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    thread_local! {
        static LOCAL: std::cell::RefCell<Vec<((u32, u32), ID3D12CommandSignature)>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }
    if let Some(hit) = LOCAL.with(|local| {
        local
            .borrow()
            .iter()
            .find(|(k, _)| *k == (kind, stride))
            .map(|(_, s)| s.clone())
    }) {
        return Some(hit);
    }
    static MADE: std::sync::Mutex<Vec<((u32, u32), ID3D12CommandSignature)>> =
        std::sync::Mutex::new(Vec::new());
    let signature = {
        let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
            s.clone()
        } else {
            let argument = D3D12_INDIRECT_ARGUMENT_DESC {
                Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
                ..Default::default()
            };
            let desc = D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: stride,
                NumArgumentDescs: 1,
                pArgumentDescs: &argument,
                NodeMask: 0,
            };
            let mut signature: Option<ID3D12CommandSignature> = None;
            // SAFETY: a description of one argument; no root arguments.
            let result = unsafe {
                crate::host::host()?.device.CreateCommandSignature(
                    &desc,
                    None::<&ID3D12RootSignature>,
                    &mut signature,
                )
            };
            if let Err(e) = result {
                once!(error = %e, kind, stride, "host command signature refused");
                return None;
            }
            let signature = signature?;
            made.push(((kind, stride), signature.clone()));
            signature
        }
    };
    LOCAL.with(|local| {
        local.borrow_mut().push(((kind, stride), signature.clone()));
    });
    Some(signature)
}

/// Gets what a shader reads or writes through a view ready: buffer data
/// copied, textures moved to the state they need.
pub(crate) fn view_kind(view: &View) -> Option<ResourceType> {
    match view {
        View::Shader(..) | View::Placed(false, ..) => Some(ResourceType::Srv),
        View::Unordered(..) | View::Placed(true, ..) => Some(ResourceType::Uav),
        View::Constant(..) if victory_shader::emit::table_cbv_raw() => Some(ResourceType::Cbv),
        _ => None,
    }
}

/// The host state a depth view needs of its texture: the read state if the
/// view writes no plane the format has (the title's read-only flags), else
/// the write state.
/// shortcut: whole textures have one state, so a view that writes one of
/// two planes counts as writing.
fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

/// A few things, up to `N` of them without memory of the heap: what a draw's
/// tables are gone through with, some six lists a stage.
pub(crate) struct Few<T, const N: usize> {
    few: [T; N],
    len: usize,
    /// All of them, if they are more.
    many: Vec<T>,
}

impl<T: Copy + Default, const N: usize> Default for Few<T, N> {
    fn default() -> Self {
        Few { few: [T::default(); N], len: 0, many: Vec::new() }
    }
}

impl<T: Copy, const N: usize> Few<T, N> {
    fn push(&mut self, what: T) {
        if self.many.is_empty() && self.len < N {
            self.few[self.len] = what;
            self.len += 1;
        } else {
            if self.many.is_empty() {
                self.many.extend_from_slice(&self.few);
            }
            self.many.push(what);
        }
    }
}

impl<T, const N: usize> std::ops::Deref for Few<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        if self.many.is_empty() { &self.few[..self.len] } else { &self.many }
    }
}

impl<T, const N: usize> std::ops::DerefMut for Few<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        if self.many.is_empty() { &mut self.few[..self.len] } else { &mut self.many }
    }
}

const QUICK_D3D: u8 = 1;
const QUICK_VIRTUAL: u8 = 2;
const QUICK_BOTH: u8 = QUICK_D3D | QUICK_VIRTUAL;

/// A table made afresh in dynamic slots, in a list ([`State::tables`]).
#[derive(Clone, Copy, Default)]
struct DirectReadyEntry {
    handle: u64,
    words: [u32; 3],
    epoch: u64,
    gens: u64,
    clear_gen: u32,
    tested_depth: usize,
    depth_hit: bool,
    is_buffer: bool,
    quick_mask: u8,
}

/// 4-way set-associative (512 sets × 4 ways = 2,048 entries) per-list cache of
/// direct descriptor slots already verified in this recording, with O(1)
/// generational `clear()` and multiplicative hashing to avoid power-of-2 ring
/// buffer thrashing.
struct DirectReadyCache {
    sets: Vec<[DirectReadyEntry; 4]>,
    victims: Vec<u8>,
    clear_gen: u32,
}

impl Default for DirectReadyCache {
    fn default() -> Self {
        Self {
            sets: Vec::new(),
            victims: Vec::new(),
            clear_gen: 1,
        }
    }
}

impl DirectReadyCache {
    const SETS: usize = 512;

    #[inline]
    fn set_idx(handle: u64) -> usize {
        let h = (handle >> 5).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((h ^ (h >> 29)) as usize) & (Self::SETS - 1)
    }

    #[inline]
    fn clear(&mut self) {
        self.clear_gen = self.clear_gen.wrapping_add(1);
        if self.clear_gen == 0 {
            self.clear_gen = 1;
            for set in &mut self.sets {
                for slot in set {
                    slot.clear_gen = 0;
                }
            }
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn hit(
        &self,
        handle: u64,
        words: [u32; 3],
        tex_srv_epoch: u64,
        refresh_epoch: u64,
        gens: u64,
        tested_depth: usize,
        d3d_quick_hit: bool,
        v_quick_hit: bool,
    ) -> Option<bool> {
        let set = self.sets.get(Self::set_idx(handle))?;
        let cg = self.clear_gen;
        for slot in set {
            if slot.clear_gen == cg
                && slot.handle == handle
                && slot.words == words
                && slot.gens == gens
            {
                let need_d3d = (slot.quick_mask & QUICK_D3D) != 0;
                let need_virt = (slot.quick_mask & QUICK_VIRTUAL) != 0;
                if (need_d3d && !d3d_quick_hit) || (need_virt && !v_quick_hit) {
                    return None;
                }
                return if slot.is_buffer {
                    (slot.epoch == refresh_epoch).then_some(false)
                } else {
                    (slot.epoch == tex_srv_epoch && slot.tested_depth == tested_depth)
                        .then_some(slot.depth_hit)
                };
            }
        }
        None
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn insert(
        &mut self,
        handle: u64,
        words: [u32; 3],
        epoch: u64,
        gens: u64,
        tested_depth: usize,
        depth_hit: bool,
        is_buffer: bool,
        quick_mask: u8,
    ) {
        if self.sets.is_empty() {
            self.sets.resize(Self::SETS, [DirectReadyEntry::default(); 4]);
            self.victims.resize(Self::SETS, 0);
        }
        let idx = Self::set_idx(handle);
        let set = &mut self.sets[idx];
        let cg = self.clear_gen;
        let entry = DirectReadyEntry {
            handle,
            words,
            epoch,
            gens,
            clear_gen: cg,
            tested_depth,
            depth_hit,
            is_buffer,
            quick_mask,
        };
        for slot in set.iter_mut() {
            if slot.clear_gen != cg || slot.handle == handle {
                *slot = entry;
                return;
            }
        }
        let v = (self.victims[idx] & 3) as usize;
        self.victims[idx] = self.victims[idx].wrapping_add(1);
        set[v] = entry;
    }
}

/// Zero-allocation per-thread L1 metadata cache (256 sets × 4 ways = 1,024
/// entries) for already-mirrored direct Texture SRVs (`quick_hit == true`).
/// Avoids `mirror_words` -> `view_at` -> `View::clone` -> `placed_texture` ->
/// `host_copy` locks on the first read of a texture in each command list.
#[derive(Clone, Copy, Default)]
struct DirectTexMetaEntry {
    words: [u32; 3],
    gens: u64,
    kept_raw: usize,
    resource: usize,
    first_mip: u32,
    title_written: bool,
}

struct DirectTexMetaL1 {
    sets: Vec<[DirectTexMetaEntry; 4]>,
    victims: Vec<u8>,
}

impl DirectTexMetaL1 {
    const SETS: usize = 256;

    fn new() -> Self {
        Self {
            sets: Vec::new(),
            victims: Vec::new(),
        }
    }

    #[inline]
    fn set_idx(words: [u32; 3]) -> usize {
        let key = (u64::from(words[2]) << 32) | u64::from(words[1]);
        let h = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((h ^ (h >> 24)) as usize) & (Self::SETS - 1)
    }

    #[inline]
    fn lookup(&self, words: [u32; 3], gens: u64) -> Option<DirectTexMetaEntry> {
        let set = self.sets.get(Self::set_idx(words))?;
        for &e in set {
            if e.resource != 0 && e.words == words && e.gens == gens {
                return Some(e);
            }
        }
        None
    }

    #[inline]
    fn insert(&mut self, entry: DirectTexMetaEntry) {
        if self.sets.is_empty() {
            self.sets.resize(Self::SETS, [DirectTexMetaEntry::default(); 4]);
            self.victims.resize(Self::SETS, 0);
        }
        let idx = Self::set_idx(entry.words);
        let set = &mut self.sets[idx];
        for slot in set.iter_mut() {
            if slot.resource == 0 || slot.words == entry.words || slot.gens != entry.gens {
                *slot = entry;
                return;
            }
        }
        let v = (self.victims[idx] & 3) as usize;
        self.victims[idx] = self.victims[idx].wrapping_add(1);
        set[v] = entry;
    }
}

thread_local! {
    static DIRECT_TEX_META_L1: std::cell::RefCell<DirectTexMetaL1> =
        std::cell::RefCell::new(DirectTexMetaL1::new());
}

#[inline]
fn direct_tex_meta_lookup(words: [u32; 3], gens: u64) -> Option<DirectTexMetaEntry> {
    DIRECT_TEX_META_L1.with(|cell| cell.borrow().lookup(words, gens))
}

#[inline]
fn direct_tex_meta_insert(
    words: [u32; 3],
    gens: u64,
    kept_raw: usize,
    resource: usize,
    title_written: bool,
    first_mip: u32,
) {
    DIRECT_TEX_META_L1.with(|cell| {
        cell.borrow_mut().insert(DirectTexMetaEntry {
            words,
            gens,
            kept_raw,
            resource,
            first_mip,
            title_written,
        });
    });
}

/// Lock-free per-recording 256-slot cache of read-only Buffer SRV ranges
/// `(shadow_ptr, address, len, refresh_epoch)` already registered in
/// `HostList::deferred.refreshed`, with O(1) generational `clear()`.
pub(super) struct BufRefreshCache {
    slots: Vec<(usize, u64, u64, u64, u32)>,
    clear_gen: u32,
}

impl Default for BufRefreshCache {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            clear_gen: 1,
        }
    }
}

impl BufRefreshCache {
    const LEN: usize = 256;

    #[inline]
    fn idx(shadow_ptr: usize, address: u64, len: u64) -> usize {
        let h = (shadow_ptr as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ address.rotate_left(13)
            ^ len.rotate_left(29);
        ((h ^ (h >> 16)) as usize) & (Self::LEN - 1)
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        self.clear_gen = self.clear_gen.wrapping_add(1);
        if self.clear_gen == 0 {
            self.clear_gen = 1;
            for slot in &mut self.slots {
                slot.4 = 0;
            }
        }
    }

    /// Returns `true` if `(shadow_ptr, address, len)` was already refreshed at
    /// `refresh_epoch`; otherwise records it and returns `false`.
    #[inline]
    pub(super) fn hit_or_insert(
        &mut self,
        shadow_ptr: usize,
        address: u64,
        len: u64,
        refresh_epoch: u64,
    ) -> bool {
        if self.slots.is_empty() {
            self.slots.resize(Self::LEN, (0, 0, 0, 0, 0));
        }
        let cg = self.clear_gen;
        let slot = &mut self.slots[Self::idx(shadow_ptr, address, len)];
        if slot.4 == cg
            && slot.0 == shadow_ptr
            && slot.1 == address
            && slot.2 == len
            && slot.3 == refresh_epoch
        {
            return true;
        }
        *slot = (shadow_ptr, address, len, refresh_epoch, cg);
        false
    }
}

/// Combined invalidation token covering buffer views, fine-grained stale
/// shadow events, texture host views, and released descriptor records.
#[inline]
pub(super) fn view_validity_token() -> u64 {
    let a = crate::shadow::buffer_views_gen();
    let b = crate::shadow::stale_buffer_events();
    let c = crate::resource::host_views_gen();
    let d = crate::descriptor::views_forgot_gen();
    a.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ b.wrapping_mul(0xBF58_476D_1CE4_E5B9).rotate_left(17)
        ^ c.wrapping_mul(0x94D0_49BB_1331_11EB).rotate_left(33)
        ^ d.wrapping_mul(0xD6E8_FEB8_6659_FD93).rotate_left(49)
}

/// Per-`State::tables()` invariant context hoisted out of `table_entry_in_heap`
/// so `plan.direct` (~75k entries/frame) avoids redundant `OnceLock`,
/// `view_validity_token`, `frame::current()`, and `list.epoch()`/`refresh_epoch()`
/// loads per entry.
pub(super) struct DirectBatchCtx {
    pub(super) raw_cbv: bool,
    pub(super) virtual_cbv: bool,
    pub(super) virtual_buf_srv: bool,
    pub(super) dedup_enabled: bool,
    pub(super) gens: u64,
    pub(super) frame: u64,
    pub(super) tex_srv_epoch: u64,
    pub(super) refresh_epoch: u64,
    pub(super) xray: bool,
    pub(super) xray_ns: [u64; 8],
    pub(super) xray_cnt: [u64; 8],
    pub(super) xray_why: [u64; 4],
}

impl DirectBatchCtx {
    #[inline]
    pub(super) fn new(
        list: &HostList,
        raw_cbv: bool,
        virtual_cbv: bool,
        virtual_buf_srv: bool,
        xray: bool,
    ) -> Self {
        static DIRECT_DEDUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let dedup_enabled = *DIRECT_DEDUP.get_or_init(|| {
            std::env::var_os("VICTORY_DIRECT_EPOCH_DEDUP").is_none_or(|v| v != "0")
        });
        Self {
            raw_cbv,
            virtual_cbv,
            virtual_buf_srv,
            dedup_enabled,
            gens: if dedup_enabled { view_validity_token() } else { 0 },
            frame: crate::frame::current(),
            tex_srv_epoch: list.tex_srv_epoch(),
            refresh_epoch: list.refresh_epoch(),
            xray,
            xray_ns: [0; 8],
            xray_cnt: [0; 8],
            xray_why: [0; 4],
        }
    }

    #[inline]
    pub(super) fn record_xray(&mut self, bucket: usize, t0: Option<std::time::Instant>) {
        if let Some(t0) = t0 {
            self.xray_ns[bucket] += t0.elapsed().as_nanos() as u64;
            self.xray_cnt[bucket] += 1;
        }
    }
}

struct FreshTable {
    first: u32,
    /// Validity token at creation time: if any buffer/texture/view invalidation
    /// occurs, the entry is discarded so dynamic descriptors and readiness
    /// metadata are rebuilt consistently.
    gens: u64,
    /// The list's epoch ([`HostList::epoch`]) at which all its entries that
    /// these readers (a stage's list of what it reads, whether it stores, the
    /// tested depth target) read were brought up to date, and whether that read the
    /// tested depth target.
    epoch: u64,
    /// `list.refresh_epoch()` when `ready` was recorded: read-only buffer/CBV
    /// tables (`readonly_buf_only`) remain valid across `list.epoch()` bumps
    /// until `refresh_epoch` advances.
    refresh_epoch: u64,
    /// `true` when this table holds no texture views and no UAVs.
    readonly_buf_only: bool,
    ready: Vec<((usize, usize, bool, usize), bool)>,
    /// Pre-resolved `(view_kind, ReadableInfo)` per slot `0..n` captured when
    /// this table was built (or lazily on first `fresh_hit`), avoiding
    /// `descriptor::view(handle)` and global `VIEWS`/`SHADOWS`/`RESOURCES`
    /// locks on repeat draws after `list.epoch()` bumps.
    slots: Vec<Option<(Option<ResourceType>, crate::descriptor::host::ReadableInfo)>>,
}

/// Whether a table a list reads again, with nothing changed in the list
/// since, is left as it is (`VICTORY_READY_ONCE=0`: every entry is gone
/// through again at every draw).
fn ready_once() -> bool {
    crate::toggled!("VICTORY_READY_ONCE")
}

/// A hash of records' words: 64 bits, two multiplications a record. (The
/// standard library's took 3 % of the recording threads' time.)
#[derive(Default)]
struct RecordHash(u64);

impl RecordHash {
    fn add(&mut self, [a, b, c]: [u32; 3]) {
        let fold = |x: u64, y: u64| {
            let p = u128::from(x) * u128::from(y);
            p as u64 ^ (p >> 64) as u64
        };
        let words = u64::from(a) << 32 | u64::from(b);
        let first = fold(self.0 ^ words ^ 0x2d35_8dcc_aa6c_78a5, 0x8bb8_4b93_962e_acc9 ^ u64::from(c));
        self.0 = fold(first ^ 0x4b33_a62e_d433_d4a3, 0x4d5a_2da5_1de1_aa47 ^ self.0.rotate_left(23)) ^ first;
    }
}

/// Fast lock-free wrapper around [`readable_fast`] that skips `list.deferred`
/// Mutex locking for read-only Buffer SRVs already refreshed at `refresh_epoch`.
#[inline]
fn readable_fast_cached(
    list: &HostList,
    kind: ResourceType,
    info: &crate::descriptor::host::ReadableInfo,
    buf_cache: &mut BufRefreshCache,
    refresh_epoch: u64,
) {
    if (kind == ResourceType::Srv || kind == ResourceType::Cbv)
        && let crate::descriptor::host::ReadableInfo::Buffer { shadow, address, len } = info
    {
        if buf_cache.hit_or_insert(
            std::sync::Arc::as_ptr(shadow) as usize,
            *address,
            *len,
            refresh_epoch,
        ) {
            return;
        }
        shadow.refresh(list, *address, *len);
        return;
    }
    readable_fast(list, kind, info);
}

fn readable_fast(list: &HostList, kind: ResourceType, info: &crate::descriptor::host::ReadableInfo) {
    use crate::descriptor::host::ReadableInfo;
    const UNORDERED_ACCESS: u32 = 0x8;
    match (info, kind) {
        (ReadableInfo::Buffer { shadow, address, len }, kind) => {
            shadow.refresh(list, *address, *len);
            if kind == ResourceType::Uav {
                if STORES.get() || !write_skip() {
                    #[cfg(feature = "diagnostics")]
                    crate::host::wide_write(*address, *len, 0);
                    shadow.gpu_writes(list, *address, *len);
                } else {
                    #[cfg(feature = "diagnostics")]
                    {
                        crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                        crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, *len);
                    }
                }
            }
        }
        (
            ReadableInfo::TextureSrv {
                resource,
                title_written,
                first_mip,
            },
            ResourceType::Srv,
        ) => {
            let aliased = crate::resource::alias_of(*resource as This)
                .is_some_and(|source| crate::texture::alias(list, *resource as This, source.get()));
            if !aliased && *title_written {
                crate::texture::upload_from(list, *resource as This, *first_mip);
            }
            list.twin_use(*resource as This, false, false);
            let (tested, _) = TESTED_DEPTH.get();
            let state = if tested != 0 && tested == *resource {
                TESTED_DEPTH.set((tested, true));
                DEPTH_READ | SHADER_RESOURCE
            } else {
                SHADER_RESOURCE
            };
            crate::list::ensure_state(list, *resource as This, state);
        }
        (ReadableInfo::TextureUav { resource }, ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            list.texture_written(*resource as This);
            if !list.twin_use(*resource as This, true, true) {
                crate::list::ensure_state(list, *resource as This, UNORDERED_ACCESS);
            }
        }
        _ => {}
    }
}

fn readable(list: &HostList, kind: ResourceType, view: &View) {
    const UNORDERED_ACCESS: u32 = 0x8;
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    if let Some((shadow, address, len)) = crate::descriptor::host::buffer_copy(view) {
        shadow.refresh(list, address, len);
        if kind == ResourceType::Uav {
            // A shader that cannot store to buffers leaves the range as
            // the title has it: nothing to find afterwards.
            if STORES.get() || !write_skip() {
                #[cfg(feature = "diagnostics")]
                crate::host::wide_write(address, len, 0);
                shadow.gpu_writes(list, address, len);
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
                }
            }
        }
    }
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: that texture's texels, copied on
            // the host (title memory does not have them).
            let aliased = crate::resource::alias_of(*resource as This)
                .is_some_and(|source| crate::texture::alias(list, *resource as This, source.get()));
            if !aliased
                && let Some(t) = crate::resource::host_copy(*resource as This)
                && t.flags() & 0x7 == 0
            {
                // (A texture the title writes: no target, depth or unordered
                // access, `crate::texture::title_written`.)
                // Of a texture the title placed, the levels the view shows.
                let first = match (&placed, view) {
                    (Some(_), View::Shader(_, Some(desc))) => crate::resource::first_mip(desc),
                    _ => 0,
                };
                crate::texture::upload_from(list, *resource as This, first);
            }
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(*resource as This, false, false);
            // The depth target the draw only tests is read in both ways at
            // once: both read states, which its preparation asks for too.
            let (tested, _) = TESTED_DEPTH.get();
            let state = if tested != 0 && tested == *resource {
                TESTED_DEPTH.set((tested, true));
                DEPTH_READ | SHADER_RESOURCE
            } else {
                SHADER_RESOURCE
            };
            crate::list::ensure_state(list, *resource as This, state);
            #[cfg(feature = "diagnostics")]
            if tracing::enabled!(tracing::Level::DEBUG)
                && let Some(t) = crate::resource::host_resource(*resource as This)
            {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                if d.Flags.0 & 7 == 0 {
                    tracing::debug!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            // Some compute-written textures are also read by the title CPU.
            list.texture_written(*resource as This);
            // Unordered access to a depth texture is its colour twin's.
            if !list.twin_use(*resource as This, true, true) {
                crate::list::ensure_state(list, *resource as This, UNORDERED_ACCESS);
            }
        }
        _ => {}
    }
}

/// The pixel shaders whose draws get their slots listed
/// ([`State::slots_text`]): `VICTORY_LIST_SLOTS`, hash prefixes separated
/// by commas. None by default.
#[cfg(feature = "diagnostics")]
fn list_slots() -> &'static [String] {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("VICTORY_LIST_SLOTS")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect()
    })
}

/// A fingerprint of the 4 KiB of title memory at `at` (FNV-1a, 64 bits; of
/// 4 KiB of zeros it is always the same value, which `slots.py` knows), or
/// "unreadable".
#[cfg(feature = "diagnostics")]
fn print_4k(at: u64) -> String {
    let mut bytes = [0u8; 4096];
    if at == 0 || !crate::host::read_into(at as *const u8, &mut bytes) {
        return "unreadable".into();
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for b in bytes {
        hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// The `bytes` of title memory at `at`: how many are mapped, and the
/// fingerprints of the first and the last 4 KiB (a texture's smallest
/// levels lie first, its largest last).
#[cfg(feature = "diagnostics")]
fn memory_state(at: u64, bytes: u64) -> String {
    let mapped = crate::texture::mapped_bytes(at as *const u8, bytes as usize);
    let last = at + bytes.saturating_sub(4096);
    format!("memory={at:#x} mapped={mapped}/{bytes} first4k={} last4k={}", print_4k(at), print_4k(last))
}

/// Title texture `this` for the frame listing: its size, whether it has a
/// host copy (not made here), its staging buffer's state, whether the host
/// copied into it, and its memory ([`memory_state`]).
#[cfg(feature = "diagnostics")]
fn texture_state(this: This) -> String {
    let Some((at, desc)) = crate::resource::texture_memory(this) else {
        return "not a texture".into();
    };
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
    let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
    let staged = match crate::texture::staged_state(this) {
        Some((uploaded, dirty)) => format!("staged=yes uploaded={uploaded} dirty={dirty}"),
        None => "staged=no".into(),
    };
    format!(
        "{}x{} f{} levels={} host_copy={} {staged} host_written={} title_fills={} {}",
        u64::from(words[4]) | u64::from(words[5]) << 32,
        words[6],
        words[8],
        words[7] >> 16,
        crate::resource::host_made(this).is_some(),
        crate::texture::host_wrote(this as usize),
        crate::resource::title_fills(this),
        memory_state(at as u64, bytes)
    )
}

/// A view of the title's heap for the frame listing: a texture with its
/// state ([`texture_state`]; a placed one that has no resource yet with
/// its memory alone), anything else in a few words.
#[cfg(feature = "diagnostics")]
fn view_state(view: Option<&View>) -> String {
    match view {
        None => "no view".into(),
        Some(View::Placed(false, r, d)) if r[0] != 1 => {
            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
            let state = match crate::resource::texture_at_made(address, r) {
                Some(this) => texture_state(this),
                None => format!(
                    "{}x{} f{} levels={} resource=none {}",
                    u64::from(r[4]) | u64::from(r[5]) << 32,
                    r[6],
                    r[8],
                    r[7] >> 16,
                    memory_state(address, crate::resource::placed_bytes(r).unwrap_or(0))
                ),
            };
            // (Last, so that readers of the older lines still find
            // theirs: the level the view starts at, and how many it shows.)
            format!("placed texture view_format={} {state} view_levels={}+{}", d[0], d[4], d[5] as i32)
        }
        Some(View::Shader(r, d)) if crate::resource::texture_memory(*r as This).is_some() => {
            format!(
                "texture object {r:#x} view_format={} {} view_levels={}",
                d.as_ref().map_or(0, |d| d[0]),
                texture_state(*r as This),
                d.as_ref().map_or("all".to_owned(), |d| format!("{}+{}", d[4], d[5] as i32))
            )
        }
        Some(v) => format!("{v:?}").chars().take(80).collect(),
    }
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => format!(
                "uav resource {r:#x} buffer {:?}",
                crate::descriptor::host::buffer_range(v)
            ),
        },
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::texture::committed(*address as *const u8, 16) =>
        {
            // SAFETY: 16 committed bytes of title memory.
            let v = unsafe { (*address as *const [f32; 4]).read_unaligned() };
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// Fixed-function state, straight onto the host list.
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetScissorRects(rects) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || format!("STENCIL REF {reference:#x}"));
    // SAFETY: an open list.
    unsafe { list.list.OMSetStencilRef(reference) };
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if crate::host::host().is_some_and(|h| h.depth_bounds())
        && let Ok(l1) = list.list.cast::<ID3D12GraphicsCommandList1>()
    {
        // SAFETY: an open list on a device that supports depth bounds.
        unsafe { l1.OMSetDepthBounds(min, max) };
    }
}



#[cfg(test)]
mod record_hash_tests {
    use super::{Few, RecordHash};

    #[test]
    fn a_few_things_are_kept_in_order_however_many() {
        for n in 0..10u32 {
            let mut few: Few<u32, 4> = Few::default();
            (0..n).for_each(|i| few.push(n - i));
            assert_eq!(few.to_vec(), (0..n).map(|i| n - i).collect::<Vec<_>>());
            few.sort_unstable();
            assert_eq!(few.to_vec(), (1..=n).collect::<Vec<_>>());
        }
    }

    #[test]
    fn records_that_differ_hash_apart() {
        let of = |records: &[[u32; 3]]| {
            let mut h = RecordHash::default();
            records.iter().for_each(|r| h.add(*r));
            h.0
        };
        let mut seen = std::collections::HashSet::new();
        // One record, one word or two of it different; runs of zeros; order.
        for a in 0..64u32 {
            for b in 0..64u32 {
                for c in [0, 1, 0x8000_0000, u32::MAX] {
                    assert!(seen.insert(of(&[[a, b, c]])));
                    assert!(seen.insert(of(&[[1, 2, 3], [a, b, c]])));
                    assert!(seen.insert(of(&[[a, b, c], [1, 2, 3], [0, 0, 0]])));
                }
            }
        }
        assert!(seen.insert(of(&[])));
        // (One record of zeros is among the above.)
        let zeros: Vec<u64> = (2..100).map(|n| of(&vec![[0; 3]; n])).collect();
        assert!(zeros.iter().all(|h| seen.insert(*h)));
    }

    #[test]
    fn direct_ready_cache_two_way_and_o1_clear() {
        use super::{DirectReadyCache, QUICK_BOTH, QUICK_D3D, QUICK_VIRTUAL};
        let mut cache = DirectReadyCache::default();
        let h1 = 0x1000_0020u64;
        let set1 = DirectReadyCache::set_idx(h1);
        // Find a distinct handle mapping to the exact same set.
        let h2 = (1..4096u64)
            .map(|i| h1 + i * 32)
            .find(|&h| DirectReadyCache::set_idx(h) == set1)
            .expect("second handle in same set");
        let w1 = [0x5649_4557, 1, 10];
        let w2 = [0x5649_4557, 2, 20];
        cache.insert(h1, w1, 5, 99, 0, false, true, QUICK_D3D);
        cache.insert(h2, w2, 7, 99, 123, true, false, QUICK_D3D);
        // Both survive in the 4-way set without evicting each other.
        assert_eq!(cache.hit(h1, w1, 999, 5, 99, 0, true, false), Some(false));
        assert_eq!(cache.hit(h2, w2, 7, 999, 99, 123, true, false), Some(true));
        // Wrong words, epoch, gens, tested_depth, or quick flag miss.
        assert_eq!(cache.hit(h1, w2, 999, 5, 99, 0, true, false), None);
        assert_eq!(cache.hit(h1, w1, 999, 6, 99, 0, true, false), None);
        assert_eq!(cache.hit(h1, w1, 999, 5, 99, 0, false, true), None);
        assert_eq!(cache.hit(h2, w2, 8, 999, 99, 123, true, false), None);
        assert_eq!(cache.hit(h2, w2, 7, 999, 99, 456, true, false), None);
        // O(1) generational clear invalidates all entries immediately.
        cache.clear();
        assert_eq!(cache.hit(h1, w1, 999, 5, 99, 0, true, false), None);
        assert_eq!(cache.hit(h2, w2, 7, 999, 99, 123, true, false), None);
        // Re-inserting as virtual entry requires `v_quick_hit` (not `d3d_quick_hit`).
        cache.insert(h1, w1, 5, 99, 0, false, true, QUICK_VIRTUAL);
        assert_eq!(cache.hit(h1, w1, 999, 5, 99, 0, true, false), None);
        assert_eq!(cache.hit(h1, w1, 999, 5, 99, 0, false, true), Some(false));
        // TypedAlso (`QUICK_BOTH`) requires BOTH `d3d_quick_hit` and `v_quick_hit`.
        cache.insert(h1, w1, 5, 99, 0, false, true, QUICK_BOTH);
        assert_eq!(cache.hit(h1, w1, 999, 5, 99, 0, true, false), None);
        assert_eq!(cache.hit(h1, w1, 999, 5, 99, 0, false, true), None);
        assert_eq!(cache.hit(h1, w1, 999, 5, 99, 0, true, true), Some(false));
    }

    #[test]
    fn buf_refresh_cache_o1_clear() {
        use super::BufRefreshCache;
        let mut cache = BufRefreshCache::default();
        assert!(!cache.hit_or_insert(0x1000, 0x2000, 256, 3));
        assert!(cache.hit_or_insert(0x1000, 0x2000, 256, 3));
        assert!(!cache.hit_or_insert(0x1000, 0x2000, 256, 4));
        assert!(cache.hit_or_insert(0x1000, 0x2000, 256, 4));
        cache.clear();
        assert!(!cache.hit_or_insert(0x1000, 0x2000, 256, 4));
        assert!(cache.hit_or_insert(0x1000, 0x2000, 256, 4));
    }

    #[test]
    fn root_bind_cache_dedup_and_clear() {
        use super::{CachedRoot, RootBindCache};
        let mut cache = RootBindCache::default();
        // Scalar params dedup identical binds and miss on change.
        assert!(!cache.check_scalar(1, CachedRoot::Srv(0x1111)));
        assert!(cache.check_scalar(1, CachedRoot::Srv(0x1111)));
        assert!(!cache.check_scalar(1, CachedRoot::Srv(0x2222)));
        assert!(cache.check_scalar(1, CachedRoot::Srv(0x2222)));
        assert!(!cache.check_scalar(1, CachedRoot::Cbv(0x2222)));
        assert!(!cache.check_scalar(2, CachedRoot::Table(0x3333)));
        assert!(cache.check_scalar(2, CachedRoot::Table(0x3333)));
        // 32-bit root constants dedup equal slices and update on diff.
        assert!(!cache.check_constants(0, &[1, 2, 3, 4]));
        assert!(cache.check_constants(0, &[1, 2, 3, 4]));
        assert!(!cache.check_constants(0, &[1, 2, 9, 4]));
        assert!(cache.check_constants(0, &[1, 2, 9, 4]));
        assert!(!cache.check_constants(0, &[1, 2, 9]));
        assert!(cache.check_constants(0, &[1, 2, 9]));
        // >4 distinct constant params gracefully fall back to always-issue.
        for p in 3..8u32 {
            assert!(!cache.check_constants(p, &[p, p + 1]));
        }
        assert!(!cache.check_constants(7, &[7, 8]));
        // Clear invalidates everything.
        cache.clear();
        assert!(!cache.check_scalar(1, CachedRoot::Cbv(0x2222)));
        assert!(!cache.check_constants(0, &[1, 2, 9]));
    }
}
