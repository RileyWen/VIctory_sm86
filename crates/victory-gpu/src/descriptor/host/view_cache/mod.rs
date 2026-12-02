use super::*;
use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::atomic::{AtomicU64, Ordering};

mod l1;
mod pool;

#[cfg(test)]
pub(super) use l1::{ThreadListed, ThreadViewL1};
pub(super) use l1::{THREAD_LISTED, THREAD_VIEW_L1, bump_l1_epoch, list_views_l1};
#[cfg(test)]
pub(super) use pool::SharedPartition;
pub(crate) use pool::ReadableInfo;
pub(super) use pool::{Chunk, SharedHeap, SharedViewPool};

/// Whether shaders on this host read raw-buffer twins in a second heap half.
/// When `false` (NVIDIA `PORTABLE_VIEWS` path, `raw_views() == 0`), skipping
/// raw-twin descriptor creation eliminates ~19,000 dead D3D12 driver calls per
/// frame and lets `SharedHeap` pack entries at stride 1 (2x shard capacity).
#[inline]
pub(super) fn raw_twins_enabled() -> bool {
    victory_shader::emit::raw_views() != 0
}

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
    /// Its descriptor's slot in [`ListViews`]; its raw twin's is the next (when twinned).
    pub(super) at: u32,
    pub(super) twin: bool,
    pub(super) stride_word: u32,
    pub(super) tag_info: [u32; 2],
    pub(super) kept: Kept,
    pub(super) listed: Listed,
}

/// Key identifying a title descriptor record (`[word0, word1, word2]`).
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

/// `[hits, misses, buf_gen_flushes, tex_gen_flushes, buf_cap_rotates, tex_cap_rotates, l1_hits,
///   miss_buf_placed, miss_buf_obj, miss_tex_placed, miss_tex_obj]`
/// since the last stats line.
pub(super) static LIST_VIEW_STATS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];

/// Whether expanded `SharedViewPool` shard capacities and `ThreadViewL1`
/// set count are enabled (`VICTORY_VIEW_CACHE_LARGE=1` opt-in; default `0`
/// keeps L1 + shard HashMaps compact for 12 MiB L3 CPUs such as i7-8700).
#[inline]
pub(super) fn view_cache_large() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_CACHE_LARGE").is_some_and(|v| v == "1"))
}

/// Invalidates only cached buffer views overlapping `[start, end)` in
/// [`SharedViewPool`] (and any thread-local L1 caches via per-entry
/// `entry_stale`), avoiding global `BUFFER_VIEWS_GEN` / `L1_EPOCH` wipes
/// when a newly registered buffer overlaps an enclosing buffer or loose window.
/// Returns `true` if handled in place, or `false` if legacy per-thread caches
/// are active and the caller should fall back to `bump_buffer_views_gen()`.
pub(crate) fn invalidate_buffer_range(start: u64, end: u64) -> bool {
    if !list_views() {
        return true;
    }
    if !(list_views_persist() && shared_list_views()) {
        return false;
    }
    if let Some(pool) = SharedViewPool::try_global() {
        pool.invalidate_buffer_range(start, end);
    }
    true
}

/// Logs and resets `ListViews` / `SharedViewPool` cache hit/miss/flush stats per frame.
pub(crate) fn list_views_stats_line(frames: f64) {
    if !list_views() {
        return;
    }
    let [
        hits,
        misses,
        bgen,
        tgen,
        bcap,
        tcap,
        l1_hits,
        m_bp,
        m_bo,
        m_tp,
        m_to,
    ] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map(|i| LIST_VIEW_STATS[i].swap(0, Ordering::Relaxed));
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
    let l1_pct = if total > 0 {
        100.0 * l1_hits as f64 / total as f64
    } else {
        0.0
    };
    tracing::info!(
        "ListViews cache per frame (persist={}, shared={}): {:.0} hits ({:.0} L1, {l1_pct:.1}%), {:.0} misses ({pct:.1}% hit rate; placed_buf={:.0}, obj_buf={:.0}, placed_tex={:.0}, obj_tex={:.0}), {:.1} buffer flushes ({:.1} gen, {:.1} cap), {:.1} texture flushes ({:.1} gen, {:.1} cap), {:.0} raw twins copied",
        u8::from(list_views_persist()),
        u8::from(shared_list_views()),
        hits as f64 / frames,
        l1_hits as f64 / frames,
        misses as f64 / frames,
        m_bp as f64 / frames,
        m_bo as f64 / frames,
        m_tp as f64 / frames,
        m_to as f64 / frames,
        (bgen + bcap) as f64 / frames,
        bgen as f64 / frames,
        bcap as f64 / frames,
        (tgen + tcap) as f64 / frames,
        tgen as f64 / frames,
        tcap as f64 / frames,
        twins_copied as f64 / frames,
    );
}

/// Releases stale texture/buffer COM references held by idle shards of
/// [`SharedViewPool`] once per frame when view generations advance.
pub(crate) fn sweep_shared_views() {
    if list_views() && list_views_persist() && shared_list_views() {
        SharedViewPool::global().sweep_if_stale();
    }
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
    /// 16,384 slots per partition (8,192 `(main, twin)` pairs or 16,384 single views).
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
        return SharedViewPool::global().get_view(key);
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
        let key = ListViewKey(words);
        if list_views_l1() {
            let hit = THREAD_VIEW_L1.with(|l1| {
                l1.borrow_mut().note_listed(recording, key, listed)
            });
            if hit {
                return;
            }
        }
        THREAD_LISTED.with(|tl| {
            tl.borrow_mut().note(recording, key, listed);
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

/// Resolved descriptor-cache mode cached once to avoid 4 separate `OnceLock`
/// lookups per descriptor inside the `draw/tables.rs` hot loop.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ListViewMode {
    Off,
    PerList,
    PerThreadPersist,
    SharedNoL1,
    SharedWithL1,
}

#[inline]
pub(crate) fn list_view_mode() -> ListViewMode {
    static MODE: std::sync::OnceLock<ListViewMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        if !list_views() {
            ListViewMode::Off
        } else if !list_views_persist() {
            ListViewMode::PerList
        } else if !shared_list_views() {
            ListViewMode::PerThreadPersist
        } else if !list_views_l1() {
            ListViewMode::SharedNoL1
        } else {
            ListViewMode::SharedWithL1
        }
    })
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
