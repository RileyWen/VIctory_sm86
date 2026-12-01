use super::*;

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
#[derive(Clone, Copy, PartialEq, Eq)]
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
pub(super) static LIST_VIEW_STATS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Logs and resets `ListViews` cache hit/miss/flush stats per frame.
pub(crate) fn list_views_stats_line(frames: f64) {
    if !list_views() {
        return;
    }
    let [hits, misses, bgen, tgen, bcap, tcap] =
        [0, 1, 2, 3, 4, 5].map(|i| LIST_VIEW_STATS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    let total = hits + misses;
    if total == 0 {
        return;
    }
    let pct = 100.0 * hits as f64 / total as f64;
    tracing::info!(
        "ListViews cache per frame (VICTORY_LIST_VIEWS_PERSIST={}): {:.0} hits, {:.0} misses ({pct:.1}% hit rate), {:.1} buffer flushes ({:.1} gen, {:.1} cap), {:.1} texture flushes ({:.1} gen, {:.1} cap)",
        u8::from(list_views_persist()),
        hits as f64 / frames,
        misses as f64 / frames,
        (bgen + bcap) as f64 / frames,
        bgen as f64 / frames,
        bcap as f64 / frames,
        (tgen + tcap) as f64 / frames,
        tgen as f64 / frames,
        tcap as f64 / frames,
    );
}

pub(super) struct ListViews {
    pub(super) recording: u64,
    pub(super) buffer_gen: u64,
    pub(super) texture_gen: u64,
    pub(super) _heap: ID3D12DescriptorHeap,
    pub(super) step: usize,
    pub(super) start: usize,
    pub(super) buffers: std::collections::HashMap<ListViewKey, ListView, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    pub(super) textures: std::collections::HashMap<ListViewKey, ListView, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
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
            let step = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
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

