use super::*;

/// FirstElement is a 64-bit dword index. Only NumElements can be shortened.
#[derive(Clone, Copy)]
pub(super) struct RawRange {
    pub(super) first: u64,
    pub(super) elements: u32,
}

/// Why a request lost part of its range, for the counters below.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Cut {
    /// The start is at a position with no complete dword left.
    Past,
    /// The buffer width or the 32-bit element count shortened the view.
    Length,
    /// The title named less than a dword: one element, as before this guard.
    Short,
    /// The start is not on the 16 bytes a raw view needs.
    Unaligned,
}

pub(super) fn raw_range(size: u64, offset: u64, len: u64) -> (Option<RawRange>, Option<Cut>) {
    let words = size / 4;
    if !offset.is_multiple_of(16) {
        return (None, Some(Cut::Unaligned));
    }
    let asked = offset / 4;
    if asked >= words {
        return (None, Some(Cut::Past));
    }
    let avail = words - asked;
    // A length under a dword made one element before this guard. The floor is
    // kept because nothing was gathered about why the title would ask for less
    // than a dword; the buffer's end still caps it.
    let want = (len / 4).max(1);
    let elements = want.min(avail).min(u64::from(u32::MAX));
    let cut = if elements < want {
        Some(Cut::Length)
    } else if len < 4 {
        Some(Cut::Short)
    } else {
        None
    };
    (
        Some(RawRange {
            first: asked,
            elements: elements as u32,
        }),
        cut,
    )
}

// Since launch, in Cut order: past the end, shortened, sub-dword, unaligned.
pub(super) static RAW_SRV_CUTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub(super) static RAW_UAV_CUTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(crate) fn raw_view_counts() -> [[u64; 4]; 2] {
    [&RAW_SRV_CUTS, &RAW_UAV_CUTS].map(|cuts| cuts.each_ref().map(|n| n.load(Ordering::Relaxed)))
}

pub(super) fn raw_view_range(
    buffer: &ID3D12Resource,
    offset: u64,
    len: u64,
    counts: &[AtomicU64; 4],
) -> Option<RawRange> {
    if !raw_view_clamp() {
        return Some(RawRange {
            first: offset / 4,
            elements: (len / 4).clamp(1, u64::from(u32::MAX)) as u32,
        });
    }
    // SAFETY: buffer is a live resource.
    let size = unsafe { buffer.GetDesc() }.Width;
    raw_view_range_width(size, offset, len, counts)
}

#[inline]
pub(super) fn raw_view_range_width(
    size: u64,
    offset: u64,
    len: u64,
    counts: &[AtomicU64; 4],
) -> Option<RawRange> {
    if !raw_view_clamp() {
        return Some(RawRange {
            first: offset / 4,
            elements: (len / 4).clamp(1, u64::from(u32::MAX)) as u32,
        });
    }
    let (range, cut) = raw_range(size, offset, len);
    if let Some(cut) = cut {
        counts[cut as usize].fetch_add(1, Ordering::Relaxed);
    }
    range
}

/// Result of resolving a descriptor record `words` as a read-only Buffer SRV
/// for `VICTORY_VIRTUAL_BUF_SRV=1`.
pub(crate) enum VirtualBufSrv {
    /// Not a read-only buffer SRV (texture, UAV, CBV, sampler, or non-view record).
    NotBuffer,
    /// Raw or Structured read-only Buffer SRV backed by `shadow` at `offset`
    /// bytes (4-byte aligned): shader reads purely via `SLOT_V_HEAP` + `VBufPool`
    /// with zero D3D12 `CreateShaderResourceView` and zero `CopyDescriptors`.
    VirtualOnly {
        shadow: std::sync::Arc<crate::shadow::Shadow>,
        address: u64,
        offset: u64,
        bytes: u64,
    },
    /// Raw or Structured read-only Buffer SRV that is empty, out-of-bounds, or
    /// unbacked: clears `SLOT_V_HEAP[slot]` to null (reads zeros).
    VirtualNull,
    /// Typed Buffer SRV (`stride == 0 && !raw`) backed by `shadow` at `offset`:
    /// populates `SLOT_V_HEAP[slot]` (for untyped `s_buffer_load`/`buffer_load_dword`
    /// reads) AND falls through to standard D3D12 Typed SRV mirroring.
    TypedAlso {
        shadow: std::sync::Arc<crate::shadow::Shadow>,
        offset: u64,
        bytes: u64,
    },
}

/// Zero-atomic-refcount lookup result for `VIRTUAL_BUF_L1` when the caller
/// pins active `Arc<Shadow>`s per command-list recording (`State::shadow_pin`).
pub(crate) enum VirtualBufSrvLookup {
    NotBuffer,
    VirtualNull,
    VirtualOnlyPinned {
        shadow_ptr: usize,
        address: u64,
        offset: u64,
        bytes: u64,
    },
    VirtualOnly {
        shadow: std::sync::Arc<crate::shadow::Shadow>,
        address: u64,
        offset: u64,
        bytes: u64,
    },
    TypedAlsoPinned {
        shadow_ptr: usize,
        offset: u64,
        bytes: u64,
    },
    TypedAlso {
        shadow: std::sync::Arc<crate::shadow::Shadow>,
        offset: u64,
        bytes: u64,
    },
}

/// Lock-free / zero-clone resolution of a read-only Buffer SRV from descriptor
/// `words` for `VICTORY_VIRTUAL_BUF_SRV=1`, backed by a per-thread 1,024-entry
/// 2-way L1 cache (`VIRTUAL_BUF_L1`). When `has_pinned(shadow_ptr)` returns
/// `true`, skips `Weak::upgrade()` + `Arc::drop()` completely (eliminating
/// cross-core `lock xadd` contention on shared heap `Shadow`s).
#[inline]
pub(crate) fn lookup_virtual_buf_srv_words(
    words: [u32; 3],
    has_pinned: impl FnOnce(usize) -> bool,
) -> VirtualBufSrvLookup {
    if words[0] != VIEW_TAG {
        return VirtualBufSrvLookup::NotBuffer;
    }
    let bgen = crate::shadow::buffer_views_gen();
    let fgen = crate::descriptor::views_forgot_gen();
    if let Some(hit) = virtual_buf_l1_lookup_pinned(words, bgen, fgen, has_pinned) {
        return hit;
    }
    let res = resolve_virtual_buf_srv_uncached(words);
    if !matches!(res, VirtualBufSrv::NotBuffer) {
        virtual_buf_l1_insert(words, bgen, fgen, &res);
    }
    match res {
        VirtualBufSrv::NotBuffer => VirtualBufSrvLookup::NotBuffer,
        VirtualBufSrv::VirtualNull => VirtualBufSrvLookup::VirtualNull,
        VirtualBufSrv::VirtualOnly {
            shadow,
            address,
            offset,
            bytes,
        } => VirtualBufSrvLookup::VirtualOnly {
            shadow,
            address,
            offset,
            bytes,
        },
        VirtualBufSrv::TypedAlso {
            shadow,
            offset,
            bytes,
        } => VirtualBufSrvLookup::TypedAlso {
            shadow,
            offset,
            bytes,
        },
    }
}

/// Lock-free / zero-clone resolution of a read-only Buffer SRV from descriptor
/// `words` for `VICTORY_VIRTUAL_BUF_SRV=1`, backed by a per-thread 1,024-entry
/// 2-way L1 cache (`VIRTUAL_BUF_L1`) so repeat lookups avoid global `BUFFERS` /
/// `LOOSE` RwLock contention.
#[inline]
pub(crate) fn resolve_virtual_buf_srv_words(words: [u32; 3]) -> VirtualBufSrv {
    if words[0] != VIEW_TAG {
        return VirtualBufSrv::NotBuffer;
    }
    let bgen = crate::shadow::buffer_views_gen();
    let fgen = crate::descriptor::views_forgot_gen();
    if let Some(hit) = virtual_buf_l1_lookup(words, bgen, fgen) {
        return hit;
    }
    let res = resolve_virtual_buf_srv_uncached(words);
    if !matches!(res, VirtualBufSrv::NotBuffer) {
        virtual_buf_l1_insert(words, bgen, fgen, &res);
    }
    res
}

#[derive(Clone)]
enum CachedVirtualBuf {
    VirtualOnly {
        shadow_ptr: usize,
        shadow: std::sync::Weak<crate::shadow::Shadow>,
        address: u64,
        offset: u64,
        bytes: u64,
    },
    VirtualNull,
    TypedAlso {
        shadow_ptr: usize,
        shadow: std::sync::Weak<crate::shadow::Shadow>,
        offset: u64,
        bytes: u64,
    },
}

struct VirtualBufL1Slot {
    words: [u32; 3],
    bgen: u64,
    fgen: u64,
    val: Option<CachedVirtualBuf>,
}

impl Default for VirtualBufL1Slot {
    fn default() -> Self {
        Self {
            words: [0; 3],
            bgen: 0,
            fgen: 0,
            val: None,
        }
    }
}

struct VirtualBufL1 {
    sets: Vec<[VirtualBufL1Slot; 2]>,
    victims: Vec<u8>,
}

impl VirtualBufL1 {
    const SETS: usize = 512;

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
    fn lookup_pinned(
        &self,
        words: [u32; 3],
        bgen: u64,
        fgen: u64,
        has_pinned: impl FnOnce(usize) -> bool,
    ) -> Option<VirtualBufSrvLookup> {
        let set = self.sets.get(Self::set_idx(words))?;
        for slot in set {
            if slot.words == words && slot.bgen == bgen && slot.fgen == fgen {
                return match slot.val.as_ref()? {
                    CachedVirtualBuf::VirtualOnly {
                        shadow_ptr,
                        shadow,
                        address,
                        offset,
                        bytes,
                    } => {
                        if has_pinned(*shadow_ptr) {
                            return Some(VirtualBufSrvLookup::VirtualOnlyPinned {
                                shadow_ptr: *shadow_ptr,
                                address: *address,
                                offset: *offset,
                                bytes: *bytes,
                            });
                        }
                        let shadow = shadow.upgrade()?;
                        if shadow.stale.load(Ordering::Relaxed) {
                            return None;
                        }
                        Some(VirtualBufSrvLookup::VirtualOnly {
                            shadow,
                            address: *address,
                            offset: *offset,
                            bytes: *bytes,
                        })
                    }
                    CachedVirtualBuf::VirtualNull => Some(VirtualBufSrvLookup::VirtualNull),
                    CachedVirtualBuf::TypedAlso {
                        shadow_ptr,
                        shadow,
                        offset,
                        bytes,
                    } => {
                        if has_pinned(*shadow_ptr) {
                            return Some(VirtualBufSrvLookup::TypedAlsoPinned {
                                shadow_ptr: *shadow_ptr,
                                offset: *offset,
                                bytes: *bytes,
                            });
                        }
                        let shadow = shadow.upgrade()?;
                        if shadow.stale.load(Ordering::Relaxed) {
                            return None;
                        }
                        Some(VirtualBufSrvLookup::TypedAlso {
                            shadow,
                            offset: *offset,
                            bytes: *bytes,
                        })
                    }
                };
            }
        }
        None
    }

    #[inline]
    fn lookup(&self, words: [u32; 3], bgen: u64, fgen: u64) -> Option<VirtualBufSrv> {
        let set = self.sets.get(Self::set_idx(words))?;
        for slot in set {
            if slot.words == words && slot.bgen == bgen && slot.fgen == fgen {
                return match slot.val.as_ref()? {
                    CachedVirtualBuf::VirtualOnly {
                        shadow,
                        address,
                        offset,
                        bytes,
                        ..
                    } => {
                        let shadow = shadow.upgrade()?;
                        if shadow.stale.load(Ordering::Relaxed) {
                            return None;
                        }
                        Some(VirtualBufSrv::VirtualOnly {
                            shadow,
                            address: *address,
                            offset: *offset,
                            bytes: *bytes,
                        })
                    }
                    CachedVirtualBuf::VirtualNull => Some(VirtualBufSrv::VirtualNull),
                    CachedVirtualBuf::TypedAlso {
                        shadow,
                        offset,
                        bytes,
                        ..
                    } => {
                        let shadow = shadow.upgrade()?;
                        if shadow.stale.load(Ordering::Relaxed) {
                            return None;
                        }
                        Some(VirtualBufSrv::TypedAlso {
                            shadow,
                            offset: *offset,
                            bytes: *bytes,
                        })
                    }
                };
            }
        }
        None
    }

    #[inline]
    fn insert(&mut self, words: [u32; 3], bgen: u64, fgen: u64, res: &VirtualBufSrv) {
        let cached = match res {
            VirtualBufSrv::VirtualOnly {
                shadow,
                address,
                offset,
                bytes,
            } => CachedVirtualBuf::VirtualOnly {
                shadow_ptr: std::sync::Arc::as_ptr(shadow) as usize,
                shadow: std::sync::Arc::downgrade(shadow),
                address: *address,
                offset: *offset,
                bytes: *bytes,
            },
            VirtualBufSrv::VirtualNull => CachedVirtualBuf::VirtualNull,
            VirtualBufSrv::TypedAlso {
                shadow,
                offset,
                bytes,
            } => CachedVirtualBuf::TypedAlso {
                shadow_ptr: std::sync::Arc::as_ptr(shadow) as usize,
                shadow: std::sync::Arc::downgrade(shadow),
                offset: *offset,
                bytes: *bytes,
            },
            VirtualBufSrv::NotBuffer => return,
        };
        if self.sets.is_empty() {
            self.sets
                .resize_with(Self::SETS, || [VirtualBufL1Slot::default(), VirtualBufL1Slot::default()]);
            self.victims.resize(Self::SETS, 0);
        }
        let idx = Self::set_idx(words);
        let set = &mut self.sets[idx];
        let entry = VirtualBufL1Slot {
            words,
            bgen,
            fgen,
            val: Some(cached),
        };
        if set[0].val.is_none() || set[0].words == words || set[0].bgen != bgen || set[0].fgen != fgen {
            set[0] = entry;
        } else if set[1].val.is_none() || set[1].words == words || set[1].bgen != bgen || set[1].fgen != fgen {
            set[1] = entry;
        } else {
            let v = (self.victims[idx] & 1) as usize;
            self.victims[idx] = self.victims[idx].wrapping_add(1);
            set[v] = entry;
        }
    }
}

thread_local! {
    static VIRTUAL_BUF_L1: std::cell::RefCell<VirtualBufL1> =
        std::cell::RefCell::new(VirtualBufL1::new());
}

#[inline]
fn virtual_buf_l1_lookup_pinned(
    words: [u32; 3],
    bgen: u64,
    fgen: u64,
    has_pinned: impl FnOnce(usize) -> bool,
) -> Option<VirtualBufSrvLookup> {
    VIRTUAL_BUF_L1.with(|cell| cell.borrow().lookup_pinned(words, bgen, fgen, has_pinned))
}

#[inline]
fn virtual_buf_l1_lookup(words: [u32; 3], bgen: u64, fgen: u64) -> Option<VirtualBufSrv> {
    VIRTUAL_BUF_L1.with(|cell| cell.borrow().lookup(words, bgen, fgen))
}

#[inline]
fn virtual_buf_l1_insert(words: [u32; 3], bgen: u64, fgen: u64, res: &VirtualBufSrv) {
    VIRTUAL_BUF_L1.with(|cell| cell.borrow_mut().insert(words, bgen, fgen, res));
}

fn resolve_virtual_buf_srv_uncached(words: [u32; 3]) -> VirtualBufSrv {
    let Some((base_addr, width, desc_words)) = crate::descriptor::buffer_srv_from_words(words) else {
        return VirtualBufSrv::NotBuffer;
    };
    let desc = srv_desc(&desc_words);
    if desc.ViewDimension != D3D12_SRV_DIMENSION_BUFFER {
        return VirtualBufSrv::NotBuffer;
    }
    // SAFETY: `ViewDimension == D3D12_SRV_DIMENSION_BUFFER` verified above.
    let buf = unsafe { desc.Anonymous.Buffer };
    let raw = buf.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    let stride = buf.StructureByteStride;
    let virtual_only = raw || stride > 0;
    let reject = || {
        if virtual_only {
            VirtualBufSrv::VirtualNull
        } else {
            VirtualBufSrv::NotBuffer
        }
    };
    let element = if raw {
        if desc.Format != DXGI_FORMAT_R32_TYPELESS || stride != 0 {
            return reject();
        }
        4u64
    } else if stride > 0 {
        if desc.Format != DXGI_FORMAT_UNKNOWN || stride > 2048 || !stride.is_multiple_of(4) {
            return reject();
        }
        u64::from(stride)
    } else {
        let f = desc.Format.0 as u32;
        let typeless = crate::resource::family(f) == f && crate::resource::family(f + 1) == f;
        match crate::resource::element(f) {
            Some((bytes, 1)) if f != 0 && !typeless && bytes > 0 => bytes,
            _ => return VirtualBufSrv::NotBuffer,
        }
    };
    if width == 0 || buf.NumElements == 0 || element == 0 {
        return reject();
    }
    let Some(first_bytes) = buf.FirstElement.checked_mul(element) else {
        return reject();
    };
    let Some(byte_len) = u64::from(buf.NumElements).checked_mul(element) else {
        return reject();
    };
    let Some(end_bytes) = first_bytes.checked_add(byte_len) else {
        return reject();
    };
    if end_bytes > width {
        return reject();
    }
    let start_addr = base_addr.wrapping_add(first_bytes);
    let shadow = if view_extent() && first_bytes < width.max(1) {
        crate::shadow::find(base_addr, width)
    } else {
        None
    }
    .or_else(|| crate::shadow::find(start_addr, byte_len));
    let Some(shadow) = shadow else {
        return reject();
    };
    // Match `buffer_srv` / `buffer_uav` / `buffer_copy`: views at unaligned
    // offsets share `shadow::exact` with GPU UAV writers (e.g., face network).
    let shadow = view_home(shadow, start_addr, byte_len, (stride, raw, desc.Format.0 as u32));
    let Some(offset) = shadow.offset_in(start_addr).map(|_| shadow.offset(start_addr)) else {
        return reject();
    };
    if !offset.is_multiple_of(4) {
        if virtual_only
            && let Some(exact) = crate::shadow::exact(start_addr, byte_len)
        {
            return VirtualBufSrv::VirtualOnly {
                shadow: exact,
                address: start_addr,
                offset: 0,
                bytes: byte_len,
            };
        }
        return reject();
    }
    if virtual_only {
        VirtualBufSrv::VirtualOnly {
            shadow,
            address: start_addr,
            offset,
            bytes: byte_len,
        }
    } else {
        VirtualBufSrv::TypedAlso {
            shadow,
            offset,
            bytes: byte_len,
        }
    }
}

/// Resolves the `Shadow`, byte offset, and clamped byte length for a virtual
/// table CBV (`VICTORY_VIRTUAL_CBV=1`). Unlike [`resolve_raw_cbv`], whole-buffer
/// Raw SRVs only require 4-byte alignment (no 16-byte `FirstElement` alignment
/// restriction), eliminating almost all scratch fallbacks.
#[inline]
pub(crate) fn resolve_virtual_cbv(
    address: u64,
    size: u32,
) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
    if size == 0 {
        return None;
    }
    let bytes = u64::from(size.min(64 << 10)).next_multiple_of(4);
    let shadow = crate::shadow::find(address, bytes)?;
    let shadow = view_home(shadow, address, bytes, (0, true, 0));
    let offset = shadow.offset_in(address).map(|_| shadow.offset(address))?;
    if !offset.is_multiple_of(4) {
        return None;
    }
    Some((shadow, offset, bytes))
}

/// Resolves the `Shadow`, byte offset, and clamped byte length for a raw-CBV
/// (`View::Constant(address, size)`). Returns `None` if `size == 0`, no shadow
/// backs the range, or the resolved offset is not 16-byte aligned for a D3D12
/// `D3D12_BUFFER_SRV_FLAG_RAW` view (caller should fall back to 256B-aligned
/// scratch).
#[inline]
pub(crate) fn resolve_raw_cbv(
    address: u64,
    size: u32,
) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64, u64)> {
    if size == 0 {
        return None;
    }
    let bytes = u64::from(size.min(64 << 10)).next_multiple_of(4);
    let shadow = crate::shadow::find(address, bytes)?;
    let shadow = view_home(shadow, address, bytes, (0, true, 0));
    let offset = shadow.offset_in(address).map(|_| shadow.offset(address))?;
    if !offset.is_multiple_of(16) {
        return None;
    }
    Some((shadow, offset, bytes, address))
}

/// Buffer views left null because the host would refuse them
/// ([`buffer_view_ok`]), since the start.
pub(crate) static REFUSED_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the host device is gone, and why (the first time it is asked
/// after that): for passes that make many views, to name the one that did
/// it.
pub(crate) fn device_removed() -> Option<String> {
    let host = host()?;
    // SAFETY: a plain query.
    let reason = unsafe { host.device.GetDeviceRemovedReason() };
    reason.err().map(|e| e.to_string())
}

/// Writes of title view-heap slots with a placed texture view and with a
/// view of a texture object, since the start (diagnostic counts).
pub(crate) static PLACED_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static OBJECT_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Bytes per element and typed integer format bits of a buffer view, decoded
/// in a single pass over the view descriptor; `(None, 0)` if not a buffer view.
pub(super) fn view_stride_and_kind(view: &View) -> (Option<u32>, u32) {
    use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    if matches!(view, View::Constant(..)) && victory_shader::emit::table_cbv_raw() {
        return (Some(16), 0);
    }
    let Some((stride, raw, format)) = view_elements(view) else {
        return (None, 0);
    };
    let bytes = if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        crate::resource::element(format).map_or(0, |(bytes, _)| bytes as u32)
    };
    let kind = if stride == 0 && !raw {
        match format {
            3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => VIEW_INTEGER,
            4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => VIEW_INTEGER | VIEW_SIGNED,
            _ => 0,
        }
    } else {
        0
    };
    (Some(bytes), kind)
}

/// Packed `[word0, view_offset_bytes]` for [`victory_shader::emit::SLOT_TAG_BASES`]:
/// `word0 = (elem_bytes << 24) | tag_base`, `view_offset_bytes` skewed to the
/// 64 KiB-aligned start of the underlying `Shadow`. Resolves via [`buffer_copy`]
/// so `buffer_extent` and `view_home` own-byte copies match the exact `Shadow`
/// bound by `make_twinned` and tracked by `card_pass`. Returns `[0, 0]` when
/// write-tagging is inactive or the view does not target a tracked carded copy.
pub(super) fn view_tag_info(view: &View) -> [u32; 2] {
    if !crate::host::write_tag::active() {
        return [0, 0];
    }
    let Some((shadow, start, _len)) = buffer_copy(view) else {
        return [0, 0];
    };
    let base = shadow.tag_base();
    if base == 0 || shadow.is_wc_no_back() {
        return [0, 0];
    }
    let elem = view_stride_and_kind(view).0.unwrap_or(4).min(255);
    let word0 = (elem << victory_shader::emit::TAG_ELEM_SHIFT)
        | (base & victory_shader::emit::TAG_BASE_MASK);
    [word0, shadow.tag_view_offset(start)]
}

/// Packed [`victory_shader::emit::SLOT_STRIDES`] word for `view`.
pub(super) fn view_stride_word(view: &View) -> u32 {
    let (stride, kind) = view_stride_and_kind(view);
    stride.unwrap_or(0) | kind
}

#[cfg(test)]
pub(super) fn view_stride(view: &View) -> Option<u32> {
    view_stride_and_kind(view).0
}

#[cfg(test)]
pub(super) fn view_kind(view: &View) -> u32 {
    view_stride_and_kind(view).1
}

/// A buffer view's structure stride, whether it is raw, and its format;
/// `None` if `view` is not a buffer view.
pub(super) fn view_elements(view: &View) -> Option<(u32, bool, u32)> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
            (d[..10].try_into().ok()?, *unordered)
        }
        _ => return None,
    };
    // SAFETY: buffer views' union members.
    Some(unsafe {
        if unordered {
            let d = uav_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, d.Format.0 as u32)
        } else {
            let d = srv_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, d.Format.0 as u32)
        }
    })
}

/// Whether a buffer view that begins `offset` bytes into its host copy begins
/// where no host view can: raw views begin on 16 bytes, others on a multiple
/// of their elements (`stride` of a structured one, which is made raw where it
/// can be, `element` of a typed one). The console's begin on any dword, and
/// the title puts parameter blocks at ring positions: a raw view of 128 bytes
/// at 8 (the colour table bakes'), structured ones of elements that are no
/// divisor of their place (the culling's 456-byte constants). Such a view gets
/// a copy of its own bytes ([`crate::shadow::exact`]). (A typed view of
/// 12-byte elements at a multiple of 16 that is none of 12 is one of them: it
/// was passed over, and stayed null.)
pub(super) fn off_elements(offset: u64, stride: u32, raw: bool, element: u64) -> bool {
    if raw {
        !offset.is_multiple_of(16)
    } else if stride > 0 {
        !offset.is_multiple_of(16) && !offset.is_multiple_of(u64::from(stride))
    } else {
        element > 0 && !offset.is_multiple_of(element)
    }
}

/// Whether `view` has a raw twin when its host slot is made ([`raw_twins`]):
/// a buffer view or a constant buffer's.
pub(super) fn twinned(view: &View) -> bool {
    matches!(view, View::Constant(..)) || view_elements(view).is_some()
}

/// Whether views off their copy's elements get a copy of their own bytes. On by
/// default; `VICTORY_VIEW_BYTES=0` leaves them null, as before.
pub(super) fn view_bytes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_BYTES").is_none_or(|v| v != "0"))
}

/// The copy the buffer view of `[start, start + len)` is made on: `shadow`, the one
/// its buffer has, or one of the view's own bytes ([`off_elements`]).
pub(super) fn view_home(
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    start: u64,
    len: u64,
    (stride, raw, format): (u32, bool, u32),
) -> std::sync::Arc<crate::shadow::Shadow> {
    let Some(offset) = shadow.offset_in(start).map(|_| shadow.offset(start)) else {
        return shadow;
    };
    if !view_bytes() {
        return shadow;
    }
    let element = crate::resource::element(format).map_or(0, |(bytes, _)| bytes);
    if !off_elements(offset, stride, raw, element) {
        return shadow;
    }
    crate::shadow::exact(start, len).unwrap_or(shadow)
}

/// For device-removed reports: what the slots of the title's view heap that
/// the words of user data may name hold now ([`crate::host::indirects`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn describe_slots(words: &[u32]) -> Vec<(usize, u32, String)> {
    crate::descriptor::with_view_heap(|host| {
        crate::host::indirects::slots(words, host.count, 6)
            .into_iter()
            .take(24)
            .map(|(word, slot)| (word, slot, host.describe_slot(slot).unwrap_or_default()))
            .collect()
    })
    .unwrap_or_default()
}

/// For `crate::book`: the bytes of up to `n` descriptors of the view heap from
/// slot `at` on (from the first twin on, where `at` lies before it and past
/// the others), as the card's heap has them: the first slot, the bytes, and
/// the slot behind the last one worth reading.
#[cfg(feature = "diagnostics")]
pub(crate) fn shown_bytes(at: u32, n: u32) -> Option<(u32, Vec<u8>, u32)> {
    crate::descriptor::with_view_heap(|host| {
        let own = host.count + host.dynamic;
        let end = if host.raw == 0 { own } else { host.raw + own };
        let at = if at >= own && at < host.raw { host.raw } else { at };
        let stop = if at < own { own } else { end };
        let n = n.min(stop.saturating_sub(at));
        if n == 0 || host.step != 32 {
            return None;
        }
        let mut bytes = vec![0u8; n as usize * 32];
        crate::host::read_into(host.cpu(at).ptr as *const u8, &mut bytes).then_some((at, bytes, end))
    })?
}

/// For `crate::book`: what our books say of a slot of the view heap.
#[cfg(feature = "diagnostics")]
pub(crate) fn slot_story(slot: u32) -> String {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::core::Interface;
    crate::descriptor::with_view_heap(|host| {
        let (index, twin) = if host.raw != 0 && slot >= host.raw { (slot - host.raw, true) } else { (slot, false) };
        let mut text = if index < host.count {
            format!("title slot {index}, made from {}", host.describe_slot(index).unwrap_or_default())
        } else {
            let taken = host.next.lock().unwrap_or_else(|e| e.into_inner()).is_taken((index - host.count) as usize);
            format!("dynamic slot {} (taken {taken:?})", index - host.count)
        };
        if twin {
            let made = host.twins.get(index as usize).map(|t| t.load(Relaxed));
            text.push_str(&format!(", its raw twin (made {made:?})"));
        }
        if let Some(at) = host.written.get(slot as usize) {
            text.push_str(&format!(", written last at {:.1} s", f64::from(at.load(Relaxed)) / 1e3));
        }
        let before = BEFORE.lock().unwrap_or_else(|e| e.into_inner()).get(&index).copied();
        if let Some((was, at, (started, finished), by)) = before {
            let what = match view_at(was as u32, (was >> 32) as u32) {
                _ if was == 0 => "nothing (or the neutral texture)".into(),
                None => "a view that is gone".into(),
                Some(view) => format!("{view:?}").chars().take(160).collect::<String>(),
            };
            text.push_str(&format!(
                ", changed ({by}) at {:.3} s with submissions {started} begun and {finished} finished, showed before: {what}",
                at as f64 / 1e3
            ));
        }
        let kept = host.kept_in(index);
        match kept {
            None => text.push_str(", holds nothing"),
            Some(resource) => {
                // SAFETY: a resource the slot holds.
                let d = unsafe { resource.GetDesc() };
                let gpu = if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
                    // SAFETY: as above.
                    unsafe { resource.GetGPUVirtualAddress() }
                } else {
                    0
                };
                text.push_str(&format!(
                    ", holds {:#x}: dimension {} {}x{}x{} levels {} f{} at {gpu:#x}, {} references",
                    resource.as_raw() as usize,
                    d.Dimension.0,
                    d.Width,
                    d.Height,
                    d.DepthOrArraySize,
                    d.MipLevels,
                    d.Format.0,
                    crate::host::references(&resource)
                ));
            }
        }
        text
    })
    .unwrap_or_default()
}

/// Host heaps' GPU ranges (start, bytes, bytes per slot, sampler), for
/// device-removed reports: a shader indexing a heap past its end faults.
pub(super) static GPU_RANGES: Mutex<Vec<(u64, u64, u64, bool)>> = Mutex::new(Vec::new());

/// For device-removed reports: where host GPU address `va` lies against
/// the host descriptor heaps.
pub(crate) fn near_heaps(va: u64) -> String {
    let ranges = GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    for &(start, bytes, step, sampler) in ranges.iter() {
        let kind = if sampler { "sampler" } else { "view" };
        let place = if va < start {
            format!("{:#x} below", start - va)
        } else if va < start + bytes {
            format!("inside, slot {}", (va - start) / step)
        } else {
            format!("{:#x} past its end (slot {})", va - start - bytes, (va - start) / step)
        };
        text.push_str(&format!("; {kind} heap {start:#x}+{bytes:#x}: {place}"));
    }
    text
}


/// A view description from its words, with the format as the host has it.
pub(super) fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    }
}

pub(super) fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>()
            .read_unaligned()
    }
}

/// A buffer view of title memory at `address` on its host copy: the first
/// element moves by the copy's offset.
/// Bytes per element of a buffer view.
pub(super) fn element_size(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    }
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) => (
            crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) => {
            let base = crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64;
            return unordered_range(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    let desc = srv_desc(words);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The address a shader finds in a descriptor of title memory: where a
/// buffer view starts, or the ray-tracing structure of a structure's view
/// (no resource: the view's description holds the address, and the shader
/// walks the structure from there itself).
pub(crate) fn view_address(view: &View) -> Option<u64> {
    const STRUCTURE: u32 = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
    match view {
        View::Shader(_, Some(desc)) if desc[1] == STRUCTURE => {
            Some(u64::from(desc[4]) | u64::from(desc[5]) << 32)
        }
        _ => buffer_range(view).map(|range| range.0),
    }
}

/// The title memory the host slot of buffer view `view` is made on
/// (address, bytes): the whole buffer the view is of, which is what
/// [`make`] finds the host copy by. [`buffer_range`] is the part of it the
/// view reads.
pub(crate) fn buffer_extent(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Shader(r, Some(_)) | View::Unordered(r, _, Some(_)) => {
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            Some((data as u64, len))
        }
        View::Placed(_, resource, desc) if resource[0] == 1 => Some((
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            u64::from(resource[4]) | u64::from(resource[5]) << 32,
        )),
        _ => None,
    }
}

/// Whether a buffer view is brought up to date in the host copy its slot
/// shows ([`buffer_copy`]). On by default; `VICTORY_VIEW_EXTENT=0` looks the
/// copy up by the view's range alone, as before.
pub(super) fn view_extent() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_EXTENT").is_none_or(|v| v != "0"))
}

/// The host copy buffer view `view` reads, and the title range (address,
/// bytes) it reads there; `None` for other views and empty ranges.
///
/// The copy is the one the view's slot shows: [`make`] finds it by the
/// whole buffer the view is of ([`buffer_extent`]). Looked up by the range
/// the view reads, as it was, the copy is another one wherever the two
/// lookups differ: for memory outside buffer objects, a view of a part of a
/// buffer that crosses a window line (the buffer's window is two cells, the
/// part's one), and for buffer objects, a part that also lies in a smaller
/// buffer object. The slot then showed a copy nothing brought up to date,
/// and what shaders wrote through it was looked for in the other copy.
pub(crate) fn buffer_copy(view: &View) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
    if let &View::Constant(address, size) = view {
        if !victory_shader::emit::table_cbv_raw() || size == 0 {
            return None;
        }
        let bytes = u64::from(size.min(64 << 10)).next_multiple_of(4);
        let shadow = crate::shadow::find(address, bytes)?;
        return Some((view_home(shadow, address, bytes, (0, true, 0)), address, bytes));
    }
    let (address, len) = buffer_range(view)?;
    if len == 0 {
        return None;
    }
    if view_extent()
        && let Some((base, width)) = buffer_extent(view)
        // (The console is lax: a view may begin past its buffer's end.)
        && address >= base
        && address - base < width.max(1)
        && let Some(shadow) = crate::shadow::find(base, width)
    {
        return Some((view_home(shadow, address, len, view_elements(view)?), address, len));
    }
    let shadow = crate::shadow::find(address, len)?;
    Some((view_home(shadow, address, len, view_elements(view)?), address, len))
}

/// [`buffer_range`] of an unordered access view of memory at `base`.
pub(super) fn unordered_range(base: u64, words: &[u32; 10]) -> Option<(u64, u64)> {
    let desc = uav_desc(words);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32)?.0
    };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The host resource a slot made by [`make`] views, if any.
pub(super) type Kept = Option<ID3D12Resource>;

/// A structured buffer view (`first`, `count` elements of `stride` bytes,
/// `offset` bytes into its host copy) as a raw view of the same bytes:
/// its first dword and its dwords. Translated shaders read untyped buffers
/// as raw bytes at `element * stride + offset` (the stride from the
/// used-resource entry, or from the table by heap slot for a buffer picked
/// by index), and a raw read through a structured view gives zeros on
/// NVIDIA (reported upstream with PR #193; structured reads through raw
/// views were right there). So the host's view is raw whenever it can be:
/// the bytes must start on 16 (the host's raw view alignment) and be whole
/// dwords. A view that cannot stays structured.
pub(super) fn raw_window(offset: u64, first: u64, count: u32, stride: u32) -> Option<(u64, u32)> {
    if stride == 0 {
        return None;
    }
    let start = first.checked_mul(u64::from(stride))?.checked_add(offset)?;
    let bytes = u64::from(count) * u64::from(stride);
    (start % 16 == 0 && bytes % 4 == 0)
        .then(|| u32::try_from(bytes / 4).ok().map(|dwords| (start / 4, dwords)))
        .flatten()
}

/// Whether the host accepts a buffer view with these fields of a buffer of
/// `width` bytes. It removes the device for one it does not (view creation
/// returns nothing), and the console is laxer: the title's heap holds
/// views past their memory's end, of no elements, of typeless formats
/// without the raw flag, with strides the host has no structured buffers
/// for. Since every buffer view of the heap is made for shaders that pick
/// them by index, one such view ended the run (2026-11-24, run 10).
pub(super) fn buffer_view_ok(format: DXGI_FORMAT, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> bool {
    use crate::resource::family;
    let f = format.0 as u32;
    let element = if raw {
        // raw: R32 typeless, counted in dwords, starting on 16 bytes
        if format != DXGI_FORMAT_R32_TYPELESS || stride != 0 || !first.is_multiple_of(4) {
            return false;
        }
        4
    } else if stride > 0 {
        // structured: no format, a stride the host takes
        if format != DXGI_FORMAT_UNKNOWN || stride > 2048 || !stride.is_multiple_of(4) {
            return false;
        }
        u64::from(stride)
    } else {
        // typed: a format with a size that is not typeless
        let typeless = family(f) == f && family(f + 1) == f;
        match crate::resource::element(f) {
            Some((bytes, 1)) if f != 0 && !typeless && bytes > 0 => bytes,
            _ => return false,
        }
    };
    count > 0
        && first
            .checked_add(u64::from(count))
            .and_then(|end| end.checked_mul(element))
            .is_some_and(|end| end <= width)
}
