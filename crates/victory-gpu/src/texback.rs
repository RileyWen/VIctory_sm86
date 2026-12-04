//! Textures shaders write that the title's own code then reads on the CPU.
//! On the console the CPU and the GPU share memory, so what a compute pass
//! stores into a texture is in title memory for the CPU to read. Here it stays
//! in the texture's host copy. The title's ocean is one: its wave passes write
//! a 256x256 height map (R32_FLOAT) and a displacement map (R32G32_FLOAT), and
//! its CPU code samples both, which is what boats float on; it read memory
//! nothing had written (run rw1, `VICTORY_READ_WATCH=1`: about 30 places in
//! the title read those two kinds), and boats sank.
//!
//! For textures of the kinds in `VICTORY_TEXTURE_BACK` (comma-separated
//! `<width>x<height>f<format>`; unset or `1`: the four water formats found by
//! the upstream trace; `0`: none), a list in which shaders write one copies it
//! into a read-back buffer of ours when it closes, and once the list has run
//! the texels are tiled into the texture's title memory in the console's
//! layout, as the console's GPU would have left them.
//!
//! shortcut: by kind, not by texture: textures of those kinds the title never
//! reads are copied back too (about a megabyte per such list). The copy shows
//! what the list's last write left; a title read in between sees the frame
//! before, as it would before the console's GPU has run.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;

use crate::object::This;

/// The kinds copied back: (width, height, format).
fn kinds() -> &'static [(u64, u32, u32)] {
    static KINDS: OnceLock<Vec<(u64, u32, u32)>> = OnceLock::new();
    KINDS.get_or_init(|| {
        const DEFAULT: &str = "256x256f41,256x256f16,64x64f16,128x128f36";
        let list = match std::env::var("VICTORY_TEXTURE_BACK").as_deref() {
            Ok("1") | Err(_) => DEFAULT.to_owned(),
            Ok(spec) => spec.to_owned(),
        };
        let kinds: Vec<(u64, u32, u32)> = list
            .split(',')
            .filter_map(|k| {
                let (size, format) = k.trim().split_once('f')?;
                let (w, h) = size.split_once('x')?;
                Some((w.parse().ok()?, h.parse().ok()?, format.parse().ok()?))
            })
            .collect();
        if !kinds.is_empty() {
            tracing::info!(?kinds, "textures of these kinds that shaders write are copied back into title memory (VICTORY_TEXTURE_BACK)");
        }
        kinds
    })
}

/// Whether title texture `resource` is of a kind copied back.
pub(crate) fn wanted(resource: This) -> bool {
    let kinds = kinds();
    !kinds.is_empty()
        && crate::resource::texture_kind(resource).is_some_and(|k| kinds.contains(&k))
}

/// An outstanding write to a specific allocation. Mapping and resource
/// changes invalidate only the writes that could touch the replaced memory.
struct Ticket {
    owner: usize,
    at: usize,
    end: usize,
    valid: AtomicBool,
}

static TICKETS: Mutex<Vec<Weak<Ticket>>> = Mutex::new(Vec::new());
static TRACKING: AtomicBool = AtomicBool::new(false);

fn track(owner: usize, at: usize, end: usize) -> Arc<Ticket> {
    let ticket = Arc::new(Ticket { owner, at, end, valid: AtomicBool::new(true) });
    let mut tickets = TICKETS.lock().unwrap_or_else(|e| e.into_inner());
    tickets.retain(|weak| weak.strong_count() != 0);
    tickets.push(Arc::downgrade(&ticket));
    TRACKING.store(true, Ordering::Relaxed);
    ticket
}

fn invalidate(matches: impl Fn(&Ticket) -> bool) {
    if !TRACKING.load(Ordering::Relaxed) {
        return;
    }
    TICKETS.lock().unwrap_or_else(|e| e.into_inner()).retain(|weak| {
        let Some(ticket) = weak.upgrade() else { return false };
        if matches(&ticket) {
            ticket.valid.store(false, Ordering::Release);
        }
        true
    });
}

pub(crate) fn released(owner: usize) {
    invalidate(|ticket| ticket.owner == owner);
}

pub(crate) fn replaced(at: usize) {
    invalidate(|ticket| ticket.at == at);
}

pub(crate) fn remapped(at: usize, len: usize) {
    let end = at.saturating_add(len);
    invalidate(|ticket| at < ticket.end && ticket.at < end);
}

pub(crate) struct Target {
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    layout: Arc<victory_formats::texture::Layout>,
    ticket: Arc<Ticket>,
}

impl Target {
    pub(crate) fn new(resource: This) -> Option<Self> {
        // Keep the host copy independently of the title's resource lifetime.
        let copy = crate::resource::host_copy(resource)?;
        let _mapping = crate::watch::title_memory_reading();
        let (layout, at, size) = crate::resource::title_texture(resource)?;
        let end = at.checked_add(size).filter(|&end| at != 0 && end > at)?;
        let ticket = track(resource as usize, at, end);
        Some(Self { copy, layout, ticket })
    }

    pub(crate) fn owner(&self) -> usize { self.ticket.owner }
}

/// Inline single-subresource footprint metadata (covers >99% of `texback`
/// 1-mip water textures with zero heap allocation) with multi-subresource fallback.
enum Subresources {
    Single(D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u32),
    Multi(Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>, Vec<u32>),
}

impl Subresources {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Single(..) => 1,
            Self::Multi(fps, _) => fps.len(),
        }
    }

    #[inline]
    fn as_slices(&self) -> (&[D3D12_PLACED_SUBRESOURCE_FOOTPRINT], &[u32]) {
        match self {
            Self::Single(fp, r) => (std::slice::from_ref(fp), std::slice::from_ref(r)),
            Self::Multi(fps, rs) => (fps, rs),
        }
    }
}

/// The readback resources and the allocation the pixels belong to.
pub(crate) struct Back {
    buffer: crate::host::PooledReadback,
    subs: Subresources,
    mips: u32,
    layout: Arc<victory_formats::texture::Layout>,
    ticket: Arc<Ticket>,
}

impl Back {
    pub(crate) fn range(&self) -> (usize, usize) {
        (self.ticket.at, self.ticket.end)
    }

    pub(crate) fn is_valid(&self) -> bool {
        self.ticket.valid.load(Ordering::Acquire)
    }

    /// Consumes a superseded `Back` (e.g. overwritten by a later `Back` to the
    /// exact same title allocation in the same landing batch) and returns its
    /// persistently mapped readback buffer for batched pool recycling.
    pub(crate) fn into_buffer(self) -> crate::host::PooledReadback {
        self.buffer
    }
}

/// Records a host copy from a texture already in COPY_SOURCE.
pub(crate) fn record(list: &ID3D12GraphicsCommandList, target: Target) -> Option<Back> {
    if !target.ticket.valid.load(Ordering::Acquire) {
        return None;
    }
    let host = crate::host::host()?;
    let texture = &target.copy.texture;
    // SAFETY: a live texture kept through the command list's state tracking.
    let desc = unsafe { texture.GetDesc() };
    let mips = u32::from(desc.MipLevels.max(1));
    let subresources = mips * u32::from(desc.DepthOrArraySize.max(1));
    let n = subresources as usize;
    let mut total = 0u64;
    let subs = if n == 1 {
        let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut r = 0u32;
        // SAFETY: out pointers for 1 subresource.
        unsafe {
            host.device.GetCopyableFootprints(
                &desc,
                0,
                1,
                0,
                Some(&mut fp),
                Some(&mut r),
                None,
                Some(&mut total),
            )
        };
        Subresources::Single(fp, r)
    } else {
        let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
        let mut rows = vec![0u32; n];
        // SAFETY: out arrays of `n` entries.
        unsafe {
            host.device.GetCopyableFootprints(
                &desc,
                0,
                subresources,
                0,
                Some(footprints.as_mut_ptr()),
                Some(rows.as_mut_ptr()),
                None,
                Some(&mut total),
            )
        };
        Subresources::Multi(footprints, rows)
    };
    let (fps, rs) = subs.as_slices();
    // The last footprint's advertised extent can omit row-end padding.
    // The tiler reads a pitched slice, so the mapped buffer must include it.
    for (footprint, &rows) in fps.iter().zip(rs) {
        let format = footprint.Footprint;
        let pitched = u64::from(format.RowPitch)
            .checked_mul(u64::from(rows))?
            .checked_mul(u64::from(format.Depth))?;
        total = total.max(footprint.Offset.checked_add(pitched)?);
    }
    let buffer = host.take_read_back_buffer(total)?;
    for (i, footprint) in fps.iter().enumerate() {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(&buffer.buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
        };
        // SAFETY: an open list; the texture is in the copy-source state.
        unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    Some(Back { buffer, subs, mips, layout: target.layout, ticket: target.ticket })
}

fn covers_exact_full_layout(
    layout: &victory_formats::texture::Layout,
    mips: u32,
    subresources: usize,
    size: usize,
) -> bool {
    if layout.desc.dimension == victory_formats::texture::Dimension::Tex3d
        || mips as usize != layout.mips.len()
        || subresources != layout.mips.len().saturating_mul(layout.slices as usize)
        || layout.size as usize != size
    {
        return false;
    }
    let elem = u64::from(layout.desc.element_bytes);
    let mut slice_bytes = 0u64;
    for m in &layout.mips {
        if m.width != m.pitch || m.height != m.rows {
            return false;
        }
        slice_bytes = slice_bytes.saturating_add(u64::from(m.width) * u64::from(m.height) * elem);
    }
    slice_bytes.saturating_mul(u64::from(layout.slices)) == size as u64
}

/// Whether tiling all subresources of `back` overwrites every single byte in
/// `[0..size)` with zero uncovered mip/slice/padding bytes, making the initial
/// `read_into` from title memory unnecessary.
fn covers_exact_full(back: &Back, size: usize) -> bool {
    covers_exact_full_layout(&back.layout, back.mips, back.subs.len(), size)
}

/// Once the list has run, tile its texels back into the same title allocation
/// and push the completed persistently mapped read-back buffer into `reclaim`
/// for batched pooling (0 `Map`/`Unmap`, 0 `GetDesc`).
///
/// Heavy CPU work (`layout.tile()`) runs completely outside `TICKETS` and
/// `title_memory_reading()` using a reused thread-local scratch buffer; the
/// narrow `Mutex` is held only around the final validity re-check and
/// `copy_host_to_title`.
pub(crate) fn land_with_reclaim(back: Back, reclaim: &mut Vec<crate::host::PooledReadback>) {
    static COPIED: AtomicU64 = AtomicU64::new(0);
    static STALE: AtomicU64 = AtomicU64::new(0);
    // Lock-free fast pre-check before touching any scratch buffer or tiling.
    if !back.ticket.valid.load(Ordering::Acquire) {
        let skipped = STALE.fetch_add(1, Ordering::Relaxed) + 1;
        if skipped.is_power_of_two() {
            tracing::info!(skipped, "skipping texture readbacks whose title allocation changed");
        }
        reclaim.push(back.buffer);
        return;
    }
    let (at, end) = back.range();
    let size = end - at;
    let exact_full = covers_exact_full(&back, size);

    thread_local! {
        static SCRATCH: std::cell::Cell<Vec<u8>> = const { std::cell::Cell::new(Vec::new()) };
    }
    let mut tiled = SCRATCH.take();
    if tiled.len() < size {
        tiled.resize(size, 0);
    }
    let dst = &mut tiled[..size];

    // Keep title bytes the subresources do not cover (skipped when 100% of
    // `[0..size)` is mathematically guaranteed to be overwritten by `tile`).
    if !exact_full {
        crate::land::count(crate::land::stat::RB_TB_PARTIAL, 1);
        let t_rd = std::time::Instant::now();
        let _mapping = crate::watch::title_memory_reading();
        let ok = back.ticket.valid.load(Ordering::Acquire)
            && crate::host::read_into(at as *const u8, dst);
        crate::land::spent(crate::land::stat::RB_TB_READ, t_rd);
        if !ok {
            if tiled.capacity() > 4 * 1024 * 1024 && size <= 1024 * 1024 {
                tiled.clear();
                tiled.shrink_to(1024 * 1024);
            }
            SCRATCH.set(tiled);
            reclaim.push(back.buffer);
            return;
        }
    }

    // Heavy work (CPU software tiling from persistently mapped READBACK buffer)
    // runs completely lock-free with zero `Map`/`Unmap` driver calls.
    let t_tile = std::time::Instant::now();
    let data = back.buffer.ptr;
    let (fps, rs) = back.subs.as_slices();
    let mut tiled_ok = true;
    for (i, (footprint, &rows)) in fps.iter().zip(rs).enumerate() {
        let (mip, slice) = (i as u32 % back.mips, i as u32 / back.mips);
        let f = footprint.Footprint;
        let pitch = f.RowPitch as usize;
        let len = pitch * rows as usize * f.Depth as usize;
        // SAFETY: persistently mapped `D3D12_HEAP_TYPE_READBACK` buffer written
        // by the GPU flight that has already completed.
        let linear = unsafe { std::slice::from_raw_parts(data.add(footprint.Offset as usize), len) };
        if let Err(e) = back.layout.tile(dst, mip, slice, linear, pitch, pitch * rows as usize) {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(?e, mip, slice, "a texture copied back could not be tiled"));
            tiled_ok = false;
            break;
        }
    }
    crate::land::spent(crate::land::stat::RB_TB_TILE, t_tile);

    if tiled_ok {
        let t_wr = std::time::Instant::now();
        let mut landed = false;
        {
            let _mapping = crate::watch::title_memory_reading();
            let _ticket_guard = TICKETS.lock().unwrap_or_else(|e| e.into_inner());
            if back.ticket.valid.load(Ordering::Acquire) {
                crate::host::copy_host_to_title(at as *mut u8, dst.as_ptr(), size);
                landed = true;
            } else {
                let skipped = STALE.fetch_add(1, Ordering::Relaxed) + 1;
                if skipped.is_power_of_two() {
                    tracing::info!(skipped, "skipping texture readbacks whose title allocation changed");
                }
            }
        }
        crate::land::spent(crate::land::stat::RB_TB_WRITE, t_wr);
        if landed {
            let copied = COPIED.fetch_add(1, Ordering::Relaxed) + 1;
            if copied == 1 || copied.is_multiple_of(128) {
                tracing::info!(copied, bytes = size, "texture readback landed");
            }
        }
    }

    if tiled.capacity() > 4 * 1024 * 1024 && size <= 1024 * 1024 {
        tiled.clear();
        tiled.shrink_to(1024 * 1024);
    }
    SCRATCH.set(tiled);
    reclaim.push(back.buffer);
}

/// Legacy borrowed entry point (used only by non-relay synchronous paths).
pub(crate) fn land(back: &Back) {
    if !back.ticket.valid.load(Ordering::Acquire) {
        return;
    }
    let (at, end) = back.range();
    let size = end - at;
    let exact_full = covers_exact_full(back, size);
    let mut tiled = vec![0u8; size];
    if !exact_full {
        let _mapping = crate::watch::title_memory_reading();
        if !back.ticket.valid.load(Ordering::Acquire)
            || !crate::host::read_into(at as *const u8, &mut tiled)
        {
            return;
        }
    }
    let data = back.buffer.ptr;
    let (fps, rs) = back.subs.as_slices();
    let mut tiled_ok = true;
    for (i, (footprint, &rows)) in fps.iter().zip(rs).enumerate() {
        let (mip, slice) = (i as u32 % back.mips, i as u32 / back.mips);
        let f = footprint.Footprint;
        let pitch = f.RowPitch as usize;
        let len = pitch * rows as usize * f.Depth as usize;
        // SAFETY: persistently mapped `D3D12_HEAP_TYPE_READBACK` buffer written
        // by the completed list.
        let linear = unsafe { std::slice::from_raw_parts(data.add(footprint.Offset as usize), len) };
        if let Err(e) = back.layout.tile(&mut tiled, mip, slice, linear, pitch, pitch * rows as usize) {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(?e, mip, slice, "a texture copied back could not be tiled"));
            tiled_ok = false;
            break;
        }
    }
    if tiled_ok {
        let _mapping = crate::watch::title_memory_reading();
        let _ticket_guard = TICKETS.lock().unwrap_or_else(|e| e.into_inner());
        if back.ticket.valid.load(Ordering::Acquire) {
            crate::host::copy_host_to_title(at as *mut u8, tiled.as_ptr(), size);
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_readbacks_for_changed_allocations_are_invalidated() {
        let first = track(91, 0x1000, 0x2000);
        let next = track(92, 0x2000, 0x3000);
        let far = track(93, 0x4000, 0x5000);

        remapped(0x0f00, 0x200);
        assert!(!first.valid.load(Ordering::Acquire));
        assert!(next.valid.load(Ordering::Acquire));
        replaced(0x2000);
        assert!(!next.valid.load(Ordering::Acquire));
        assert!(far.valid.load(Ordering::Acquire));

        released(93);
        assert!(!far.valid.load(Ordering::Acquire));
        assert!(track(94, 0x2000, 0x3000).valid.load(Ordering::Acquire));
    }

    #[test]
    fn covers_exact_full_detects_exact_vs_padded_or_partial_layouts() {
        use victory_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};
        // 256x256 R32_FLOAT (DXGI format 41) 1-mip 64KB_S: exact 262,144 bytes, 0 padding.
        let exact = Texture::new(&TextureDesc {
            dimension: Dimension::Tex2d,
            width: 256,
            height: 256,
            depth_or_array: 1,
            mips: 1,
            format: 41,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        })
        .unwrap();
        let layout = &exact.planes[0].layout;
        assert!(covers_exact_full_layout(layout, 1, 1, exact.size as usize));
        // Partial subresource count or mismatched size must fall back to read_into.
        assert!(!covers_exact_full_layout(layout, 1, 0, exact.size as usize));
        assert!(!covers_exact_full_layout(layout, 1, 1, exact.size as usize + 4096));

        // Non-power-of-two width has pitch padding inside the tile -> must NOT skip read_into.
        let padded = Texture::new(&TextureDesc {
            dimension: Dimension::Tex2d,
            width: 100,
            height: 100,
            depth_or_array: 1,
            mips: 1,
            format: 41,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        })
        .unwrap();
        assert!(!covers_exact_full_layout(
            &padded.planes[0].layout,
            1,
            1,
            padded.size as usize
        ));
    }
}
