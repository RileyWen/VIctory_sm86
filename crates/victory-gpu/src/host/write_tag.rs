//! GPU Shader Write-Tagging (`VICTORY_WRITE_TAG`): replaces per-submission
//! GPU compute hash/compare passes (`card_pass`) with a tiny L2-resident
//! monotonic stamp table (`SLOT_DIRTY_TAGS`, 65,536 dwords = 256 KiB) updated
//! via Wave32-coalesced `InterlockedMax` directly from translated buffer UAV
//! stores.
//!
//! Modes:
//! - `VICTORY_WRITE_TAG=0` (or unset): disabled, legacy `card_pass` hash/compare.
//! - `VICTORY_WRITE_TAG=check`: runs BOTH write-tagging AND legacy `card_pass`,
//!   verifying 0 missed dirty pieces on live gameplay and logging any mismatch.
//! - `VICTORY_WRITE_TAG=1`: full-speed write-tag mode — skips `sync` hash
//!   passes, `check` compare passes, and global UAV barriers on write-tagged
//!   submissions.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Check,
    On,
}

/// Active `VICTORY_WRITE_TAG` mode.
#[inline]
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_WRITE_TAG").ok().as_deref().map(str::trim) {
        Some("1") => Mode::On,
        Some("check") | Some("CHECK") => Mode::Check,
        _ => Mode::Off,
    })
}

/// Whether shader write-tagging is active (`On` or `Check`).
#[inline]
pub(crate) fn active() -> bool {
    mode() != Mode::Off
}

/// Whether legacy `card_pass` compare can be skipped for fully write-tagged
/// submissions (`VICTORY_WRITE_TAG=1`).
#[inline]
pub(crate) fn replaces_compare() -> bool {
    mode() == Mode::On
}

/// Monotonic non-zero `u32` recording stamp assigned to each opened `HostList`.
static NEXT_STAMP: AtomicU32 = AtomicU32::new(1);

#[inline]
pub(crate) fn next_stamp() -> u32 {
    loop {
        let s = NEXT_STAMP.fetch_add(1, Ordering::Relaxed);
        if s != 0 {
            return s;
        }
    }
}

/// `[tagged_pieces_checked, tagged_pieces_dirty, check_mismatches, compare_passes_saved,
///   fallback_untagged_list, fallback_no_tag_base, fallback_other]`
pub(crate) static STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Contiguous piece-index range allocator over `1 .. DIRTY_TAGS_COUNT`
/// (index 0 is the unused sink).
struct TagPool {
    /// Sorted, disjoint, non-adjacent free intervals `(start, len)`.
    free: Vec<(u32, u32)>,
    /// Highest piece index ever handed out + 1 (bounds readback copies).
    high_water: u32,
}

impl TagPool {
    fn new() -> Self {
        let cap = victory_shader::emit::DIRTY_TAGS_COUNT;
        Self {
            free: vec![(1, cap - 1)],
            high_water: 1,
        }
    }

    fn alloc(&mut self, pieces: u32) -> u32 {
        if pieces == 0 {
            return 0;
        }
        for i in 0..self.free.len() {
            let (start, len) = self.free[i];
            if len >= pieces {
                if len == pieces {
                    self.free.remove(i);
                } else {
                    self.free[i] = (start + pieces, len - pieces);
                }
                self.high_water = self.high_water.max(start + pieces);
                return start;
            }
        }
        0
    }

    fn free_range(&mut self, base: u32, pieces: u32) {
        if base == 0 || pieces == 0 {
            return;
        }
        let end = base + pieces;
        let idx = self.free.partition_point(|&(s, _)| s < base);
        self.free.insert(idx, (base, pieces));
        // Coalesce with next.
        if idx + 1 < self.free.len() && end == self.free[idx + 1].0 {
            let next_len = self.free.remove(idx + 1).1;
            self.free[idx].1 += next_len;
        }
        // Coalesce with previous.
        if idx > 0 {
            let prev = self.free[idx - 1];
            if prev.0 + prev.1 == self.free[idx].0 {
                let cur_len = self.free.remove(idx).1;
                self.free[idx - 1].1 += cur_len;
            }
        }
    }
}

static POOL: OnceLock<Mutex<TagPool>> = OnceLock::new();

fn pool() -> &'static Mutex<TagPool> {
    POOL.get_or_init(|| Mutex::new(TagPool::new()))
}

/// Allocates `pieces` contiguous 64 KiB tag slots for a carded `Shadow`
/// (returns `0` when write-tagging is off or the pool is full).
pub(crate) fn alloc_pieces(pieces: u32) -> u32 {
    if !active() || pieces == 0 {
        return 0;
    }
    pool().lock().unwrap_or_else(|e| e.into_inner()).alloc(pieces)
}

/// Releases `pieces` contiguous tag slots previously returned by [`alloc_pieces`].
pub(crate) fn free_pieces(base: u32, pieces: u32) {
    if base == 0 || pieces == 0 {
        return;
    }
    pool().lock().unwrap_or_else(|e| e.into_inner()).free_range(base, pieces);
}

/// Highest allocated piece index + 1 (at least 1, at most `DIRTY_TAGS_COUNT`).
pub(crate) fn high_water() -> u32 {
    if !active() {
        return 0;
    }
    pool()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .high_water
        .min(victory_shader::emit::DIRTY_TAGS_COUNT)
}

/// Global GPU `DIRTY_TAGS` CPU-readable UAV (`CUSTOM L0` shared buffer,
/// identical to `CardWork::differs`): GPU shaders write monotonic stamps via
/// Wave32-coalesced + L2-filtered `InterlockedMax` (~1 write per dirty 64 KiB
/// piece per submission), and the relay/submit thread reads the mapped mirror
/// directly on fence completion with zero extra copy-queue round-trips.
pub(crate) struct Buffers {
    pub(crate) _buffer: ID3D12Resource,
    pub(crate) uav_gpu: u64,
    pub(crate) data: usize,
    pub(crate) dwords: usize,
}

// SAFETY: D3D12 resources are free-threaded; the persistently mapped buffer is
// read on the relay/submit thread only after the flight's fence completes.
unsafe impl Send for Buffers {}
unsafe impl Sync for Buffers {}

static BUFFERS: OnceLock<Option<Buffers>> = OnceLock::new();

/// Returns (lazily creating) the global `DIRTY_TAGS` shared UAV buffer.
pub(crate) fn buffers(host: &Host) -> Option<&'static Buffers> {
    if !active() {
        return None;
    }
    BUFFERS
        .get_or_init(|| {
            let dwords = victory_shader::emit::DIRTY_TAGS_COUNT as usize;
            let bytes = (dwords * 4) as u64;
            let (buffer, data) = host.shared_buffer(bytes)?;
            name(&buffer, || "victory: shader write-tag dirty stamps (UAV)".into());
            // SAFETY: persistently mapped buffer of `bytes` bytes; live resource.
            let uav_gpu = unsafe {
                std::ptr::write_bytes(data, 0, bytes as usize);
                buffer.GetGPUVirtualAddress()
            };
            Some(Buffers {
                _buffer: buffer,
                uav_gpu,
                data: data as usize,
                dwords,
            })
        })
        .as_ref()
}

/// GPU virtual address of `SLOT_DIRTY_TAGS` (`0` if inactive or unavailable).
pub(crate) fn uav_gpu() -> u64 {
    if !active() {
        return 0;
    }
    host().and_then(buffers).map_or(0, |b| b.uav_gpu)
}

/// Returns a slice of the mapped `DIRTY_TAGS` buffer after flight completion.
///
/// # Safety
/// The submissions whose writes are inspected must have completed on the GPU.
pub(crate) unsafe fn tags_slice(host: &Host) -> &'static [u32] {
    let Some(bufs) = buffers(host) else {
        return &[];
    };
    let n = (high_water() as usize).min(bufs.dwords);
    if n == 0 {
        return &[];
    }
    // SAFETY: persistently mapped shared buffer of `bufs.dwords` u32s.
    unsafe { std::slice::from_raw_parts(bufs.data as *const u32, n) }
}

/// Logs per-frame write-tag telemetry when `VICTORY_WRITE_TAG` is active.
pub(crate) fn log_stats(frames: f64) {
    if !active() {
        return;
    }
    let [checked, dirty, mismatches, saved, fb_untagged, fb_no_base, fb_other] =
        [0, 1, 2, 3, 4, 5, 6].map(|i| STATS[i].swap(0, Ordering::Relaxed));
    if checked == 0 && saved == 0 && mismatches == 0 && fb_untagged + fb_no_base + fb_other == 0 {
        return;
    }
    let label = match mode() {
        Mode::Check => "check",
        Mode::On => "1",
        Mode::Off => "0",
    };
    tracing::info!(
        "shader write-tags per frame (VICTORY_WRITE_TAG={label}): {:.0} pieces checked, {:.0} tagged dirty, {:.0} compare passes skipped (fallbacks: {:.0} untagged_list, {:.0} no_tag_base, {:.0} other), {} check mismatches",
        checked as f64 / frames,
        dirty as f64 / frames,
        saved as f64 / frames,
        fb_untagged as f64 / frames,
        fb_no_base as f64 / frames,
        fb_other as f64 / frames,
        mismatches,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tag_pool_allocates_frees_and_coalesces() {
        let mut p = TagPool::new();
        let a = p.alloc(10);
        let b = p.alloc(20);
        let c = p.alloc(5);
        assert_eq!((a, b, c), (1, 11, 31));
        assert_eq!(p.high_water, 36);

        // Free middle then left then right -> should coalesce back to 1 range.
        p.free_range(b, 20);
        assert_eq!(p.free.len(), 2);
        p.free_range(a, 10);
        assert_eq!(p.free.len(), 2);
        assert_eq!(p.free[0], (1, 30));
        p.free_range(c, 5);
        assert_eq!(p.free.len(), 1);
        assert_eq!(p.free[0].0, 1);

        // Reuse from start.
        let d = p.alloc(25);
        assert_eq!(d, 1);
    }
}
