//! Interleaved 12/16-lane rANS entropy decoder (Opt B1 + Opt B2).
//!
//! - **Opt B1**: Structure-of-Arrays (SoA) lane state + `u16` bitmasks with a
//!   zero-allocation chunked interface (`LaneDecoder::decode_chunk`) so callers
//!   decode 256 blocks into an 8 KiB L1-resident stack buffer instead of
//!   allocating an entire `blocks * stride` heap buffer.
//! - **Opt B2**: Monomorphized `<COUNT, PER>` steady-state loop compiled under
//!   `#[target_feature(enable = "avx2,bmi1,popcnt")]` (with scalar fallback),
//!   branchless 3-cycle SIMD `bucket_of` over the 2 KiB L1 threshold table,
//!   and multiply-free rANS fast paths for buckets `b = 0, 1, 2`.

use super::tables::Tables;
use super::{Error, LOW, ROUND_BYTES};

/// The bucket holding `slot` (below 65536): the last whose start is at or
/// below it.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) fn bucket_of(t: &Tables, model: u8, slot: u32) -> usize {
    use std::arch::x86_64::*;
    // SAFETY: SSE2 is baseline on x86_64; `thresh_i16` is 16-byte aligned and
    // `model < MODELS` (128).
    unsafe {
        let ptr = t.thresh_i16.get_unchecked(usize::from(model) & 127).0.as_ptr();
        let thresh = _mm_load_si128(ptr.cast());
        let slot_s = ((slot as u16) ^ 0x8000) as i16;
        let cmp = _mm_cmpgt_epi16(_mm_set1_epi16(slot_s), thresh);
        (_mm_movemask_epi8(cmp) as u32).count_ones() as usize >> 1
    }
}

/// Scalar fallback for non-x86_64 targets.
#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
pub(super) fn bucket_of(t: &Tables, model: u8, slot: u32) -> usize {
    let m = usize::from(model) & 127;
    let start = &t.start[m];
    let mut b = usize::from(t.bucket[m][(slot >> 8) as usize]);
    while start[b + 1] <= slot {
        b += 1;
    }
    b
}

/// Branchless hardware-`popcnt` + SSE2 bucket lookup for the AVX2/BMI1/POPCNT
/// hot loop (no SWAR `.count_ones()` expansion).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,popcnt")]
#[inline]
unsafe fn bucket_of_hw(t: &Tables, m: usize, slot: u32) -> usize {
    use std::arch::x86_64::*;
    unsafe {
        let ptr = t.thresh_i16.get_unchecked(m).0.as_ptr();
        let thresh = _mm_load_si128(ptr.cast());
        let slot_s = ((slot as u16) ^ 0x8000) as i16;
        let cmp = _mm_cmpgt_epi16(_mm_set1_epi16(slot_s), thresh);
        (_mm_movemask_epi8(cmp) as u32).count_ones() as usize >> 1
    }
}

const SYM_BASE: [u32; 9] = [0, 1, 2, 4, 8, 16, 32, 64, 128];

/// Completely branchless rANS payload symbol decode `(sym, next_x)` unifying
/// all 9 buckets (`0..=8`) through one 16-byte `BucketEntry` load.
#[inline(always)]
pub(super) fn decode_symbol(t: &Tables, model: u8, x: u32) -> (u8, u32) {
    let m = usize::from(model) & 127;
    let slot = x & 0xffff;
    let b = bucket_of(t, model, slot);
    // SAFETY: `m < MODELS` (128) and `bucket_of` always returns `0..BUCKETS` (0..9).
    unsafe { decode_symbol_entry(t, m, b, x, slot) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,popcnt")]
#[inline]
unsafe fn decode_symbol_hw(t: &Tables, model: u8, x: u32) -> (u8, u32) {
    let m = usize::from(model) & 127;
    let slot = x & 0xffff;
    unsafe {
        let b = bucket_of_hw(t, m, slot);
        decode_symbol_entry(t, m, b, x, slot)
    }
}

#[inline(always)]
unsafe fn decode_symbol_entry(t: &Tables, m: usize, b: usize, x: u32, slot: u32) -> (u8, u32) {
    unsafe {
        let e = *t.entries.get_unchecked(m).get_unchecked(b);
        let offset = slot.wrapping_sub(e.start);
        let q = ((u64::from(offset) * e.recip) >> 32) as u32;
        let sym = (*SYM_BASE.get_unchecked(b) + q) as u8;
        let rem = offset.wrapping_sub(q.wrapping_mul(e.freq));
        (sym, (x >> 16).wrapping_mul(e.freq).wrapping_add(rem))
    }
}

const FLAG_RESET: u8 = 1;
const FLAG_LONG: u8 = 2;

/// Structure-of-Arrays state for 12 or 16 interleaved rANS lanes.
pub(super) struct LaneDecoder {
    count: usize,
    per: usize,
    #[cfg(test)]
    full: u16,
    width: [u8; 16],
    phase: [u8; 16],
    flags: [u8; 16],
    model: [u8; 16],
    x: [u32; 16],
    left: [u32; 16],
    latch: [u8; 16],
    out: [u8; 16],
    phase3_mask: u16,
    need_mask: u16,
    latch_mask: u16,
    out_mask: u16,
    stalled_mask: u16,
    done_mask: u16,
    /// Conservative lower bound on `min_{j < count} left[j]` while
    /// `phase3_mask == full`; decremented once per fast round.
    min_left: u32,
    idle: u32,
}

impl LaneDecoder {
    pub(super) fn new(widths: &[u8], per: usize) -> Self {
        let count = widths.len();
        debug_assert!(count == 12 || count == 16);
        let full = ((1u32 << count) - 1) as u16;
        let mut width = [0u8; 16];
        width[..count].copy_from_slice(widths);
        Self {
            count,
            per,
            #[cfg(test)]
            full,
            width,
            phase: [0; 16],
            flags: [0; 16],
            model: [0; 16],
            x: [0; 16],
            left: [0; 16],
            latch: [0; 16],
            out: [0; 16],
            phase3_mask: 0,
            need_mask: full,
            latch_mask: 0,
            out_mask: 0,
            stalled_mask: 0,
            done_mask: 0,
            min_left: 0,
            idle: 0,
        }
    }

    /// Decodes `blocks` records (`blocks * count * per` bytes) into `records`,
    /// advancing `src_pos` through `src`.
    #[inline]
    pub(super) fn decode_chunk(
        &mut self,
        t: &Tables,
        src: &[u8],
        src_pos: &mut usize,
        blocks: usize,
        records: &mut [u8],
        use_hw: bool,
    ) -> Result<(), Error> {
        self.decode_chunk_impl(t, src, src_pos, blocks, records, use_hw)
    }

    /// Exposed to tests so the hardware-accelerated path and scalar path can be
    /// verified bit-for-bit against each other on the same machine.
    pub(super) fn decode_chunk_impl(
        &mut self,
        t: &Tables,
        src: &[u8],
        src_pos: &mut usize,
        blocks: usize,
        records: &mut [u8],
        use_hw: bool,
    ) -> Result<(), Error> {
        #[cfg(target_arch = "x86_64")]
        if use_hw {
            // SAFETY: caller verified `avx2 + bmi1 + popcnt` support.
            return unsafe {
                match (self.count, self.per) {
                    (12, 1) => self.decode_chunk_hw::<12, 1>(t, src, src_pos, blocks, records),
                    (12, 2) => self.decode_chunk_hw::<12, 2>(t, src, src_pos, blocks, records),
                    _ => self.decode_chunk_hw::<16, 2>(t, src, src_pos, blocks, records),
                }
            };
        }
        let _ = use_hw;
        match (self.count, self.per) {
            (12, 1) => self.decode_chunk_scalar::<12, 1>(t, src, src_pos, blocks, records),
            (12, 2) => self.decode_chunk_scalar::<12, 2>(t, src, src_pos, blocks, records),
            _ => self.decode_chunk_scalar::<16, 2>(t, src, src_pos, blocks, records),
        }
    }

    /// Monomorphized `<COUNT, PER>` hot loop with hardware `avx2` + `bmi1`
    /// (`tzcnt`/`blsr`) + `popcnt` enabled for the entire chunk with zero
    /// cross-feature function call overhead.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi1,popcnt")]
    unsafe fn decode_chunk_hw<const COUNT: usize, const PER: usize>(
        &mut self,
        t: &Tables,
        src: &[u8],
        src_pos: &mut usize,
        blocks: usize,
        records: &mut [u8],
    ) -> Result<(), Error> {
        let full: u16 = ((1u32 << COUNT) - 1) as u16;
        let stride = COUNT * PER;
        let target_rows = blocks * PER;
        debug_assert!(records.len() >= blocks * stride);

        let mut row = 0usize;
        let mut at = 0usize;
        let src_len = src.len();

        while row < target_rows {
            if self.phase3_mask == full
                && self.min_left > 1
                && *src_pos + ROUND_BYTES <= src_len
            {
                let active = !self.stalled_mask & full;
                let mut latch_mask = self.latch_mask;
                let mut out_mask = self.out_mask;

                let mut m = active;
                while m != 0 {
                    let j = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let bit = 1u16 << j;
                    unsafe {
                        let mut x = *self.x.get_unchecked(j);
                        if x < LOW && (latch_mask & bit != 0) {
                            latch_mask &= !bit;
                            *self.left.get_unchecked_mut(j) =
                                self.left.get_unchecked(j).wrapping_sub(1);
                            x = (x << 8) | u32::from(*self.latch.get_unchecked(j));
                        }
                        if x > LOW {
                            let (sym, next_x) =
                                decode_symbol_hw(t, *self.model.get_unchecked(j), x);
                            *self.x.get_unchecked_mut(j) = next_x;
                            *self.out.get_unchecked_mut(j) = sym;
                            out_mask |= bit;
                        } else {
                            *self.x.get_unchecked_mut(j) = x;
                        }
                    }
                }
                self.latch_mask = latch_mask;
                self.out_mask = out_mask;
                self.need_mask = (self.need_mask & !active) | (!latch_mask & active);
                self.min_left -= 1;

                // Pure bitmask byte fetch + stall calculation (hardware popcnt/tzcnt/blsr).
                let waiting = out_mask & self.done_mask;
                let want = self.need_mask & !waiting;
                let taken = want.count_ones() as usize;
                if taken <= ROUND_BYTES {
                    let mut wm = want;
                    let mut p = *src_pos;
                    while wm != 0 {
                        let j = wm.trailing_zeros() as usize;
                        wm &= wm - 1;
                        unsafe {
                            *self.latch.get_unchecked_mut(j) = *src.get_unchecked(p);
                        }
                        p += 1;
                    }
                    *src_pos = p;
                    self.latch_mask |= want;
                    self.stalled_mask = waiting;
                } else {
                    let mut wm = want;
                    let mut p = *src_pos;
                    let mut fed = 0u16;
                    let mut last_j = 0usize;
                    for _ in 0..ROUND_BYTES {
                        let j = wm.trailing_zeros() as usize;
                        wm &= wm - 1;
                        last_j = j;
                        fed |= 1u16 << j;
                        unsafe {
                            *self.latch.get_unchecked_mut(j) = *src.get_unchecked(p);
                        }
                        p += 1;
                    }
                    *src_pos = p;
                    self.latch_mask |= fed;
                    let after_8 = if last_j == 15 {
                        0
                    } else {
                        !((1u16 << (last_j + 1)) - 1)
                    } & full;
                    self.stalled_mask = waiting | (self.need_mask & after_8);
                }

                // Emit ready symbols.
                let emit = out_mask & !self.stalled_mask;
                if emit == full {
                    unsafe {
                        let dst = records.as_mut_ptr().add(at);
                        if PER == 1 {
                            std::ptr::copy_nonoverlapping(self.out.as_ptr(), dst, COUNT);
                        } else {
                            for j in 0..COUNT {
                                *dst.add(j * 2) = *self.out.get_unchecked(j);
                            }
                        }
                    }
                    self.out_mask = 0;
                    self.done_mask = 0;
                    row += 1;
                    at += if PER == 1 {
                        stride
                    } else if row & 1 == 0 {
                        stride - 1
                    } else {
                        1
                    };
                    self.idle = 0;
                } else {
                    let mut em = emit;
                    while em != 0 {
                        let j = em.trailing_zeros() as usize;
                        em &= em - 1;
                        unsafe {
                            *records.get_unchecked_mut(at + j * PER) = *self.out.get_unchecked(j);
                        }
                    }
                    self.out_mask = out_mask & !emit;
                    self.done_mask |= emit;
                    let mut moved = emit != 0;
                    if self.done_mask == full {
                        row += 1;
                        at += if PER == 1 {
                            stride
                        } else if row & 1 == 0 {
                            stride - 1
                        } else {
                            1
                        };
                        self.done_mask = 0;
                        moved = true;
                    }
                    self.idle = if taken > 0 || moved { 0 } else { self.idle + 1 };
                    if self.idle > 3 {
                        return Err(Error("the stream ends early or is corrupt"));
                    }
                }
                continue;
            }

            self.general_round::<COUNT, PER>(t, src, src_pos, records, &mut row, &mut at)?;
        }
        Ok(())
    }

    fn decode_chunk_scalar<const COUNT: usize, const PER: usize>(
        &mut self,
        t: &Tables,
        src: &[u8],
        src_pos: &mut usize,
        blocks: usize,
        records: &mut [u8],
    ) -> Result<(), Error> {
        let full: u16 = ((1u32 << COUNT) - 1) as u16;
        let stride = COUNT * PER;
        let target_rows = blocks * PER;
        debug_assert!(records.len() >= blocks * stride);

        let mut row = 0usize;
        let mut at = 0usize;
        let src_len = src.len();

        while row < target_rows {
            if self.phase3_mask == full
                && self.min_left > 1
                && *src_pos + ROUND_BYTES <= src_len
            {
                let active = !self.stalled_mask & full;
                let mut m = active;
                while m != 0 {
                    let j = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let bit = 1u16 << j;
                    let mut x = self.x[j];
                    if x < LOW && (self.latch_mask & bit != 0) {
                        self.latch_mask &= !bit;
                        self.left[j] = self.left[j].wrapping_sub(1);
                        x = (x << 8) | u32::from(self.latch[j]);
                    }
                    if x > LOW {
                        let (sym, next_x) = decode_symbol(t, self.model[j], x);
                        self.x[j] = next_x;
                        self.out[j] = sym;
                        self.out_mask |= bit;
                    } else {
                        self.x[j] = x;
                    }
                }
                self.need_mask = (self.need_mask & !active) | (!self.latch_mask & active);
                self.min_left -= 1;

                let waiting = self.out_mask & self.done_mask;
                let want = self.need_mask & !waiting;
                let taken = want.count_ones() as usize;
                if taken <= ROUND_BYTES {
                    let mut wm = want;
                    let mut p = *src_pos;
                    while wm != 0 {
                        let j = wm.trailing_zeros() as usize;
                        wm &= wm - 1;
                        self.latch[j] = src[p];
                        p += 1;
                    }
                    *src_pos = p;
                    self.latch_mask |= want;
                    self.stalled_mask = waiting;
                } else {
                    let mut wm = want;
                    let mut p = *src_pos;
                    let mut fed = 0u16;
                    let mut last_j = 0usize;
                    for _ in 0..ROUND_BYTES {
                        let j = wm.trailing_zeros() as usize;
                        wm &= wm - 1;
                        last_j = j;
                        fed |= 1u16 << j;
                        self.latch[j] = src[p];
                        p += 1;
                    }
                    *src_pos = p;
                    self.latch_mask |= fed;
                    let after_8 = if last_j == 15 {
                        0
                    } else {
                        !((1u16 << (last_j + 1)) - 1)
                    } & full;
                    self.stalled_mask = waiting | (self.need_mask & after_8);
                }

                let emit = self.out_mask & !self.stalled_mask;
                if emit == full {
                    if PER == 1 {
                        records[at..at + COUNT].copy_from_slice(&self.out[..COUNT]);
                    } else {
                        for j in 0..COUNT {
                            records[at + j * 2] = self.out[j];
                        }
                    }
                    self.out_mask = 0;
                    self.done_mask = 0;
                    row += 1;
                    at += if PER == 1 {
                        stride
                    } else if row & 1 == 0 {
                        stride - 1
                    } else {
                        1
                    };
                    self.idle = 0;
                } else {
                    let mut em = emit;
                    while em != 0 {
                        let j = em.trailing_zeros() as usize;
                        em &= em - 1;
                        records[at + j * PER] = self.out[j];
                    }
                    self.out_mask &= !emit;
                    self.done_mask |= emit;
                    let mut moved = emit != 0;
                    if self.done_mask == full {
                        row += 1;
                        at += if PER == 1 {
                            stride
                        } else if row & 1 == 0 {
                            stride - 1
                        } else {
                            1
                        };
                        self.done_mask = 0;
                        moved = true;
                    }
                    self.idle = if taken > 0 || moved { 0 } else { self.idle + 1 };
                    if self.idle > 3 {
                        return Err(Error("the stream ends early or is corrupt"));
                    }
                }
                continue;
            }

            self.general_round::<COUNT, PER>(t, src, src_pos, records, &mut row, &mut at)?;
        }
        Ok(())
    }

    #[inline(never)]
    fn general_round<const COUNT: usize, const PER: usize>(
        &mut self,
        t: &Tables,
        src: &[u8],
        src_pos: &mut usize,
        records: &mut [u8],
        row: &mut usize,
        at: &mut usize,
    ) -> Result<(), Error> {
        let full: u16 = ((1u32 << COUNT) - 1) as u16;
        let stride = COUNT * PER;
        let src_len = src.len();
        let (mut taken, mut moved) = (0usize, false);
        for j in 0..COUNT {
            let bit = 1u16 << j;
            let before = taken;
            if self.stalled_mask & bit == 0 {
                self.step_lane_general(t, j);
            }
            let waiting = (self.out_mask & bit != 0) && (self.done_mask & bit != 0);
            if (self.need_mask & bit != 0) && !waiting && taken < ROUND_BYTES {
                if *src_pos < src_len {
                    self.latch[j] = src[*src_pos];
                    *src_pos += 1;
                    self.latch_mask |= bit;
                    taken += 1;
                }
            }
            let stalled = ((self.need_mask & bit != 0) && before >= ROUND_BYTES) || waiting;
            if stalled {
                self.stalled_mask |= bit;
            } else {
                self.stalled_mask &= !bit;
                if self.out_mask & bit != 0 {
                    records[*at + j * PER] = self.out[j];
                    self.out_mask &= !bit;
                    self.done_mask |= bit;
                    moved = true;
                }
            }
        }
        if self.done_mask == full {
            *row += 1;
            *at += if PER == 1 {
                stride
            } else if *row & 1 == 0 {
                stride - 1
            } else {
                1
            };
            self.done_mask = 0;
            moved = true;
        }
        self.idle = if taken > 0 || moved { 0 } else { self.idle + 1 };
        if self.idle > 3 {
            return Err(Error("the stream ends early or is corrupt"));
        }
        if self.phase3_mask == full {
            let mut m = u32::MAX;
            for j in 0..COUNT {
                m = m.min(self.left[j]);
            }
            self.min_left = m;
        }
        Ok(())
    }

    /// Exact general step for a single lane `j` (handles phases 0/1/2 and
    /// fragment termination when `left == 0`).
    fn step_lane_general(&mut self, t: &Tables, j: usize) {
        let bit = 1u16 << j;
        let phase = self.phase[j];
        if phase != 3 {
            if self.latch_mask & bit == 0 {
                return;
            }
            let b = self.latch[j];
            self.latch_mask &= !bit;
            self.need_mask |= bit;
            match phase {
                0 => {
                    let group = self.width[j] - (b >> 6);
                    self.model[j] = group * 16 + (b & 15);
                    self.flags[j] = (if b & 0x10 != 0 { FLAG_RESET } else { 0 })
                        | (if b & 0x20 != 0 { FLAG_LONG } else { 0 });
                    self.left[j] = 0;
                    self.phase[j] = 1;
                }
                1 if self.flags[j] & FLAG_LONG != 0 => {
                    self.left[j] = b.into();
                    self.phase[j] = 2;
                }
                1 => {
                    self.left[j] = u32::from(b) + 1;
                    self.phase[j] = 3;
                    self.phase3_mask |= bit;
                }
                _ => {
                    self.left[j] = (u32::from(b) << 8 | self.left[j]) + 257;
                    self.phase[j] = 3;
                    self.phase3_mask |= bit;
                }
            }
            return;
        }
        let mut x = self.x[j];
        if x < LOW && (self.latch_mask & bit != 0) {
            self.latch_mask &= !bit;
            self.left[j] = self.left[j].wrapping_sub(1);
            x = (x << 8) | u32::from(self.latch[j]);
        }
        if self.left[j] != 0 && (self.latch_mask & bit == 0) {
            self.need_mask |= bit;
        } else {
            self.need_mask &= !bit;
        }
        if x > LOW {
            let (sym, next_x) = decode_symbol(t, self.model[j], x);
            self.x[j] = next_x;
            self.out[j] = sym;
            self.out_mask |= bit;
        } else if self.left[j] != 0 {
            self.x[j] = x;
        } else {
            self.phase[j] = 0;
            self.phase3_mask &= !bit;
            if self.latch_mask & bit == 0 {
                self.need_mask |= bit;
            } else {
                self.need_mask &= !bit;
            }
            if self.flags[j] & FLAG_RESET != 0 {
                self.x[j] = 0;
            }
        }
    }
}

/// Callback-based `lanes()` helper used by the test suite's stream encoder to
/// record the exact byte-fetch schedule per lane.
#[cfg(test)]
pub(super) fn lanes_with_fetch(
    t: &Tables,
    widths: &[u8],
    per: usize,
    blocks: usize,
    mut fetch: impl FnMut(usize) -> Option<u8>,
    records: &mut [u8],
) -> Result<(), Error> {
    let mut dec = LaneDecoder::new(widths, per);
    let count = dec.count;
    let stride = count * per;
    let mut pos = 0usize;
    let mut at = 0usize;
    while pos < blocks * per {
        let (mut taken, mut moved) = (0usize, false);
        for j in 0..count {
            let bit = 1u16 << j;
            let before = taken;
            if dec.stalled_mask & bit == 0 {
                dec.step_lane_general(t, j);
            }
            let waiting = (dec.out_mask & bit != 0) && (dec.done_mask & bit != 0);
            if (dec.need_mask & bit != 0) && !waiting && taken < ROUND_BYTES {
                if let Some(b) = fetch(j) {
                    dec.latch[j] = b;
                    dec.latch_mask |= bit;
                    taken += 1;
                }
            }
            let stalled = ((dec.need_mask & bit != 0) && before >= ROUND_BYTES) || waiting;
            if stalled {
                dec.stalled_mask |= bit;
            } else {
                dec.stalled_mask &= !bit;
                if dec.out_mask & bit != 0 {
                    records[at + j * per] = dec.out[j];
                    dec.out_mask &= !bit;
                    dec.done_mask |= bit;
                    moved = true;
                }
            }
        }
        if dec.done_mask == dec.full {
            pos += 1;
            at += if pos.is_multiple_of(per) {
                stride - per + 1
            } else {
                1
            };
            dec.done_mask = 0;
            moved = true;
        }
        dec.idle = if taken > 0 || moved { 0 } else { dec.idle + 1 };
        if dec.idle > 3 {
            return Err(Error("the stream ends early or is corrupt"));
        }
    }
    Ok(())
}
