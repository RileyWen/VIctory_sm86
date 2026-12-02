//! Interleaved 12/16-lane rANS entropy decoder (Opt B1 + Opt B2).
//!
//! - **Opt B1**: Structure-of-Arrays (SoA) lane state + `u16` bitmasks with a
//!   zero-allocation chunked interface (`LaneDecoder::decode_chunk`) so callers
//!   decode 256 blocks into an 8 KiB L1-resident stack buffer instead of
//!   allocating an entire `blocks * stride` heap buffer.
//! - **Opt B2**: Monomorphized `<COUNT, PER>` pure AVX2 + BMI1 + BMI2 + POPCNT
//!   register-resident, loop-free 8-wide (+ 4-wide tail for `COUNT == 12`) rANS
//!   decoder:
//!   - All lanes' rANS state (`vx`), remaining byte counts (`vleft`), latched
//!     bytes (`vlatch`), pending outputs (`vout`), and in-progress row buffer
//!     (`vrow_buf`) stay live in YMM/XMM registers across the entire steady-state
//!     loop.
//!   - Pre-transposed per-group thresholds (`lane_thresh`) compute 8 lanes'
//!     buckets in parallel via a 3-deep `vpcmpgtw` + `vpaddw` reduction tree.
//!   - Two L1-resident `vpgatherdd`s (`sf_flat`, `recip32_flat`) + 2×
//!     `vpmuludq` + 5-cycle `vpmullw` (`vq * vfreq < 65536`) decode `(sym, next_x)`
//!     in pure AVX2 registers.
//!   - BMI2 `_pdep_u32` + 4 KiB `EXPAND_TABLE` (`vpshufb` + `vpblendvb`) scatter
//!     up to 8 input bytes into `vlatch` AND accumulate partial-row emits into
//!     `vrow_buf` with zero loops and zero store-forwarding stalls.
//!   - Completed rows flush as 1–2 contiguous SIMD stores (`punpcklbw`/`hbw`
//!     interleave for `PER == 2`).

use super::tables::Tables;
use super::{BUCKETS, Error, LOW, ROUND_BYTES};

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

const SYM_BASE: [u32; 9] = [0, 1, 2, 4, 8, 16, 32, 64, 128];

/// Completely branchless rANS payload symbol decode `(sym, next_x)` unifying
/// all 9 buckets (`0..=8`) through one 16-byte `BucketEntry` load.
#[inline(always)]
pub(super) fn decode_symbol(t: &Tables, model: u8, x: u32) -> (u8, u32) {
    let m = usize::from(model) & 127;
    let slot = x & 0xffff;
    let b = bucket_of(t, model, slot);
    // SAFETY: `m < MODELS` (128) and `bucket_of` always returns `0..BUCKETS` (0..9).
    unsafe {
        let e = *t.entries.get_unchecked(m).get_unchecked(b);
        let offset = slot.wrapping_sub(e.start);
        let q = ((u64::from(offset) * e.recip) >> 32) as u32;
        let sym = (*SYM_BASE.get_unchecked(b) + q) as u8;
        let rem = offset.wrapping_sub(q.wrapping_mul(e.freq));
        (sym, (x >> 16).wrapping_mul(e.freq).wrapping_add(rem))
    }
}

/// 16-byte aligned lookup entry for loop-free 8-bit bitmask scatter/blend:
/// - low 8 bytes (`shuf`): `vpshufb` indices placing consecutive input bytes
///   `0, 1, ...` at each set bit position (`0x80` at clear positions).
/// - high 8 bytes (`mask`): `0xff` at each set bit position, `0x00` elsewhere.
/// Total size: `256 * 16 = 4 KiB`, L1-resident.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct ExpandEntry {
    shuf: [u8; 8],
    mask: [u8; 8],
}

#[cfg(target_arch = "x86_64")]
const fn make_expand_table() -> [ExpandEntry; 256] {
    let mut out = [ExpandEntry {
        shuf: [0x80; 8],
        mask: [0; 8],
    }; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut shuf = [0x80u8; 8];
        let mut mask = [0u8; 8];
        let mut idx = 0u8;
        let mut bit = 0usize;
        while bit < 8 {
            if (m >> bit) & 1 != 0 {
                shuf[bit] = idx;
                mask[bit] = 0xff;
                idx += 1;
            }
            bit += 1;
        }
        out[m] = ExpandEntry { shuf, mask };
        m += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
static EXPAND_TABLE: [ExpandEntry; 256] = make_expand_table();

/// Transposed per-group thresholds (`[group 0..2][bucket_thresh 0..8][lane 0..8]`),
/// 16-byte aligned so `_mm_load_si128` loads all 8 lanes' k-th threshold in 1 op.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct GroupThresholds([[[i16; 8]; 8]; 2]);

impl Default for GroupThresholds {
    fn default() -> Self {
        Self([[[0i16; 8]; 8]; 2])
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
    /// Cached `model[j] * BUCKETS` (`0..1152`) for AVX2 `vpgatherdd`.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    lane_model_x9: [i32; 16],
    /// Transposed per-group threshold table refreshed only on fragment headers.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    lane_thresh: GroupThresholds,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    models_dirty: bool,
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
            lane_model_x9: [0; 16],
            lane_thresh: GroupThresholds::default(),
            models_dirty: true,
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

    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn sync_simd_models(&mut self, t: &Tables) {
        for j in 0..16 {
            let m = usize::from(self.model[j]) & 127;
            self.lane_model_x9[j] = (m * BUCKETS) as i32;
            let th = &t.thresh_i16[m].0;
            let g = j >> 3;
            let lane = j & 7;
            for k in 0..8 {
                self.lane_thresh.0[g][k][lane] = th[k];
            }
        }
        self.models_dirty = false;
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
            // SAFETY: caller verified `avx2 + bmi1 + bmi2 + popcnt` support.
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

    /// Pure register-resident AVX2 + BMI1 + BMI2 + POPCNT rANS loop.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
    unsafe fn decode_chunk_hw<const COUNT: usize, const PER: usize>(
        &mut self,
        t: &Tables,
        src: &[u8],
        src_pos: &mut usize,
        blocks: usize,
        records: &mut [u8],
    ) -> Result<(), Error> {
        use std::arch::x86_64::*;

        let full: u16 = ((1u32 << COUNT) - 1) as u16;
        let stride = COUNT * PER;
        let target_rows = blocks * PER;
        debug_assert!(records.len() >= blocks * stride);

        let mut row = 0usize;
        let mut at = 0usize;
        let src_len = src.len();
        let src_base = src.as_ptr();
        let rec_base = records.as_mut_ptr();
        let sf_ptr: *const i32 = t.sf_flat.as_ptr().cast();
        let recip_ptr: *const i32 = t.recip32_flat.as_ptr().cast();

        /// 8-wide AVX2 lane step (`lanes 0..8`, and `lanes 8..16` for `COUNT == 16`).
        #[target_feature(enable = "avx2")]
        #[inline]
        #[allow(clippy::too_many_arguments)]
        unsafe fn step_group8_avx2(
            vx: __m256i,
            vleft: __m256i,
            vlatch_lo8: __m128i,
            active8: u8,
            latch8: u8,
            thresh_ptr: *const __m128i,
            vmodel_x9: __m256i,
            sf_ptr: *const i32,
            recip_ptr: *const i32,
        ) -> (__m256i, __m256i, __m128i, u8, u8) {
            unsafe {
                let vzero = _mm256_setzero_si256();
                let vneg1 = _mm256_set1_epi32(-1);
                let vffff = _mm256_set1_epi32(0xffff);
                let vsign = _mm256_set1_epi32(i32::MIN);
                let vlow_biased = _mm256_set1_epi32((LOW ^ 0x8000_0000) as i32);
                let v8000_16 = _mm_set1_epi16(i16::MIN);
                let vmask_bits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
                let v_sym_base = _mm256_broadcastsi128_si256(_mm_setr_epi8(
                    0, 1, 2, 4, 8, 16, 32, 64, -128, 0, 0, 0, 0, 0, 0, 0,
                ));
                let vpack_dw = _mm_setr_epi8(
                    0, 4, 8, 12, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
                    -128,
                );

                // 1. Consume latched byte where `active && latch && x < LOW`.
                let vact_latch = _mm256_cmpeq_epi32(
                    _mm256_and_si256(_mm256_set1_epi32(i32::from(active8 & latch8)), vmask_bits),
                    vmask_bits,
                );
                let vlt_low = _mm256_cmpeq_epi32(_mm256_srli_epi32(vx, 24), vzero);
                let vconsume = _mm256_and_si256(vact_latch, vlt_low);
                let consume_bits = _mm256_movemask_ps(_mm256_castsi256_ps(vconsume)) as u8;
                let vleft_next = _mm256_add_epi32(vleft, vconsume);
                let vlatch32 = _mm256_cvtepu8_epi32(vlatch_lo8);
                let vx_shifted = _mm256_or_si256(_mm256_slli_epi32(vx, 8), vlatch32);
                let vx_after = _mm256_blendv_epi8(vx, vx_shifted, vconsume);

                // 2. Decode symbol where `active && x > LOW`.
                let vactive = _mm256_cmpeq_epi32(
                    _mm256_and_si256(_mm256_set1_epi32(i32::from(active8)), vmask_bits),
                    vmask_bits,
                );
                let vgt_low = _mm256_cmpgt_epi32(_mm256_xor_si256(vx_after, vsign), vlow_biased);
                let vdecode = _mm256_and_si256(vactive, vgt_low);
                let decode_bits = _mm256_movemask_ps(_mm256_castsi256_ps(vdecode)) as u8;

                // 3. 8-wide branchless bucket lookup via 3-deep reduction tree.
                let vslot32 = _mm256_and_si256(vx_after, vffff);
                let vslot16 = _mm_packus_epi32(
                    _mm256_castsi256_si128(vslot32),
                    _mm256_extracti128_si256(vslot32, 1),
                );
                let vslot16_s = _mm_xor_si128(vslot16, v8000_16);
                let c0 = _mm_cmpgt_epi16(vslot16_s, _mm_load_si128(thresh_ptr));
                let c1 = _mm_cmpgt_epi16(vslot16_s, _mm_load_si128(thresh_ptr.add(1)));
                let c2 = _mm_cmpgt_epi16(vslot16_s, _mm_load_si128(thresh_ptr.add(2)));
                let c3 = _mm_cmpgt_epi16(vslot16_s, _mm_load_si128(thresh_ptr.add(3)));
                let c4 = _mm_cmpgt_epi16(vslot16_s, _mm_load_si128(thresh_ptr.add(4)));
                let c5 = _mm_cmpgt_epi16(vslot16_s, _mm_load_si128(thresh_ptr.add(5)));
                let c6 = _mm_cmpgt_epi16(vslot16_s, _mm_load_si128(thresh_ptr.add(6)));
                let c7 = _mm_cmpgt_epi16(vslot16_s, _mm_load_si128(thresh_ptr.add(7)));
                let s01 = _mm_add_epi16(c0, c1);
                let s23 = _mm_add_epi16(c2, c3);
                let s45 = _mm_add_epi16(c4, c5);
                let s67 = _mm_add_epi16(c6, c7);
                let s03 = _mm_add_epi16(s01, s23);
                let s47 = _mm_add_epi16(s45, s67);
                let vb16 = _mm_sub_epi16(_mm_setzero_si128(), _mm_add_epi16(s03, s47));
                let vb32 = _mm256_cvtepu16_epi32(vb16);

                // 4. Gather packed `(freq << 16) | start` and `recip32`.
                let vidx = _mm256_add_epi32(vmodel_x9, vb32);
                let vsf = _mm256_i32gather_epi32::<4>(sf_ptr, vidx);
                let vrecip = _mm256_i32gather_epi32::<4>(recip_ptr, vidx);
                let vstart = _mm256_and_si256(vsf, vffff);
                let vfreq = _mm256_srli_epi32(vsf, 16);

                // 5. Branchless quotient, symbol, and next rANS state.
                // `vq * vfreq <= offset < 65536` with upper 16 bits of both zero,
                // so 5-cycle `vpmullw` is exact and 2x faster than `vpmulld`.
                let voffset = _mm256_sub_epi32(vslot32, vstart);
                let q_even = _mm256_srli_epi64(_mm256_mul_epu32(voffset, vrecip), 32);
                let prod_odd = _mm256_mul_epu32(
                    _mm256_srli_epi64(voffset, 32),
                    _mm256_srli_epi64(vrecip, 32),
                );
                let vq_mul = _mm256_blend_epi32::<0b1010_1010>(q_even, prod_odd);
                let vfreq1 = _mm256_cmpeq_epi32(vrecip, vneg1);
                let vq = _mm256_blendv_epi8(vq_mul, voffset, vfreq1);

                let vbase = _mm256_shuffle_epi8(v_sym_base, vb32);
                let vsym32 = _mm256_add_epi32(vbase, vq);
                let s_lo = _mm_shuffle_epi8(_mm256_castsi256_si128(vsym32), vpack_dw);
                let s_hi = _mm_shuffle_epi8(_mm256_extracti128_si256(vsym32, 1), vpack_dw);
                let sym8 = _mm_unpacklo_epi32(s_lo, s_hi);

                let vrem = _mm256_sub_epi32(voffset, _mm256_mullo_epi16(vq, vfreq));
                let vx_hi = _mm256_srli_epi32(vx_after, 16);
                let vx_decoded = _mm256_add_epi32(_mm256_mullo_epi32(vx_hi, vfreq), vrem);
                let vx_final = _mm256_blendv_epi8(vx_after, vx_decoded, vdecode);

                (vx_final, vleft_next, sym8, consume_bits, decode_bits)
            }
        }

        /// 4-wide 128-bit AVX2 lane step for `lanes 8..12` when `COUNT == 12`
        /// (half the gather uops and zero 128-bit lane crossings).
        #[target_feature(enable = "avx2")]
        #[inline]
        #[allow(clippy::too_many_arguments)]
        unsafe fn step_group4_avx2(
            vx: __m128i,
            vleft: __m128i,
            vlatch_lo4: __m128i,
            active4: u8,
            latch4: u8,
            thresh_ptr: *const __m128i,
            vmodel_x9: __m128i,
            sf_ptr: *const i32,
            recip_ptr: *const i32,
        ) -> (__m128i, __m128i, __m128i, u8, u8) {
            unsafe {
                let vzero = _mm_setzero_si128();
                let vneg1 = _mm_set1_epi32(-1);
                let vffff = _mm_set1_epi32(0xffff);
                let vsign = _mm_set1_epi32(i32::MIN);
                let vlow_biased = _mm_set1_epi32((LOW ^ 0x8000_0000) as i32);
                let v8000_16 = _mm_set1_epi16(i16::MIN);
                let vmask_bits = _mm_setr_epi32(1, 2, 4, 8);
                let v_sym_base =
                    _mm_setr_epi8(0, 1, 2, 4, 8, 16, 32, 64, -128, 0, 0, 0, 0, 0, 0, 0);
                let vpack_dw = _mm_setr_epi8(
                    0, 4, 8, 12, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
                    -128,
                );

                // 1. Consume latched byte where `active && latch && x < LOW`.
                let vact_latch = _mm_cmpeq_epi32(
                    _mm_and_si128(_mm_set1_epi32(i32::from(active4 & latch4)), vmask_bits),
                    vmask_bits,
                );
                let vlt_low = _mm_cmpeq_epi32(_mm_srli_epi32(vx, 24), vzero);
                let vconsume = _mm_and_si128(vact_latch, vlt_low);
                let consume_bits = _mm_movemask_ps(_mm_castsi128_ps(vconsume)) as u8;
                let vleft_next = _mm_add_epi32(vleft, vconsume);
                let vlatch32 = _mm_cvtepu8_epi32(vlatch_lo4);
                let vx_shifted = _mm_or_si128(_mm_slli_epi32(vx, 8), vlatch32);
                let vx_after = _mm_blendv_epi8(vx, vx_shifted, vconsume);

                // 2. Decode symbol where `active && x > LOW`.
                let vactive = _mm_cmpeq_epi32(
                    _mm_and_si128(_mm_set1_epi32(i32::from(active4)), vmask_bits),
                    vmask_bits,
                );
                let vgt_low = _mm_cmpgt_epi32(_mm_xor_si128(vx_after, vsign), vlow_biased);
                let vdecode = _mm_and_si128(vactive, vgt_low);
                let decode_bits = _mm_movemask_ps(_mm_castsi128_ps(vdecode)) as u8;

                // 3. 4-wide branchless bucket lookup via 3-deep reduction tree.
                let vslot32 = _mm_and_si128(vx_after, vffff);
                let vslot16 = _mm_packus_epi32(vslot32, vzero);
                let vslot16_s = _mm_xor_si128(vslot16, v8000_16);
                let c0 = _mm_cmpgt_epi16(vslot16_s, _mm_load_si128(thresh_ptr));
                let c1 = _mm_cmpgt_epi16(vslot16_s, _mm_load_si128(thresh_ptr.add(1)));
                let c2 = _mm_cmpgt_epi16(vslot16_s, _mm_load_si128(thresh_ptr.add(2)));
                let c3 = _mm_cmpgt_epi16(vslot16_s, _mm_load_si128(thresh_ptr.add(3)));
                let c4 = _mm_cmpgt_epi16(vslot16_s, _mm_load_si128(thresh_ptr.add(4)));
                let c5 = _mm_cmpgt_epi16(vslot16_s, _mm_load_si128(thresh_ptr.add(5)));
                let c6 = _mm_cmpgt_epi16(vslot16_s, _mm_load_si128(thresh_ptr.add(6)));
                let c7 = _mm_cmpgt_epi16(vslot16_s, _mm_load_si128(thresh_ptr.add(7)));
                let s01 = _mm_add_epi16(c0, c1);
                let s23 = _mm_add_epi16(c2, c3);
                let s45 = _mm_add_epi16(c4, c5);
                let s67 = _mm_add_epi16(c6, c7);
                let vb16 = _mm_sub_epi16(
                    vzero,
                    _mm_add_epi16(_mm_add_epi16(s01, s23), _mm_add_epi16(s45, s67)),
                );
                let vb32 = _mm_cvtepu16_epi32(vb16);

                // 4. 4-lane gather packed `(freq << 16) | start` and `recip32`.
                let vidx = _mm_add_epi32(vmodel_x9, vb32);
                let vsf = _mm_i32gather_epi32::<4>(sf_ptr, vidx);
                let vrecip = _mm_i32gather_epi32::<4>(recip_ptr, vidx);
                let vstart = _mm_and_si128(vsf, vffff);
                let vfreq = _mm_srli_epi32(vsf, 16);

                // 5. Branchless quotient, symbol, and next rANS state.
                let voffset = _mm_sub_epi32(vslot32, vstart);
                let q_even = _mm_srli_epi64(_mm_mul_epu32(voffset, vrecip), 32);
                let prod_odd = _mm_mul_epu32(
                    _mm_srli_epi64(voffset, 32),
                    _mm_srli_epi64(vrecip, 32),
                );
                let vq_mul = _mm_blend_epi32::<0b1010>(q_even, prod_odd);
                let vfreq1 = _mm_cmpeq_epi32(vrecip, vneg1);
                let vq = _mm_blendv_epi8(vq_mul, voffset, vfreq1);

                let vbase = _mm_shuffle_epi8(v_sym_base, vb32);
                let vsym32 = _mm_add_epi32(vbase, vq);
                let sym4 = _mm_shuffle_epi8(vsym32, vpack_dw);

                let vrem = _mm_sub_epi32(voffset, _mm_mullo_epi16(vq, vfreq));
                let vx_hi = _mm_srli_epi32(vx_after, 16);
                let vx_decoded = _mm_add_epi32(_mm_mullo_epi32(vx_hi, vfreq), vrem);
                let vx_final = _mm_blendv_epi8(vx_after, vx_decoded, vdecode);

                (vx_final, vleft_next, sym4, consume_bits, decode_bits)
            }
        }

        while row < target_rows {
            if self.phase3_mask == full
                && self.min_left > 1
                && *src_pos + ROUND_BYTES <= src_len
            {
                if self.models_dirty {
                    self.sync_simd_models(t);
                }

                // Load lane state into registers for the duration of the fast burst.
                let mut vx0 = unsafe { _mm256_loadu_si256(self.x.as_ptr().cast()) };
                let mut vx1_8 = unsafe { _mm256_loadu_si256(self.x.as_ptr().add(8).cast()) };
                let mut vx1_4 = unsafe { _mm_loadu_si128(self.x.as_ptr().add(8).cast()) };
                let mut vleft0 = unsafe { _mm256_loadu_si256(self.left.as_ptr().cast()) };
                let mut vleft1_8 = unsafe { _mm256_loadu_si256(self.left.as_ptr().add(8).cast()) };
                let mut vleft1_4 = unsafe { _mm_loadu_si128(self.left.as_ptr().add(8).cast()) };
                let mut vlatch = unsafe { _mm_loadu_si128(self.latch.as_ptr().cast()) };
                let mut vout = unsafe { _mm_loadu_si128(self.out.as_ptr().cast()) };
                let vmodel_x9_0 = unsafe { _mm256_loadu_si256(self.lane_model_x9.as_ptr().cast()) };
                let vmodel_x9_1_8 =
                    unsafe { _mm256_loadu_si256(self.lane_model_x9.as_ptr().add(8).cast()) };
                let vmodel_x9_1_4 =
                    unsafe { _mm_loadu_si128(self.lane_model_x9.as_ptr().add(8).cast()) };
                let thresh0: *const __m128i = self.lane_thresh.0[0].as_ptr().cast();
                let thresh1: *const __m128i = self.lane_thresh.0[1].as_ptr().cast();

                let mut latch_mask = self.latch_mask;
                let mut out_mask = self.out_mask;
                let mut need_mask = self.need_mask;
                let mut done_mask = self.done_mask;
                let mut stalled_mask = self.stalled_mask;
                let mut min_left = self.min_left;
                let mut idle = self.idle;
                let mut pos = *src_pos;

                // Seed `vrow_buf` with any lanes already emitted into the current row.
                let mut vrow_buf = _mm_setzero_si128();
                if done_mask != 0 {
                    let mut tmp = [0u8; 16];
                    let mut dm = done_mask;
                    while dm != 0 {
                        let j = dm.trailing_zeros() as usize;
                        dm &= dm - 1;
                        unsafe {
                            *tmp.get_unchecked_mut(j) = *rec_base.add(at + j * PER);
                        }
                    }
                    vrow_buf = unsafe { _mm_loadu_si128(tmp.as_ptr().cast()) };
                }
                let mut vrow0 = _mm_setzero_si128();
                let mut row0_pending = false;
                let mut err = false;

                while row < target_rows && pos + ROUND_BYTES <= src_len {
                    if min_left <= 1 {
                        let m4 = if COUNT == 12 {
                            let lo = _mm256_castsi256_si128(vleft0);
                            let hi = _mm256_extracti128_si256(vleft0, 1);
                            _mm_min_epu32(_mm_min_epu32(lo, hi), vleft1_4)
                        } else {
                            let vmin = _mm256_min_epu32(vleft0, vleft1_8);
                            _mm_min_epu32(
                                _mm256_castsi256_si128(vmin),
                                _mm256_extracti128_si256(vmin, 1),
                            )
                        };
                        let m2 = _mm_min_epu32(m4, _mm_srli_si128::<8>(m4));
                        let m1 = _mm_min_epu32(m2, _mm_srli_si128::<4>(m2));
                        min_left = _mm_cvtsi128_si32(m1) as u32;
                        if min_left <= 1 {
                            break;
                        }
                    }

                    let active = !stalled_mask & full;
                    let (nx0, nl0, sym0, c0, d0) = unsafe {
                        step_group8_avx2(
                            vx0,
                            vleft0,
                            vlatch,
                            (active & 0xff) as u8,
                            (latch_mask & 0xff) as u8,
                            thresh0,
                            vmodel_x9_0,
                            sf_ptr,
                            recip_ptr,
                        )
                    };
                    vx0 = nx0;
                    vleft0 = nl0;

                    let (sym1, c1, d1) = if COUNT == 12 {
                        let (nx1, nl1, s1, c1, d1) = unsafe {
                            step_group4_avx2(
                                vx1_4,
                                vleft1_4,
                                _mm_srli_si128::<8>(vlatch),
                                (active >> 8) as u8,
                                (latch_mask >> 8) as u8,
                                thresh1,
                                vmodel_x9_1_4,
                                sf_ptr,
                                recip_ptr,
                            )
                        };
                        vx1_4 = nx1;
                        vleft1_4 = nl1;
                        (s1, c1, d1)
                    } else {
                        let (nx1, nl1, s1, c1, d1) = unsafe {
                            step_group8_avx2(
                                vx1_8,
                                vleft1_8,
                                _mm_srli_si128::<8>(vlatch),
                                (active >> 8) as u8,
                                (latch_mask >> 8) as u8,
                                thresh1,
                                vmodel_x9_1_8,
                                sf_ptr,
                                recip_ptr,
                            )
                        };
                        vx1_8 = nx1;
                        vleft1_8 = nl1;
                        (s1, c1, d1)
                    };

                    let consumed = u16::from(c0) | (u16::from(c1) << 8);
                    let decoded = u16::from(d0) | (u16::from(d1) << 8);
                    latch_mask &= !consumed;
                    out_mask |= decoded;
                    need_mask = (need_mask & !active) | (!latch_mask & active);
                    min_left -= 1;

                    let vsym16 = _mm_unpacklo_epi64(sym0, sym1);
                    let vdec_mask16 = unsafe {
                        let e0 = _mm_load_si128(
                            EXPAND_TABLE.as_ptr().add(usize::from(d0)).cast(),
                        );
                        let e1 = _mm_load_si128(
                            EXPAND_TABLE.as_ptr().add(usize::from(d1)).cast(),
                        );
                        _mm_unpackhi_epi64(e0, e1)
                    };
                    vout = _mm_blendv_epi8(vout, vsym16, vdec_mask16);

                    // Loop-free BMI2 + `vpshufb` byte fetch & stall calculation.
                    let waiting = out_mask & done_mask;
                    let want = need_mask & !waiting;
                    let taken = want.count_ones() as usize;
                    let (fed, stall_extra, step_bytes) = if taken <= ROUND_BYTES {
                        (want, 0u16, taken)
                    } else {
                        let f = _pdep_u32(0x00ff, u32::from(want)) as u16;
                        let after_8 = (!((1u32 << (16 - f.leading_zeros())) - 1)) as u16 & full;
                        (f, need_mask & after_8, ROUND_BYTES)
                    };
                    if step_bytes != 0 {
                        unsafe {
                            let vsrc = _mm_loadl_epi64(src_base.add(pos).cast());
                            let f_lo = usize::from(fed & 0xff);
                            let f_hi = usize::from(fed >> 8);
                            let c_lo = (f_lo as u32).count_ones() as i8;
                            let e_lo = _mm_load_si128(EXPAND_TABLE.as_ptr().add(f_lo).cast());
                            let e_hi = _mm_load_si128(EXPAND_TABLE.as_ptr().add(f_hi).cast());
                            let shuf_hi = _mm_add_epi8(e_hi, _mm_set1_epi8(c_lo));
                            let bytes_lo = _mm_shuffle_epi8(vsrc, e_lo);
                            let bytes_hi = _mm_shuffle_epi8(vsrc, shuf_hi);
                            let vnew_latch = _mm_unpacklo_epi64(bytes_lo, bytes_hi);
                            let vmask16 = _mm_unpackhi_epi64(e_lo, e_hi);
                            vlatch = _mm_blendv_epi8(vlatch, vnew_latch, vmask16);
                        }
                        pos += step_bytes;
                        latch_mask |= fed;
                    }
                    stalled_mask = waiting | stall_extra;

                    // Loop-free SIMD row accumulation: blend ready symbols into
                    // `vrow_buf`, and only touch `records` when a full row completes!
                    let emit = out_mask & !stalled_mask;
                    let vemit_mask16 = unsafe {
                        let e0 = _mm_load_si128(
                            EXPAND_TABLE.as_ptr().add(usize::from(emit & 0xff)).cast(),
                        );
                        let e1 = _mm_load_si128(
                            EXPAND_TABLE.as_ptr().add(usize::from(emit >> 8)).cast(),
                        );
                        _mm_unpackhi_epi64(e0, e1)
                    };
                    vrow_buf = _mm_blendv_epi8(vrow_buf, vout, vemit_mask16);
                    out_mask &= !emit;
                    done_mask |= emit;

                    if done_mask == full {
                        if PER == 1 {
                            unsafe {
                                let dst = rec_base.add(at);
                                _mm_storel_epi64(dst.cast(), vrow_buf);
                                dst.add(8)
                                    .cast::<u32>()
                                    .write_unaligned(_mm_extract_epi32::<2>(vrow_buf) as u32);
                            }
                            row += 1;
                            at += stride;
                        } else if (row & 1) == 0 {
                            vrow0 = vrow_buf;
                            row0_pending = true;
                            row += 1;
                            at += 1;
                        } else if row0_pending {
                            unsafe {
                                let dst = rec_base.add(at - 1);
                                let inter0 = _mm_unpacklo_epi8(vrow0, vrow_buf);
                                let inter1 = _mm_unpackhi_epi8(vrow0, vrow_buf);
                                _mm_storeu_si128(dst.cast(), inter0);
                                if COUNT == 16 {
                                    _mm_storeu_si128(dst.add(16).cast(), inter1);
                                } else {
                                    _mm_storel_epi64(dst.add(16).cast(), inter1);
                                }
                            }
                            row0_pending = false;
                            row += 1;
                            at += stride - 1;
                        } else {
                            let mut tmp = [0u8; 16];
                            unsafe {
                                _mm_storeu_si128(tmp.as_mut_ptr().cast(), vrow_buf);
                                let dst = rec_base.add(at);
                                for j in 0..COUNT {
                                    *dst.add(j * 2) = *tmp.get_unchecked(j);
                                }
                            }
                            row += 1;
                            at += stride - 1;
                        }
                        done_mask = 0;
                        idle = 0;
                    } else {
                        idle = if step_bytes > 0 || emit != 0 {
                            0
                        } else {
                            idle + 1
                        };
                        if idle > 3 {
                            err = true;
                            break;
                        }
                    }
                }

                // Spill register-resident state and any partial row back to memory.
                if PER == 2 && row0_pending {
                    let mut tmp0 = [0u8; 16];
                    unsafe {
                        _mm_storeu_si128(tmp0.as_mut_ptr().cast(), vrow0);
                        let dst = rec_base.add(at - 1);
                        for j in 0..COUNT {
                            *dst.add(j * 2) = *tmp0.get_unchecked(j);
                        }
                    }
                }
                if done_mask != 0 {
                    let mut tmp = [0u8; 16];
                    unsafe {
                        _mm_storeu_si128(tmp.as_mut_ptr().cast(), vrow_buf);
                        let mut dm = done_mask;
                        while dm != 0 {
                            let j = dm.trailing_zeros() as usize;
                            dm &= dm - 1;
                            *rec_base.add(at + j * PER) = *tmp.get_unchecked(j);
                        }
                    }
                }
                unsafe {
                    _mm256_storeu_si256(self.x.as_mut_ptr().cast(), vx0);
                    _mm256_storeu_si256(self.left.as_mut_ptr().cast(), vleft0);
                    if COUNT == 12 {
                        _mm_storeu_si128(self.x.as_mut_ptr().add(8).cast(), vx1_4);
                        _mm_storeu_si128(self.left.as_mut_ptr().add(8).cast(), vleft1_4);
                    } else {
                        _mm256_storeu_si256(self.x.as_mut_ptr().add(8).cast(), vx1_8);
                        _mm256_storeu_si256(self.left.as_mut_ptr().add(8).cast(), vleft1_8);
                    }
                    _mm_storeu_si128(self.latch.as_mut_ptr().cast(), vlatch);
                    _mm_storeu_si128(self.out.as_mut_ptr().cast(), vout);
                }
                self.latch_mask = latch_mask;
                self.out_mask = out_mask;
                self.need_mask = need_mask;
                self.done_mask = done_mask;
                self.stalled_mask = stalled_mask;
                self.min_left = min_left;
                self.idle = idle;
                *src_pos = pos;
                if err {
                    return Err(Error("the stream ends early or is corrupt"));
                }
                if row >= target_rows {
                    break;
                }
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
                    self.models_dirty = true;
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
