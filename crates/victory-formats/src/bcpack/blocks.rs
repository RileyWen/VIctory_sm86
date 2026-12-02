//! Stage 2 block reconstruction and bit-packing for BC1, BC3, BC4, BC5, BC6H
//! and BC7 (Opt B3).
//!
//! Operates on L1-resident 256-block record chunks emitted by [`super::lanes`]
//! using:
//! - thread-local reusable history ring buffers (zero per-call heap
//!   allocations) written directly in place (zero per-block stack struct zeroing
//!   and copying),
//! - compile-time static lookup tables (`SPREAD4`, `SPREAD8`, `NIBBLES_ODD_U16`,
//!   `NIBBLES_EVEN_U16`, pre-unpacked `rank*_quads`/`rank*_pairs`),
//! - AVX2/SSSE3 SIMD index addition and `pmaddubsw`/`pmaddwd` bit-packing for
//!   BC1, BC3, BC4, BC5 and BC7 (including a register-resident BC7 Mode 6 fast
//!   path), with scalar fallbacks for non-AVX2 targets.

use std::cell::RefCell;

use super::tables::{Bc6Ep, Bc6Ix, Bc7Ep, Bc7Ix, Plain, Tables};
use super::{Error, HISTORY};

// Compile-time static lookup tables.

const fn make_spread4() -> [u8; 16] {
    let mut out = [0u8; 16];
    let mut v = 0usize;
    while v < 16 {
        let mut acc = 0u8;
        let mut k = 0;
        while k < 4 {
            acc |= (((v >> k) & 1) as u8) << (2 * k);
            k += 1;
        }
        out[v] = acc;
        v += 1;
    }
    out
}

const fn make_spread8() -> [u16; 256] {
    let mut out = [0u16; 256];
    let mut v = 0usize;
    while v < 256 {
        let mut acc = 0u16;
        let mut k = 0;
        while k < 8 {
            acc |= (((v >> k) & 1) as u16) << (2 * k);
            k += 1;
        }
        out[v] = acc;
        v += 1;
    }
    out
}

const fn make_nibbles_i16(odd_first: bool) -> [[i16; 2]; 256] {
    let mut out = [[0i16; 2]; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut even_u = 0u8;
        let mut odd_u = 0u8;
        let mut k = 0;
        while k < 4 {
            even_u |= (((b >> (2 * k)) & 1) as u8) << k;
            odd_u |= (((b >> (2 * k + 1)) & 1) as u8) << k;
            k += 1;
        }
        let even = (even_u >> 1) as i16 ^ -((even_u & 1) as i16);
        let odd = (odd_u >> 1) as i16 ^ -((odd_u & 1) as i16);
        out[b] = if odd_first { [odd, even] } else { [even, odd] };
        b += 1;
    }
    out
}

const fn make_nibbles_u16(odd_first: bool) -> [u16; 256] {
    let mut out = [0u16; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut even_u = 0u8;
        let mut odd_u = 0u8;
        let mut k = 0;
        while k < 4 {
            even_u |= (((b >> (2 * k)) & 1) as u8) << k;
            odd_u |= (((b >> (2 * k + 1)) & 1) as u8) << k;
            k += 1;
        }
        let even = ((even_u >> 1) ^ (even_u & 1).wrapping_neg()) as i8 as u8;
        let odd = ((odd_u >> 1) ^ (odd_u & 1).wrapping_neg()) as i8 as u8;
        out[b] = if odd_first {
            u16::from_le_bytes([odd, even])
        } else {
            u16::from_le_bytes([even, odd])
        };
        b += 1;
    }
    out
}

const SPREAD4: [u8; 16] = make_spread4();
const SPREAD8: [u16; 256] = make_spread8();
const NIBBLES_EVEN: [[i16; 2]; 256] = make_nibbles_i16(false);
const NIBBLES_ODD: [[i16; 2]; 256] = make_nibbles_i16(true);
const NIBBLES_EVEN_U16: [u16; 256] = make_nibbles_u16(false);
const NIBBLES_ODD_U16: [u16; 256] = make_nibbles_u16(true);

/// Two 4-bit symbols, the first on the even bits.
#[inline(always)]
fn interleave(a: u8, b: u8) -> u8 {
    SPREAD4[usize::from(a & 15)] | (SPREAD4[usize::from(b & 15)] << 1)
}

/// The record's endpoint and index references.
#[inline(always)]
fn references(s: &[u8], paired: bool) -> (usize, usize) {
    let (d, ix) = if paired {
        (interleave(s[0], s[1]), interleave(s[2], s[3]))
    } else {
        (s[0], s[1])
    };
    let delta = (d >> 1) ^ (d & 1).wrapping_neg();
    (usize::from(ix.wrapping_add(delta)), usize::from(ix))
}

/// Block `i`'s reference `r`: 0 none, else `r` blocks back, before the first
/// block into the dictionary.
#[inline(always)]
fn pick<'a, T>(
    i: usize,
    r: usize,
    history: &'a [T; HISTORY],
    dictionary: &'a [T],
    zero: &'a T,
) -> &'a T {
    if r == 0 {
        zero
    } else if r <= i {
        &history[(i - r) & (HISTORY - 1)]
    } else {
        &dictionary[r - i - 1]
    }
}

/// Zigzag residual (0, -1, 1, -2, ...) modulo 2^bits.
#[inline(always)]
fn zz(v: u8, bits: u32) -> u8 {
    let mask = ((1u32 << bits) - 1) as u8;
    ((v >> 1) ^ (v & 1).wrapping_neg()) & mask
}

/// 2-bit index residuals (scalar fallback): one symbol per 2x2 quad.
#[inline(always)]
fn quads_scalar(rank_quads: &[u32; 256], s: &[u8], ix: &mut [u8]) {
    for q in 0..4 {
        let bytes = rank_quads[usize::from(s[q])].to_le_bytes();
        let base = (q >> 1) * 8 + (q & 1) * 2;
        ix[base] = bytes[0];
        ix[base + 1] = bytes[1];
        ix[base + 4] = bytes[2];
        ix[base + 5] = bytes[3];
    }
}

/// 3-bit index residuals (scalar fallback): one symbol per two pixels in raster order.
#[inline(always)]
fn pairs_scalar(rank_pairs: &[u16; 64], s: &[u8], ix: &mut [u8]) {
    for (k, &sym) in s.iter().enumerate() {
        let bytes = rank_pairs[usize::from(sym & 63)].to_le_bytes();
        ix[2 * k] = bytes[0];
        ix[2 * k + 1] = bytes[1];
    }
}

/// Indices along the endpoint line -> BC1 and BC4 codes.
pub(super) const BC1_CODE: [u32; 4] = [0, 2, 3, 1];
pub(super) const BC4_CODE: [u64; 8] = [0, 2, 3, 4, 5, 6, 7, 1];

#[inline(always)]
fn bc1_color_scalar(ep: &[u8], ix: &[u8], out: &mut [u8]) {
    let c0 = u16::from(ep[0]) << 11 | u16::from(ep[1]) << 5 | u16::from(ep[2]);
    let c1 = u16::from(ep[3]) << 11 | u16::from(ep[4]) << 5 | u16::from(ep[5]);
    let mut bits = 0u32;
    for p in 0..16 {
        bits |= BC1_CODE[usize::from(ix[p] & 3)] << (2 * p);
    }
    let word = u64::from(c0) | (u64::from(c1) << 16) | (u64::from(bits) << 32);
    out[..8].copy_from_slice(&word.to_le_bytes());
}

/// BC4 half (scalar fallback): endpoints are kept 128 below their stored value.
#[inline(always)]
fn bc4_alpha_scalar(e0: u8, e1: u8, ix: &[u8], out: &mut [u8]) {
    let mut bits = 0u64;
    for p in 0..16 {
        bits |= BC4_CODE[usize::from(ix[p] & 7)] << (16 + 3 * p);
    }
    let v = u64::from(e0 ^ 0x80) | (u64::from(e1 ^ 0x80) << 8) | bits;
    out[..8].copy_from_slice(&v.to_le_bytes());
}

// AVX2 / SSSE3 SIMD helpers for BC1 / BC3 / BC4 / BC5 index decode & packing.

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn unpack_quads_simd(rank_quads: &[u32; 256], s: *const u8) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;
    unsafe {
        let q0 = *rank_quads.get_unchecked(usize::from(*s)) as i32;
        let q1 = *rank_quads.get_unchecked(usize::from(*s.add(1))) as i32;
        let q2 = *rank_quads.get_unchecked(usize::from(*s.add(2))) as i32;
        let q3 = *rank_quads.get_unchecked(usize::from(*s.add(3))) as i32;
        let v = _mm_setr_epi32(q0, q1, q2, q3);
        let shuf = _mm_setr_epi8(0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15);
        _mm_shuffle_epi8(v, shuf)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn unpack_pairs_simd(rank_pairs: &[u16; 64], s: *const u8) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;
    unsafe {
        let lo = u64::from(*rank_pairs.get_unchecked(usize::from(*s & 63)))
            | (u64::from(*rank_pairs.get_unchecked(usize::from(*s.add(1) & 63))) << 16)
            | (u64::from(*rank_pairs.get_unchecked(usize::from(*s.add(2) & 63))) << 32)
            | (u64::from(*rank_pairs.get_unchecked(usize::from(*s.add(3) & 63))) << 48);
        let hi = u64::from(*rank_pairs.get_unchecked(usize::from(*s.add(4) & 63)))
            | (u64::from(*rank_pairs.get_unchecked(usize::from(*s.add(5) & 63))) << 16)
            | (u64::from(*rank_pairs.get_unchecked(usize::from(*s.add(6) & 63))) << 32)
            | (u64::from(*rank_pairs.get_unchecked(usize::from(*s.add(7) & 63))) << 48);
        _mm_set_epi64x(hi as i64, lo as i64)
    }
}

/// Packs 16 2-bit BC1 indices (`0..=3` per byte in `vix`) into the 32-bit BC1
/// index word using `pshufb` + `pmaddubsw` + `pmaddwd` (zero loop).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn pack_bc1_indices_simd(vix: std::arch::x86_64::__m128i) -> u32 {
    use std::arch::x86_64::*;
    let lut = _mm_setr_epi8(0, 2, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    let codes = _mm_shuffle_epi8(lut, vix);
    let pairs = _mm_maddubs_epi16(codes, _mm_set1_epi16(0x0401));
    let quads = _mm_madd_epi16(pairs, _mm_set1_epi32(0x0010_0001));
    let pack = _mm_setr_epi8(
        0, 4, 8, 12, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
    );
    _mm_cvtsi128_si32(_mm_shuffle_epi8(quads, pack)) as u32
}

/// Packs 16 3-bit BC4 indices (`0..=7` per byte in `vix`) into bits `16..64` of
/// the 64-bit BC4 block word using `pshufb` + `pmaddubsw` + `pmaddwd` (zero loop).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn pack_bc4_indices_simd(vix: std::arch::x86_64::__m128i) -> u64 {
    use std::arch::x86_64::*;
    let lut = _mm_setr_epi8(0, 2, 3, 4, 5, 6, 7, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    let codes = _mm_shuffle_epi8(lut, vix);
    let v6 = _mm_maddubs_epi16(codes, _mm_set1_epi16(0x0801));
    let v12 = _mm_madd_epi16(v6, _mm_set1_epi32(0x0040_0001));
    let lo = _mm_cvtsi128_si64(v12) as u64;
    let hi = _mm_extract_epi64::<1>(v12) as u64;
    let w0 = (lo & 0xfff) | ((lo >> 20) & 0x00ff_f000);
    let w1 = (hi & 0xfff) | ((hi >> 20) & 0x00ff_f000);
    (w0 | (w1 << 24)) << 16
}

// Reusable thread-local history ring buffers (zero per-call heap allocations).
thread_local! {
    static PLAIN_HIST: RefCell<Box<[Plain; HISTORY]>> = RefCell::new(Box::new([Plain::default(); HISTORY]));
    static BC6_HIST: RefCell<Box<[(Bc6Ep, Bc6Ix); HISTORY]>> = RefCell::new(Box::new([(Bc6Ep::default(), Bc6Ix::default()); HISTORY]));
    static BC7_HIST: RefCell<Box<[(Bc7Ep, Bc7Ix); HISTORY]>> = RefCell::new(Box::new([(Bc7Ep::default(), Bc7Ix::default()); HISTORY]));
}

/// Format-specialized chunk decoders operating over a persistent block index
/// `start_block` and thread-local `HISTORY` ring buffer.
pub(super) fn decode_bc1_chunk(
    t: &Tables,
    records: &[u8],
    out: &mut [u8],
    start_block: usize,
    use_hw: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if use_hw {
        // SAFETY: caller verified AVX2 support.
        unsafe {
            decode_bc1_chunk_hw(t, records, out, start_block);
        }
        return;
    }
    let _ = use_hw;
    PLAIN_HIST.with_borrow_mut(|history| {
        let zero = Plain::default();
        let dict = &t.bc1;
        for (k, (s, block)) in records
            .chunks_exact(12)
            .zip(out.chunks_exact_mut(8))
            .enumerate()
        {
            let i = start_block + k;
            let (ep_ref, ix_ref) = references(s, false);
            let er = pick(i, ep_ref, history, dict, &zero).ep;
            let ir = pick(i, ix_ref, history, dict, &zero).ix;
            let dst = &mut history[i & (HISTORY - 1)];
            dst.ep[0] = zz(s[2], 5).wrapping_add(er[0]) & 31;
            dst.ep[1] = zz(s[3], 6).wrapping_add(er[1]) & 63;
            dst.ep[2] = zz(s[4], 5).wrapping_add(er[2]) & 31;
            dst.ep[3] = zz(s[5], 5).wrapping_add(er[3]) & 31;
            dst.ep[4] = zz(s[6], 6).wrapping_add(er[4]) & 63;
            dst.ep[5] = zz(s[7], 5).wrapping_add(er[5]) & 31;
            quads_scalar(&t.rank1_quads, &s[8..12], &mut dst.ix);
            for p in 0..16 {
                dst.ix[p] = dst.ix[p].wrapping_add(ir[p]) & 3;
            }
            bc1_color_scalar(&dst.ep, &dst.ix, block);
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_bc1_chunk_hw(t: &Tables, records: &[u8], out: &mut [u8], start_block: usize) {
    use std::arch::x86_64::*;
    PLAIN_HIST.with_borrow_mut(|history| {
        let zero = Plain::default();
        let dict = &t.bc1;
        let v3 = _mm_set1_epi8(3);
        for (k, (s, block)) in records
            .chunks_exact(12)
            .zip(out.chunks_exact_mut(8))
            .enumerate()
        {
            let i = start_block + k;
            let (ep_ref, ix_ref) = references(s, false);
            let er = pick(i, ep_ref, history, dict, &zero).ep;
            let ir_vec = unsafe {
                _mm_loadu_si128(pick(i, ix_ref, history, dict, &zero).ix.as_ptr().cast())
            };
            let e0 = zz(s[2], 5).wrapping_add(er[0]) & 31;
            let e1 = zz(s[3], 6).wrapping_add(er[1]) & 63;
            let e2 = zz(s[4], 5).wrapping_add(er[2]) & 31;
            let e3 = zz(s[5], 5).wrapping_add(er[3]) & 31;
            let e4 = zz(s[6], 6).wrapping_add(er[4]) & 63;
            let e5 = zz(s[7], 5).wrapping_add(er[5]) & 31;
            let vix = unsafe {
                let vcur = unpack_quads_simd(&t.rank1_quads, s.as_ptr().add(8));
                _mm_and_si128(_mm_add_epi8(vcur, ir_vec), v3)
            };
            let dst = &mut history[i & (HISTORY - 1)];
            dst.ep[0] = e0;
            dst.ep[1] = e1;
            dst.ep[2] = e2;
            dst.ep[3] = e3;
            dst.ep[4] = e4;
            dst.ep[5] = e5;
            unsafe {
                _mm_storeu_si128(dst.ix.as_mut_ptr().cast(), vix);
                let c0 = u16::from(e0) << 11 | u16::from(e1) << 5 | u16::from(e2);
                let c1 = u16::from(e3) << 11 | u16::from(e4) << 5 | u16::from(e5);
                let bits = pack_bc1_indices_simd(vix);
                let word = u64::from(c0) | (u64::from(c1) << 16) | (u64::from(bits) << 32);
                block.as_mut_ptr().cast::<u64>().write_unaligned(word.to_le());
            }
        }
    });
}

pub(super) fn decode_bc3_chunk(
    t: &Tables,
    records: &[u8],
    out: &mut [u8],
    start_block: usize,
    use_hw: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if use_hw {
        unsafe {
            decode_bc3_chunk_hw(t, records, out, start_block);
        }
        return;
    }
    let _ = use_hw;
    PLAIN_HIST.with_borrow_mut(|history| {
        let zero = Plain::default();
        let dict = &t.bc3;
        for (k, (s, block)) in records
            .chunks_exact(24)
            .zip(out.chunks_exact_mut(16))
            .enumerate()
        {
            let i = start_block + k;
            let (ep_ref, ix_ref) = references(s, true);
            let er = pick(i, ep_ref, history, dict, &zero).ep;
            let ir = pick(i, ix_ref, history, dict, &zero).ix;
            let dst = &mut history[i & (HISTORY - 1)];
            dst.ep[0] = zz(s[14], 5).wrapping_add(er[0]) & 31;
            dst.ep[1] = zz(s[16], 6).wrapping_add(er[1]) & 63;
            dst.ep[2] = zz(s[18], 5).wrapping_add(er[2]) & 31;
            dst.ep[3] = zz(s[15], 5).wrapping_add(er[3]) & 31;
            dst.ep[4] = zz(s[17], 6).wrapping_add(er[4]) & 63;
            dst.ep[5] = zz(s[19], 5).wrapping_add(er[5]) & 31;
            dst.ep[6] = zz(s[4], 8).wrapping_add(er[6]);
            dst.ep[7] = zz(s[5], 8).wrapping_add(er[7]);
            pairs_scalar(&t.rank3a_pairs, &s[6..14], &mut dst.ix[..16]);
            quads_scalar(&t.rank3c_quads, &s[20..24], &mut dst.ix[16..]);
            for p in 0..16 {
                dst.ix[p] = dst.ix[p].wrapping_add(ir[p]) & 7;
            }
            for p in 16..32 {
                dst.ix[p] = dst.ix[p].wrapping_add(ir[p]) & 3;
            }
            bc4_alpha_scalar(dst.ep[6], dst.ep[7], &dst.ix[..16], &mut block[..8]);
            bc1_color_scalar(&dst.ep, &dst.ix[16..], &mut block[8..]);
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_bc3_chunk_hw(t: &Tables, records: &[u8], out: &mut [u8], start_block: usize) {
    use std::arch::x86_64::*;
    PLAIN_HIST.with_borrow_mut(|history| {
        let zero = Plain::default();
        let dict = &t.bc3;
        let v7 = _mm_set1_epi8(7);
        let v3 = _mm_set1_epi8(3);
        for (k, (s, block)) in records
            .chunks_exact(24)
            .zip(out.chunks_exact_mut(16))
            .enumerate()
        {
            let i = start_block + k;
            let (ep_ref, ix_ref) = references(s, true);
            let er = pick(i, ep_ref, history, dict, &zero).ep;
            let (ir_a, ir_c) = unsafe {
                let p = pick(i, ix_ref, history, dict, &zero).ix.as_ptr();
                (_mm_loadu_si128(p.cast()), _mm_loadu_si128(p.add(16).cast()))
            };
            let e0 = zz(s[14], 5).wrapping_add(er[0]) & 31;
            let e1 = zz(s[16], 6).wrapping_add(er[1]) & 63;
            let e2 = zz(s[18], 5).wrapping_add(er[2]) & 31;
            let e3 = zz(s[15], 5).wrapping_add(er[3]) & 31;
            let e4 = zz(s[17], 6).wrapping_add(er[4]) & 63;
            let e5 = zz(s[19], 5).wrapping_add(er[5]) & 31;
            let e6 = zz(s[4], 8).wrapping_add(er[6]);
            let e7 = zz(s[5], 8).wrapping_add(er[7]);
            let (vix_a, vix_c) = unsafe {
                let cur_a = unpack_pairs_simd(&t.rank3a_pairs, s.as_ptr().add(6));
                let cur_c = unpack_quads_simd(&t.rank3c_quads, s.as_ptr().add(20));
                (
                    _mm_and_si128(_mm_add_epi8(cur_a, ir_a), v7),
                    _mm_and_si128(_mm_add_epi8(cur_c, ir_c), v3),
                )
            };
            let dst = &mut history[i & (HISTORY - 1)];
            dst.ep = [e0, e1, e2, e3, e4, e5, e6, e7];
            unsafe {
                _mm_storeu_si128(dst.ix.as_mut_ptr().cast(), vix_a);
                _mm_storeu_si128(dst.ix.as_mut_ptr().add(16).cast(), vix_c);
                let alpha =
                    u64::from(e6 ^ 0x80) | (u64::from(e7 ^ 0x80) << 8) | pack_bc4_indices_simd(vix_a);
                let c0 = u16::from(e0) << 11 | u16::from(e1) << 5 | u16::from(e2);
                let c1 = u16::from(e3) << 11 | u16::from(e4) << 5 | u16::from(e5);
                let color =
                    u64::from(c0) | (u64::from(c1) << 16) | (u64::from(pack_bc1_indices_simd(vix_c)) << 32);
                let out_ptr = block.as_mut_ptr().cast::<u64>();
                out_ptr.write_unaligned(alpha.to_le());
                out_ptr.add(1).write_unaligned(color.to_le());
            }
        }
    });
}

pub(super) fn decode_bc4_chunk(
    t: &Tables,
    records: &[u8],
    out: &mut [u8],
    start_block: usize,
    use_hw: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if use_hw {
        unsafe {
            decode_bc4_chunk_hw(t, records, out, start_block);
        }
        return;
    }
    let _ = use_hw;
    PLAIN_HIST.with_borrow_mut(|history| {
        let zero = Plain::default();
        let dict = &t.bc4;
        for (k, (s, block)) in records
            .chunks_exact(12)
            .zip(out.chunks_exact_mut(8))
            .enumerate()
        {
            let i = start_block + k;
            let (ep_ref, ix_ref) = references(s, false);
            let er = pick(i, ep_ref, history, dict, &zero).ep;
            let ir = pick(i, ix_ref, history, dict, &zero).ix;
            let dst = &mut history[i & (HISTORY - 1)];
            dst.ep[0] = zz(s[2], 8).wrapping_add(er[0]);
            dst.ep[1] = zz(s[3], 8).wrapping_add(er[1]);
            pairs_scalar(&t.rank4_pairs, &s[4..12], &mut dst.ix[..16]);
            for p in 0..16 {
                dst.ix[p] = dst.ix[p].wrapping_add(ir[p]) & 7;
            }
            bc4_alpha_scalar(dst.ep[0], dst.ep[1], &dst.ix, block);
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_bc4_chunk_hw(t: &Tables, records: &[u8], out: &mut [u8], start_block: usize) {
    use std::arch::x86_64::*;
    PLAIN_HIST.with_borrow_mut(|history| {
        let zero = Plain::default();
        let dict = &t.bc4;
        let v7 = _mm_set1_epi8(7);
        for (k, (s, block)) in records
            .chunks_exact(12)
            .zip(out.chunks_exact_mut(8))
            .enumerate()
        {
            let i = start_block + k;
            let (ep_ref, ix_ref) = references(s, false);
            let er = pick(i, ep_ref, history, dict, &zero).ep;
            let ir_vec = unsafe {
                _mm_loadu_si128(pick(i, ix_ref, history, dict, &zero).ix.as_ptr().cast())
            };
            let e0 = zz(s[2], 8).wrapping_add(er[0]);
            let e1 = zz(s[3], 8).wrapping_add(er[1]);
            let vix = unsafe {
                let vcur = unpack_pairs_simd(&t.rank4_pairs, s.as_ptr().add(4));
                _mm_and_si128(_mm_add_epi8(vcur, ir_vec), v7)
            };
            let dst = &mut history[i & (HISTORY - 1)];
            dst.ep[0] = e0;
            dst.ep[1] = e1;
            unsafe {
                _mm_storeu_si128(dst.ix.as_mut_ptr().cast(), vix);
                let word =
                    u64::from(e0 ^ 0x80) | (u64::from(e1 ^ 0x80) << 8) | pack_bc4_indices_simd(vix);
                block.as_mut_ptr().cast::<u64>().write_unaligned(word.to_le());
            }
        }
    });
}

pub(super) fn decode_bc5_chunk(
    t: &Tables,
    records: &[u8],
    out: &mut [u8],
    start_block: usize,
    use_hw: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if use_hw {
        unsafe {
            decode_bc5_chunk_hw(t, records, out, start_block);
        }
        return;
    }
    let _ = use_hw;
    PLAIN_HIST.with_borrow_mut(|history| {
        let zero = Plain::default();
        let dict = &t.bc5;
        for (k, (s, block)) in records
            .chunks_exact(24)
            .zip(out.chunks_exact_mut(16))
            .enumerate()
        {
            let i = start_block + k;
            let (ep_ref, ix_ref) = references(s, true);
            let er = pick(i, ep_ref, history, dict, &zero).ep;
            let ir = pick(i, ix_ref, history, dict, &zero).ix;
            let dst = &mut history[i & (HISTORY - 1)];
            for c in 0..4 {
                dst.ep[c] = zz(s[4 + c], 8).wrapping_add(er[c]);
            }
            pairs_scalar(&t.rank5_pairs, &s[8..24], &mut dst.ix);
            for p in 0..32 {
                dst.ix[p] = dst.ix[p].wrapping_add(ir[p]) & 7;
            }
            bc4_alpha_scalar(dst.ep[0], dst.ep[1], &dst.ix[..16], &mut block[..8]);
            bc4_alpha_scalar(dst.ep[2], dst.ep[3], &dst.ix[16..], &mut block[8..]);
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_bc5_chunk_hw(t: &Tables, records: &[u8], out: &mut [u8], start_block: usize) {
    use std::arch::x86_64::*;
    PLAIN_HIST.with_borrow_mut(|history| {
        let zero = Plain::default();
        let dict = &t.bc5;
        let v7 = _mm_set1_epi8(7);
        for (k, (s, block)) in records
            .chunks_exact(24)
            .zip(out.chunks_exact_mut(16))
            .enumerate()
        {
            let i = start_block + k;
            let (ep_ref, ix_ref) = references(s, true);
            let er = pick(i, ep_ref, history, dict, &zero).ep;
            let (ir0, ir1) = unsafe {
                let p = pick(i, ix_ref, history, dict, &zero).ix.as_ptr();
                (_mm_loadu_si128(p.cast()), _mm_loadu_si128(p.add(16).cast()))
            };
            let e0 = zz(s[4], 8).wrapping_add(er[0]);
            let e1 = zz(s[5], 8).wrapping_add(er[1]);
            let e2 = zz(s[6], 8).wrapping_add(er[2]);
            let e3 = zz(s[7], 8).wrapping_add(er[3]);
            let (vix0, vix1) = unsafe {
                let c0 = unpack_pairs_simd(&t.rank5_pairs, s.as_ptr().add(8));
                let c1 = unpack_pairs_simd(&t.rank5_pairs, s.as_ptr().add(16));
                (
                    _mm_and_si128(_mm_add_epi8(c0, ir0), v7),
                    _mm_and_si128(_mm_add_epi8(c1, ir1), v7),
                )
            };
            let dst = &mut history[i & (HISTORY - 1)];
            dst.ep[0] = e0;
            dst.ep[1] = e1;
            dst.ep[2] = e2;
            dst.ep[3] = e3;
            unsafe {
                _mm_storeu_si128(dst.ix.as_mut_ptr().cast(), vix0);
                _mm_storeu_si128(dst.ix.as_mut_ptr().add(16).cast(), vix1);
                let w0 =
                    u64::from(e0 ^ 0x80) | (u64::from(e1 ^ 0x80) << 8) | pack_bc4_indices_simd(vix0);
                let w1 =
                    u64::from(e2 ^ 0x80) | (u64::from(e3 ^ 0x80) << 8) | pack_bc4_indices_simd(vix1);
                let out_ptr = block.as_mut_ptr().cast::<u64>();
                out_ptr.write_unaligned(w0.to_le());
                out_ptr.add(1).write_unaligned(w1.to_le());
            }
        }
    });
}

/// Index residual plus reference, both left-aligned to 16 bits at their own
/// widths, back to `bits` bits (signed).
#[inline(always)]
fn add_index(cur: i16, bits: u8, refv: i16, ref_bits: u8) -> i16 {
    let up_cur = if bits == 0 || bits > 16 {
        0u16
    } else {
        (cur as u16) << (16 - bits)
    };
    let up_ref = if ref_bits == 0 || ref_bits > 16 {
        0u16
    } else {
        (refv as u16) << (16 - ref_bits)
    };
    let sum = up_cur.wrapping_add(up_ref) as i16;
    if bits == 0 { 0 } else { sum >> (16 - bits) }
}

/// Little-endian bit writer for one 128-bit block.
#[derive(Default)]
pub(super) struct Bits {
    pub v: u128,
    pub at: u32,
}

impl Bits {
    #[cfg(test)]
    #[inline(always)]
    pub(super) fn put(&mut self, value: u64, n: u32) {
        if n > 0 && self.at < 128 {
            self.v |= (u128::from(value) & ((1u128 << n) - 1)) << self.at;
        }
        self.at += n;
    }

    #[inline(always)]
    fn put_nonzero(&mut self, value: u64, n: u32) {
        debug_assert!(n > 0 && n <= 64 && self.at < 128);
        self.v |= (u128::from(value) & ((1u128 << n) - 1)) << self.at;
        self.at += n;
    }
}

// BC7.

/// Public BC7 anchor indices: second subset of two; second and third of three.
const ANCHOR2: [u8; 64] = [
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8,
    2, 2, 8, 8, 2, 2, 15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6, 6, 2, 6, 8, 15, 15, 2,
    2, 15, 15, 15, 15, 15, 2, 2, 15,
];
const ANCHOR3A: [u8; 64] = [
    3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3, 3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5,
    15, 15, 8, 15, 3, 5, 6, 10, 8, 15, 15, 3, 15, 5, 15, 15, 15, 15, 3, 15, 5, 5, 5, 8, 5, 10, 5,
    10, 8, 13, 15, 12, 3, 3,
];
const ANCHOR3B: [u8; 64] = [
    15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8, 15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6,
    10, 15, 15, 10, 8, 15, 3, 15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8, 15, 3, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8,
];

/// Endpoint bits of R G B A per mode (public), before p-bits and rotation.
const BC7_BITS: [[u8; 4]; 8] = [
    [4, 4, 4, 0],
    [6, 6, 6, 0],
    [5, 5, 5, 0],
    [7, 7, 7, 0],
    [5, 5, 5, 6],
    [7, 7, 7, 8],
    [7, 7, 7, 7],
    [5, 5, 5, 5],
];
/// Index bits of the primary and secondary sets per mode.
const BC7_INDEX: [[u8; 2]; 8] = [
    [3, 0],
    [3, 0],
    [2, 0],
    [2, 0],
    [3, 2],
    [2, 2],
    [4, 0],
    [2, 0],
];

#[inline(always)]
fn pbits(mode: u16) -> bool {
    matches!(mode, 0 | 1 | 3 | 6 | 7)
}

/// Channel rotation bits; only BC7 modes 4 and 5 have a rotation field.
#[inline(always)]
fn rotation(ctrl: u16) -> usize {
    if matches!(ctrl & 7, 4 | 5) {
        usize::from(ctrl >> 3 & 3)
    } else {
        0
    }
}

/// Channel precisions: the p-bit is red's lowest bit; rotation swaps alpha
/// with the rotated channel.
#[inline(always)]
pub(super) fn bc7_precision(ctrl: u16) -> [u8; 4] {
    let (mode, rot) = (ctrl & 7, rotation(ctrl));
    let mut p = BC7_BITS[usize::from(mode)];
    if rot != 0 {
        p.swap(3, rot - 1);
    } else if pbits(mode) {
        p[0] += 1;
    }
    p
}

/// AVX2 16-wide BC7 `add_index`: loads 8 nibble-pair bytes from `s` at `offsets`
/// (`[o0, o1, o2, o3]`), left-aligns `cur` (`b_cur`) and `rx` (`b_ref`) to 16
/// bits, adds, and arithmetic-shifts back to `b_cur` signed bits in 16×`i8`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn bc7_add_index16_avx2(
    s: *const u8,
    offsets: [usize; 4],
    b_cur: u8,
    rx_set: std::arch::x86_64::__m128i,
    b_ref: u8,
) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;
    unsafe {
        let o0 = offsets[0];
        let o1 = offsets[1];
        let o2 = offsets[2];
        let o3 = offsets[3];
        let lo = u64::from(*NIBBLES_ODD_U16.get_unchecked(usize::from(*s.add(o0))))
            | (u64::from(*NIBBLES_ODD_U16.get_unchecked(usize::from(*s.add(o0 + 1)))) << 16)
            | (u64::from(*NIBBLES_ODD_U16.get_unchecked(usize::from(*s.add(o1)))) << 32)
            | (u64::from(*NIBBLES_ODD_U16.get_unchecked(usize::from(*s.add(o1 + 1)))) << 48);
        let hi = u64::from(*NIBBLES_ODD_U16.get_unchecked(usize::from(*s.add(o2))))
            | (u64::from(*NIBBLES_ODD_U16.get_unchecked(usize::from(*s.add(o2 + 1)))) << 16)
            | (u64::from(*NIBBLES_EVEN_U16.get_unchecked(usize::from(*s.add(o3)))) << 32)
            | (u64::from(*NIBBLES_EVEN_U16.get_unchecked(usize::from(*s.add(o3 + 1)))) << 48);
        let vcur8 = _mm_set_epi64x(hi as i64, lo as i64);
        let sh_cur = _mm_cvtsi32_si128(16 - i32::from(b_cur));
        let vcur16 = _mm256_sll_epi16(_mm256_cvtepi8_epi16(vcur8), sh_cur);
        let vsum16 = if b_ref == 0 {
            vcur16
        } else {
            let sh_ref = _mm_cvtsi32_si128(16 - i32::from(b_ref));
            let vref16 = _mm256_sll_epi16(_mm256_cvtepi8_epi16(rx_set), sh_ref);
            _mm256_add_epi16(vcur16, vref16)
        };
        let vres16 = _mm256_sra_epi16(vsum16, sh_cur);
        _mm_packs_epi16(
            _mm256_castsi256_si128(vres16),
            _mm256_extracti128_si256(vres16, 1),
        )
    }
}

pub(super) fn decode_bc7_chunk(
    t: &Tables,
    records: &[u8],
    out: &mut [u8],
    start_block: usize,
    use_hw: bool,
) -> Result<(), Error> {
    #[cfg(target_arch = "x86_64")]
    if use_hw {
        // SAFETY: caller verified AVX2 support.
        return unsafe { decode_bc7_chunk_hw(t, records, out, start_block) };
    }
    let _ = use_hw;
    BC7_HIST.with_borrow_mut(|history| {
        let zero = (Bc7Ep::default(), Bc7Ix::default());
        let dict = &t.bc7;
        for (k, (s, block)) in records
            .chunks_exact(32)
            .zip(out.chunks_exact_mut(16))
            .enumerate()
        {
            let i = start_block + k;
            let (ep_ref, ix_ref) = references(s, true);
            let ctrl = t.ctrl7[usize::from(s[31] & 15) << 5 | usize::from(s[30] & 31)];
            if ctrl == 0 {
                return Err(Error("unused BC7 control code"));
            }
            let mode = usize::from(ctrl & 7);
            let subsets = usize::from((ctrl & 0xff) >> 6);
            let prec = bc7_precision(ctrl);
            let three = subsets == 3;
            let or0 = |v: u8| if three { 0 } else { v };
            let if3 = |v: u8| if three { v } else { 0 };
            let stored = [
                [s[4], s[5], s[6], s[7], s[8], s[9], or0(s[10]), or0(s[11])],
                [
                    s[12],
                    s[13],
                    s[14],
                    s[15],
                    s[16],
                    s[17],
                    or0(s[18]),
                    or0(s[19]),
                ],
                [
                    s[20],
                    s[21],
                    if3(s[10]),
                    if3(s[11]),
                    if3(s[18]),
                    if3(s[19]),
                    0,
                    0,
                ],
            ];
            let r = *(&pick(i, ep_ref, history, dict, &zero).0);
            let rx = *(&pick(i, ix_ref, history, dict, &zero).1);
            let dst = &mut history[i & (HISTORY - 1)];
            dst.0.ctrl = ctrl;
            // Rows the reference lacks build on its first row.
            let common = subsets.min(usize::from((r.ctrl & 0xff) >> 6));
            let columns = if prec[3] > 0 { 8 } else { 6 };
            for row in 0..subsets {
                if columns == 6 {
                    dst.0.rows[row][6] = 0;
                    dst.0.rows[row][7] = 0;
                }
            }
            for c in 0..columns {
                let p = prec[c / 2];
                if p == 0 {
                    for row in 0..subsets {
                        dst.0.rows[row][c] = 0;
                    }
                    continue;
                }
                let sh = 16 - p;
                let mask = 0xffffu16 << sh;
                for (row, st) in stored.iter().enumerate().take(subsets) {
                    let v = st[c];
                    let residual =
                        (u16::from(v >> 1) ^ (v & 1).wrapping_neg() as i8 as u16) << sh;
                    let base = r.rows[if row < common { row } else { 0 }][c] & mask;
                    dst.0.rows[row][c] = base.wrapping_add(residual);
                }
            }
            let bits = BC7_INDEX[mode];
            dst.1.bits = bits;
            for (set, offsets) in [[22, 24, 26, 28], [12, 14, 16, 20]].into_iter().enumerate() {
                let b_cur = bits[set];
                if b_cur == 0 {
                    continue;
                }
                let b_ref = rx.bits[set];
                let rx_set = &rx.ix[set];
                let dst_set = &mut dst.1.ix[set];
                for (k, o) in offsets.into_iter().enumerate() {
                    let lut = if k < 3 { &NIBBLES_ODD } else { &NIBBLES_EVEN };
                    let p0 = lut[usize::from(s[o])];
                    let p1 = lut[usize::from(s[o + 1])];
                    let base = 4 * k;
                    dst_set[base] = add_index(p0[0], b_cur, i16::from(rx_set[base]), b_ref) as i8;
                    dst_set[base + 1] =
                        add_index(p0[1], b_cur, i16::from(rx_set[base + 1]), b_ref) as i8;
                    dst_set[base + 2] =
                        add_index(p1[0], b_cur, i16::from(rx_set[base + 2]), b_ref) as i8;
                    dst_set[base + 3] =
                        add_index(p1[1], b_cur, i16::from(rx_set[base + 3]), b_ref) as i8;
                }
            }
            if mode == 6 && subsets == 1 {
                bc7_pack_mode6_scalar(&dst.0, &dst.1, block);
            } else {
                bc7_pack(&dst.0, &dst.1, prec, block);
            }
        }
        Ok(())
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_bc7_chunk_hw(
    t: &Tables,
    records: &[u8],
    out: &mut [u8],
    start_block: usize,
) -> Result<(), Error> {
    use std::arch::x86_64::*;

    BC7_HIST.with_borrow_mut(|history| {
        let zero = (Bc7Ep::default(), Bc7Ix::default());
        let dict = &t.bc7;

        let vzero = _mm_setzero_si128();
        let v1_16 = _mm_set1_epi16(1);
        let vshift_m6 = _mm_setr_epi16(256, 256, 512, 512, 512, 512, 512, 512);
        let vmask_m6 = _mm_setr_epi16(
            0xff00u16 as i16,
            0xff00u16 as i16,
            0xfe00u16 as i16,
            0xfe00u16 as i16,
            0xfe00u16 as i16,
            0xfe00u16 as i16,
            0xfe00u16 as i16,
            0xfe00u16 as i16,
        );
        let v0f_8 = _mm_set1_epi8(0x0f);
        let v1001_16 = _mm_set1_epi16(0x1001);

        for (k, (s, block)) in records
            .chunks_exact(32)
            .zip(out.chunks_exact_mut(16))
            .enumerate()
        {
            let i = start_block + k;
            let (ep_ref, ix_ref) = references(s, true);
            let ctrl =
                unsafe { *t.ctrl7.get_unchecked(usize::from(s[31] & 15) << 5 | usize::from(s[30] & 31)) };
            if ctrl == 0 {
                return Err(Error("unused BC7 control code"));
            }
            let mode = usize::from(ctrl & 7);
            let subsets = usize::from((ctrl & 0xff) >> 6);

            // Ultra-fast register-resident AVX2 path for Mode 6 (1 subset, 4-bit indices).
            if mode == 6 && subsets == 1 {
                let ref_row0 = unsafe {
                    _mm_loadu_si128(pick(i, ep_ref, history, dict, &zero).0.rows[0].as_ptr().cast())
                };
                let (rx_bits0, rx_ix0) = unsafe {
                    let rx = &pick(i, ix_ref, history, dict, &zero).1;
                    (rx.bits[0], _mm_loadu_si128(rx.ix[0].as_ptr().cast()))
                };

                let row0 = unsafe {
                    let vraw = _mm_cvtepu8_epi16(_mm_loadl_epi64(s.as_ptr().add(4).cast()));
                    let half = _mm_srli_epi16(vraw, 1);
                    let neg = _mm_sub_epi16(vzero, _mm_and_si128(vraw, v1_16));
                    let zz = _mm_xor_si128(half, neg);
                    let res = _mm_mullo_epi16(zz, vshift_m6);
                    _mm_add_epi16(_mm_and_si128(ref_row0, vmask_m6), res)
                };

                let vix8 = unsafe {
                    bc7_add_index16_avx2(s.as_ptr(), [22, 24, 26, 28], 4, rx_ix0, rx_bits0)
                };

                // Write ONLY active fields (36 B total) straight into the ring slot.
                let dst = &mut history[i & (HISTORY - 1)];
                dst.0.ctrl = ctrl;
                dst.1.bits = [4, 0];
                unsafe {
                    _mm_storeu_si128(dst.0.rows[0].as_mut_ptr().cast(), row0);
                    _mm_storeu_si128(dst.1.ix[0].as_mut_ptr().cast(), vix8);

                    // Pack 16-byte Mode 6 block straight from `row0` and `vix8` registers.
                    let a = _mm_cvtsi128_si64(row0) as u64;
                    let b = _mm_extract_epi64::<1>(row0) as u64;
                    let r0 = (a >> 8) & 0xff;
                    let r1 = (a >> 24) & 0xff;
                    let g0 = (a >> 41) & 0x7f;
                    let g1 = a >> 57;
                    let b0 = (b >> 9) & 0x7f;
                    let b1 = (b >> 25) & 0x7f;
                    let a0 = (b >> 41) & 0x7f;
                    let a1 = b >> 57;
                    let lo = (1u64 << 6)
                        | ((r0 >> 1) << 7)
                        | ((r1 >> 1) << 14)
                        | (g0 << 21)
                        | (g1 << 28)
                        | (b0 << 35)
                        | (b1 << 42)
                        | (a0 << 49)
                        | (a1 << 56)
                        | ((r0 & 1) << 63);

                    let nib = _mm_and_si128(vix8, v0f_8);
                    let packed = _mm_packus_epi16(_mm_maddubs_epi16(nib, v1001_16), vzero);
                    let packed64 = _mm_cvtsi128_si64(packed) as u64;
                    let hi = (packed64 & !0xfu64) | ((packed64 & 7) << 1) | (r1 & 1);

                    let out_ptr = block.as_mut_ptr().cast::<u64>();
                    out_ptr.write_unaligned(lo.to_le());
                    out_ptr.add(1).write_unaligned(hi.to_le());
                }
                continue;
            }

            // General BC7 modes (0..5, 7) with AVX2 16-wide index decode & in-place history write.
            let prec = bc7_precision(ctrl);
            let three = subsets == 3;
            let or0 = |v: u8| if three { 0 } else { v };
            let if3 = |v: u8| if three { v } else { 0 };
            let stored = [
                [s[4], s[5], s[6], s[7], s[8], s[9], or0(s[10]), or0(s[11])],
                [
                    s[12],
                    s[13],
                    s[14],
                    s[15],
                    s[16],
                    s[17],
                    or0(s[18]),
                    or0(s[19]),
                ],
                [
                    s[20],
                    s[21],
                    if3(s[10]),
                    if3(s[11]),
                    if3(s[18]),
                    if3(s[19]),
                    0,
                    0,
                ],
            ];
            let r = *(&pick(i, ep_ref, history, dict, &zero).0);
            let rx_bits = pick(i, ix_ref, history, dict, &zero).1.bits;
            let (rx_ix0, rx_ix1) = unsafe {
                let rx = &pick(i, ix_ref, history, dict, &zero).1;
                (
                    _mm_loadu_si128(rx.ix[0].as_ptr().cast()),
                    _mm_loadu_si128(rx.ix[1].as_ptr().cast()),
                )
            };

            let dst = &mut history[i & (HISTORY - 1)];
            dst.0.ctrl = ctrl;
            let common = subsets.min(usize::from((r.ctrl & 0xff) >> 6));
            let columns = if prec[3] > 0 { 8 } else { 6 };
            for row in 0..subsets {
                if columns == 6 {
                    dst.0.rows[row][6] = 0;
                    dst.0.rows[row][7] = 0;
                }
            }
            for c in 0..columns {
                let p = prec[c / 2];
                if p == 0 {
                    for row in 0..subsets {
                        dst.0.rows[row][c] = 0;
                    }
                    continue;
                }
                let sh = 16 - p;
                let mask = 0xffffu16 << sh;
                for (row, st) in stored.iter().enumerate().take(subsets) {
                    let v = st[c];
                    let residual =
                        (u16::from(v >> 1) ^ (v & 1).wrapping_neg() as i8 as u16) << sh;
                    let base = r.rows[if row < common { row } else { 0 }][c] & mask;
                    dst.0.rows[row][c] = base.wrapping_add(residual);
                }
            }

            let bits = BC7_INDEX[mode];
            dst.1.bits = bits;
            unsafe {
                let ix0 =
                    bc7_add_index16_avx2(s.as_ptr(), [22, 24, 26, 28], bits[0], rx_ix0, rx_bits[0]);
                _mm_storeu_si128(dst.1.ix[0].as_mut_ptr().cast(), ix0);
                if bits[1] != 0 {
                    let ix1 = bc7_add_index16_avx2(
                        s.as_ptr(),
                        [12, 14, 16, 20],
                        bits[1],
                        rx_ix1,
                        rx_bits[1],
                    );
                    _mm_storeu_si128(dst.1.ix[1].as_mut_ptr().cast(), ix1);
                }
            }
            bc7_pack(&dst.0, &dst.1, prec, block);
        }
        Ok(())
    })
}

/// Branchless two-`u64` scalar fast packer for BC7 Mode 6 (non-AVX2 fallback).
#[inline(always)]
fn bc7_pack_mode6_scalar(ep: &Bc7Ep, ix: &Bc7Ix, out: &mut [u8]) {
    let row = &ep.rows[0];
    let r0 = u64::from(row[0] >> 8);
    let r1 = u64::from(row[1] >> 8);
    let g0 = u64::from(row[2] >> 9);
    let g1 = u64::from(row[3] >> 9);
    let b0 = u64::from(row[4] >> 9);
    let b1 = u64::from(row[5] >> 9);
    let a0 = u64::from(row[6] >> 9);
    let a1 = u64::from(row[7] >> 9);
    let lo = (1u64 << 6)
        | ((r0 >> 1) << 7)
        | ((r1 >> 1) << 14)
        | (g0 << 21)
        | (g1 << 28)
        | (b0 << 35)
        | (b1 << 42)
        | (a0 << 49)
        | (a1 << 56)
        | ((r0 & 1) << 63);

    let idx = &ix.ix[0];
    let mut hi = (r1 & 1) | ((u64::from(idx[0] as u8) & 7) << 1);
    for p in 1..16 {
        hi |= (u64::from(idx[p] as u8) & 15) << (4 * p);
    }
    out[..8].copy_from_slice(&lo.to_le_bytes());
    out[8..16].copy_from_slice(&hi.to_le_bytes());
}

pub(super) fn bc7_pack(ep: &Bc7Ep, ix: &Bc7Ix, prec: [u8; 4], out: &mut [u8]) {
    let ctrl = ep.ctrl;
    let mode = ctrl & 7;
    let subsets = usize::from((ctrl & 0xff) >> 6);
    let part = usize::from(ctrl >> 8 & 63);
    let rot = rotation(ctrl);
    let mut w = Bits::default();
    w.put_nonzero(1 << mode, u32::from(mode) + 1);
    match mode {
        0 => w.put_nonzero(part as u64, 4),
        1 | 2 | 3 | 7 => w.put_nonzero(part as u64, 6),
        4 => {
            w.put_nonzero(rot as u64, 2);
            w.put_nonzero(u64::from(ctrl >> 5 & 1), 1);
        }
        5 => w.put_nonzero(rot as u64, 2),
        _ => {}
    }
    let ends = 2 * subsets;
    let field = |row: usize, col: usize, p: u8| u64::from(ep.rows[row][col] >> (16 - p));
    let mut order = [0, 1, 2, 3];
    if rot != 0 {
        order.swap(3, rot - 1);
    }
    for ch in order {
        let p = prec[ch];
        if p == 0 {
            continue;
        }
        let drop = u32::from(ch == 0 && pbits(mode));
        let width = u32::from(p) - drop;
        for e in 0..ends {
            w.put_nonzero(field(e / 2, 2 * ch + e % 2, p) >> drop, width);
        }
    }
    match mode {
        1 => {
            for row in 0..subsets {
                w.put_nonzero(field(row, 0, prec[0]) & 1, 1);
            }
        }
        m if pbits(m) => {
            for e in 0..ends {
                w.put_nonzero(field(e / 2, e % 2, prec[0]) & 1, 1);
            }
        }
        _ => {}
    }
    let anchor_mask: u16 = match subsets {
        2 => 1u16 | (1u16 << ANCHOR2[part]),
        3 => 1u16 | (1u16 << ANCHOR3A[part]) | (1u16 << ANCHOR3B[part]),
        _ => 1u16,
    };
    let mut indices = |set: usize| {
        let bits = u32::from(ix.bits[set]);
        for (p, &v) in ix.ix[set].iter().enumerate() {
            let n = bits - u32::from((anchor_mask >> p) & 1);
            w.put_nonzero(u64::from(v as u8), n);
        }
    };
    match mode {
        4 => {
            indices(1);
            indices(0);
        }
        5 => {
            indices(0);
            indices(1);
        }
        _ => indices(0),
    }
    out.copy_from_slice(&w.v.to_le_bytes());
}

// BC6H.

/// Bits of endpoint 0, then of the other endpoints' R, G, B, per mode 1-14.
const BC6_BITS: [[u8; 4]; 15] = [
    [0; 4],
    [10, 5, 5, 5],
    [7, 6, 6, 6],
    [11, 5, 4, 4],
    [11, 4, 5, 4],
    [11, 4, 4, 5],
    [9, 5, 5, 5],
    [8, 6, 5, 5],
    [8, 5, 6, 5],
    [8, 5, 5, 6],
    [6, 6, 6, 6],
    [10, 10, 10, 10],
    [11, 9, 9, 9],
    [12, 8, 8, 8],
    [16, 4, 4, 4],
];
/// Mode code and its width, modes 1-14.
const BC6_CODE: [(u64, u32); 15] = [
    (0, 0),
    (0, 2),
    (1, 2),
    (2, 5),
    (6, 5),
    (10, 5),
    (14, 5),
    (18, 5),
    (22, 5),
    (26, 5),
    (30, 5),
    (3, 5),
    (7, 5),
    (11, 5),
    (15, 5),
];

/// A run of the public BC6H layout: `len` bits of channel `ch` (0-2; 3 is
/// the partition) of endpoint `ep`, from bit `first` up.
#[derive(Clone, Copy)]
struct Run {
    ch: u8,
    ep: u8,
    first: u8,
    len: u8,
}

const fn r(ch: u8, ep: u8, first: u8, len: u8) -> Run {
    Run { ch, ep, first, len }
}

const R: u8 = 0;
const G: u8 = 1;
const B: u8 = 2;
const D: Run = r(3, 0, 0, 5);

/// The header after the mode bits, per mode 1-14. Modes 13 and 14 write the
/// high base bits in ascending order (what the console's packer does).
#[rustfmt::skip]
const BC6_LAYOUT: [&[Run]; 15] = [
    &[],
    &[
        r(G, 2, 4, 1), r(B, 2, 4, 1), r(B, 3, 4, 1), r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10),
        r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4), r(G, 1, 0, 5), r(B, 3, 0, 1), r(G, 3, 0, 4),
        r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5), r(B, 3, 2, 1), r(R, 3, 0, 5),
        r(B, 3, 3, 1), D,
    ],
    &[
        r(G, 2, 5, 1), r(G, 3, 4, 1), r(G, 3, 5, 1), r(R, 0, 0, 7), r(B, 3, 0, 1), r(B, 3, 1, 1),
        r(B, 2, 4, 1), r(G, 0, 0, 7), r(B, 2, 5, 1), r(B, 3, 2, 1), r(G, 2, 4, 1), r(B, 0, 0, 7),
        r(B, 3, 3, 1), r(B, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 6), r(G, 2, 0, 4), r(G, 1, 0, 6),
        r(G, 3, 0, 4), r(B, 1, 0, 6), r(B, 2, 0, 4), r(R, 2, 0, 6), r(R, 3, 0, 6), D,
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 5), r(R, 0, 10, 1), r(G, 2, 0, 4),
        r(G, 1, 0, 4), r(G, 0, 10, 1), r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 4), r(B, 0, 10, 1),
        r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5), r(B, 3, 2, 1), r(R, 3, 0, 5), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 4), r(R, 0, 10, 1), r(G, 3, 4, 1),
        r(G, 2, 0, 4), r(G, 1, 0, 5), r(G, 0, 10, 1), r(G, 3, 0, 4), r(B, 1, 0, 4), r(B, 0, 10, 1),
        r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 4), r(B, 3, 0, 1), r(B, 3, 2, 1), r(R, 3, 0, 4),
        r(G, 2, 4, 1), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 4), r(R, 0, 10, 1), r(B, 2, 4, 1),
        r(G, 2, 0, 4), r(G, 1, 0, 4), r(G, 0, 10, 1), r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 5),
        r(B, 0, 10, 1), r(B, 2, 0, 4), r(R, 2, 0, 4), r(B, 3, 1, 1), r(B, 3, 2, 1), r(R, 3, 0, 4),
        r(B, 3, 4, 1), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 9), r(B, 2, 4, 1), r(G, 0, 0, 9), r(G, 2, 4, 1), r(B, 0, 0, 9), r(B, 3, 4, 1),
        r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4), r(G, 1, 0, 5), r(B, 3, 0, 1), r(G, 3, 0, 4),
        r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5), r(B, 3, 2, 1), r(R, 3, 0, 5),
        r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 8), r(G, 3, 4, 1), r(B, 2, 4, 1), r(G, 0, 0, 8), r(B, 3, 2, 1), r(G, 2, 4, 1),
        r(B, 0, 0, 8), r(B, 3, 3, 1), r(B, 3, 4, 1), r(R, 1, 0, 6), r(G, 2, 0, 4), r(G, 1, 0, 5),
        r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 6),
        r(R, 3, 0, 6), D,
    ],
    &[
        r(R, 0, 0, 8), r(B, 3, 0, 1), r(B, 2, 4, 1), r(G, 0, 0, 8), r(G, 2, 5, 1), r(G, 2, 4, 1),
        r(B, 0, 0, 8), r(G, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4),
        r(G, 1, 0, 6), r(G, 3, 0, 4), r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5),
        r(B, 3, 2, 1), r(R, 3, 0, 5), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 8), r(B, 3, 1, 1), r(B, 2, 4, 1), r(G, 0, 0, 8), r(B, 2, 5, 1), r(G, 2, 4, 1),
        r(B, 0, 0, 8), r(B, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4),
        r(G, 1, 0, 5), r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 6), r(B, 2, 0, 4), r(R, 2, 0, 5),
        r(B, 3, 2, 1), r(R, 3, 0, 5), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 6), r(G, 3, 4, 1), r(B, 3, 0, 1), r(B, 3, 1, 1), r(B, 2, 4, 1), r(G, 0, 0, 6),
        r(G, 2, 5, 1), r(B, 2, 5, 1), r(B, 3, 2, 1), r(G, 2, 4, 1), r(B, 0, 0, 6), r(G, 3, 5, 1),
        r(B, 3, 3, 1), r(B, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 6), r(G, 2, 0, 4), r(G, 1, 0, 6),
        r(G, 3, 0, 4), r(B, 1, 0, 6), r(B, 2, 0, 4), r(R, 2, 0, 6), r(R, 3, 0, 6), D,
    ],
    &[r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 10), r(G, 1, 0, 10), r(B, 1, 0, 10)],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 9), r(R, 0, 10, 1), r(G, 1, 0, 9),
        r(G, 0, 10, 1), r(B, 1, 0, 9), r(B, 0, 10, 1),
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 8), r(R, 0, 10, 2), r(G, 1, 0, 8),
        r(G, 0, 10, 2), r(B, 1, 0, 8), r(B, 0, 10, 2),
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 4), r(R, 0, 10, 6), r(G, 1, 0, 4),
        r(G, 0, 10, 6), r(B, 1, 0, 4), r(B, 0, 10, 6),
    ],
];

#[inline(always)]
fn bc6_index_bits(mode: u8) -> u8 {
    match mode {
        1..=10 => 3,
        11..=14 => 4,
        _ => 0,
    }
}

pub(super) fn decode_bc6_chunk(
    t: &Tables,
    records: &[u8],
    out: &mut [u8],
    start_block: usize,
) -> Result<(), Error> {
    BC6_HIST.with_borrow_mut(|history| {
        let zero = (
            Bc6Ep::default(),
            Bc6Ix {
                mode: 11,
                ..Default::default()
            },
        );
        let dict = &t.bc6;
        let z = |v: u16| (v >> 1) ^ (v & 1).wrapping_neg();
        let wide = |a: u8, b: u8| SPREAD8[usize::from(a)] | (SPREAD8[usize::from(b)] << 1);
        for (k, (s, block)) in records
            .chunks_exact(32)
            .zip(out.chunks_exact_mut(16))
            .enumerate()
        {
            let i = start_block + k;
            let (ep_ref, ix_ref) = references(s, true);
            let mode = s[30].wrapping_add(1);
            if !(1..=14).contains(&mode) {
                return Err(Error("BC6H mode out of range"));
            }
            let two = mode < 11;
            let shift = BC6_BITS[usize::from(mode)].map(|b| 16 - u32::from(b));
            let e0 = [wide(s[4], s[5]), wide(s[6], s[7]), wide(s[8], s[9])].map(z);
            let e1 = [wide(s[10], s[11]), wide(s[12], s[13]), wide(s[14], s[15])].map(z);
            let (e2, e3) = if two {
                (
                    [s[16], s[18], s[20]].map(|v| z(v.into())),
                    [s[17], s[19], s[21]].map(|v| z(v.into())),
                )
            } else {
                (e0, e1)
            };
            let r = *(&pick(i, ep_ref, history, dict, &zero).0);
            let rx = *(&pick(i, ix_ref, history, dict, &zero).1);
            let dst = &mut history[i & (HISTORY - 1)];
            let mask = |sh: u32| 0xffffu16 << sh;
            for c in 0..3 {
                dst.0.e[0][c] = r.e[0][c].wrapping_add(e0[c] << shift[0]) & mask(shift[0]);
            }
            for (row_idx, res) in [e1, e2, e3]
                .iter()
                .enumerate()
                .take(if two { 3 } else { 1 })
            {
                for c in 0..3 {
                    dst.0.e[row_idx + 1][c] = r.e[row_idx + 1][c]
                        .wrapping_add(res[c] << shift[1 + c])
                        & mask(shift[1 + c]);
                }
            }
            if !two {
                for c in 0..3 {
                    dst.0.e[2][c] = (dst.0.e[0][c] >> shift[0]) << shift[1];
                }
                dst.0.e[3] = dst.0.e[1];
            }
            let bits = bc6_index_bits(mode);
            let rx_bits = bc6_index_bits(rx.mode);
            dst.1.mode = mode;
            for k in 0..8 {
                let lut = if k < 6 { &NIBBLES_ODD } else { &NIBBLES_EVEN };
                let pair = lut[usize::from(s[22 + k])];
                dst.1.ix[2 * k] = add_index(pair[0], bits, rx.ix[2 * k], rx_bits);
                dst.1.ix[2 * k + 1] = add_index(pair[1], bits, rx.ix[2 * k + 1], rx_bits);
            }
            let field = |k: usize, c: usize| {
                let sh = if k == 0 { shift[0] } else { shift[1 + c] };
                u64::from((dst.0.e[k][c] ^ 0x8000) >> sh)
            };
            let mut w = Bits::default();
            let (code, n) = BC6_CODE[usize::from(mode)];
            w.put_nonzero(code, n);
            let part = s[31] & 31;
            for run in BC6_LAYOUT[usize::from(mode)] {
                if run.ch == 3 {
                    w.put_nonzero(part.into(), 5);
                } else {
                    w.put_nonzero(
                        field(run.ep.into(), run.ch.into()) >> run.first,
                        run.len.into(),
                    );
                }
            }
            let anchor = if two { ANCHOR2[usize::from(part)] } else { 0 };
            for (p, &v) in dst.1.ix.iter().enumerate() {
                let short = p == 0 || p == usize::from(anchor);
                let v = (v as u16).wrapping_add(1 << (bits - 1));
                w.put_nonzero(v.into(), u32::from(bits) - u32::from(short));
            }
            block.copy_from_slice(&w.v.to_le_bytes());
        }
        Ok(())
    })
}
