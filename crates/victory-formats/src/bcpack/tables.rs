//! Constant model, rank, control-code and dictionary tables for BCPack.

use super::{BUCKETS, DICTIONARY, Error, MODELS, TABLES_SIZE};

/// Endpoints and indices of BC1, BC3, BC4 and BC5: small unsigned values,
/// summed per element modulo the element's width.
#[derive(Clone, Copy, Default)]
pub(super) struct Plain {
    pub ep: [u8; 8],
    pub ix: [u8; 32],
}

#[derive(Clone, Copy, Default)]
pub(super) struct Bc6Ep {
    /// Endpoint 0 R G B, then endpoints 1-3, left-aligned and biased.
    pub e: [[u16; 3]; 4],
}

#[derive(Clone, Copy, Default)]
pub(super) struct Bc6Ix {
    pub mode: u8,
    pub ix: [i16; 16],
}

#[derive(Clone, Copy, Default)]
pub(super) struct Bc7Ep {
    pub ctrl: u16,
    /// Per subset: R0 R1 G0 G1 B0 B1 A0 A1, left-aligned.
    pub rows: [[u16; 8]; 3],
}

#[derive(Clone, Copy, Default)]
pub(super) struct Bc7Ix {
    pub bits: [u8; 2],
    pub ix: [[i8; 16]; 2],
}

/// 16-byte aligned threshold block for SIMD `bucket_of` (`start[m][1..9] - 1`
/// biased by `^ 0x8000` into signed `i16` order). Total table size is only
/// 2 KiB (`128 * 16` bytes), staying permanently hot in L1 data cache.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(super) struct SimdThresholds(pub [i16; 8]);

/// Packed 16-byte rANS bucket descriptor unifying buckets `0..=8` into a single
/// completely branchless decode formula (`128 * 9 * 16 = 18 KiB`, L1 resident):
/// - `b == 0`: `start = 1`, `freq = freq[0] - 1`, `sym_base = 0`, `recip = 0`
/// - `b == 1`: `start = start[1]`, `freq = freq[1]`, `sym_base = 1`, `recip = 0`
/// - `b >= 2`: `start = start[b]`, `freq = freq[b]`, `sym_base = 1 << (b - 1)`, `recip = ceil(2^32 / freq[b])`
#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
pub(super) struct BucketEntry {
    pub start: u32,
    pub freq: u32,
    pub recip: u64,
}

/// The format's constant tables.
pub struct Tables {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) freq: [[u32; BUCKETS]; MODELS],
    /// Unified branchless bucket descriptors (`[model][bucket]`) for scalar
    /// fallback and tests.
    pub(super) entries: Box<[[BucketEntry; BUCKETS]; MODELS]>,
    /// Flat SoA `(freq << 16) | start` table (`MODELS * BUCKETS = 1152` u32s,
    /// 4.5 KiB) for 8-wide AVX2 `vpgatherdd` in `lanes.rs`.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub(super) sf_flat: Box<[u32; MODELS * BUCKETS]>,
    /// Flat SoA 32-bit reciprocal table (`MODELS * BUCKETS = 1152` u32s,
    /// 4.5 KiB): `0` for `b < 2`, `u32::MAX` sentinel for `b >= 2 && freq == 1`,
    /// else `ceil(2^32 / freq)`.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub(super) recip32_flat: Box<[u32; MODELS * BUCKETS]>,
    /// Each bucket's first slot; 65536 past the model's last, and one more
    /// 65536 at the end so a bucket always has a next start.
    #[cfg_attr(all(target_arch = "x86_64", not(test)), allow(dead_code))]
    pub(super) start: [[u32; BUCKETS + 1]; MODELS],
    /// Compact 2 KiB SIMD threshold table (`(start[m][b] - 1) ^ 0x8000` for
    /// `b = 1..9`): one `vpcmpgtw` + `vpmovmskb` + `popcnt` gives exact bucket
    /// index `0..=8` with zero branches.
    pub(super) thresh_i16: [SimdThresholds; MODELS],
    /// Per model, the bucket of the first slot of each 256-slot window (scalar
    /// fallback on non-x86 targets).
    #[cfg_attr(target_arch = "x86_64", allow(dead_code))]
    pub(super) bucket: Box<[[u8; 256]; MODELS]>,
    pub(super) rank1_quads: [u32; 256],
    pub(super) rank3a_pairs: [u16; 64],
    pub(super) rank3c_quads: [u32; 256],
    pub(super) rank4_pairs: [u16; 64],
    pub(super) rank5_pairs: [u16; 64],
    pub(super) ctrl7: [u16; 512],
    pub(super) bc1: Vec<Plain>,
    pub(super) bc3: Vec<Plain>,
    pub(super) bc4: Vec<Plain>,
    pub(super) bc5: Vec<Plain>,
    pub(super) bc6: Vec<(Bc6Ep, Bc6Ix)>,
    pub(super) bc7: Vec<(Bc7Ep, Bc7Ix)>,
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn bytes<const N: usize>(&mut self) -> [u8; N] {
        let (head, rest) = self.0.split_at(N);
        self.0 = rest;
        head.try_into().unwrap_or([0; N])
    }
    fn u8(&mut self) -> u8 {
        self.bytes::<1>()[0]
    }
    fn u16(&mut self) -> u16 {
        u16::from_le_bytes(self.bytes())
    }
}

impl Tables {
    /// The tables VIctory ships with.
    pub fn builtin() -> Result<Tables, Error> {
        Tables::parse(include_bytes!("../bcpack-tables.bin"))
    }

    /// Reads the table file: 128 x 9 u16 model frequencies (per bucket, the
    /// frequency of each of its symbols), the rank tables (BC1 256 B, BC3
    /// alpha 64 B and colour 256 B, BC4 64 B, BC5 64 B), 512 u16 BC7 control
    /// words, then 255 dictionary entries per format in format order: BC1
    /// 6 + 16 B, BC3 8 + 32 B, BC4 2 + 16 B, BC5 4 + 32 B, BC6H (u8 mode,
    /// 12 u16, u8 mode, 16 i16), BC7 (u16 control, 24 u16, 2 u8, 2 B,
    /// 16 + 15 i16). Little-endian, no padding. Every model must tile 65536.
    pub fn parse(bytes: &[u8]) -> Result<Tables, Error> {
        if bytes.len() != TABLES_SIZE {
            return Err(Error("table file has the wrong size"));
        }
        let mut r = Reader(bytes);
        let mut freq = [[0u32; BUCKETS]; MODELS];
        let mut entries = Box::new([[BucketEntry::default(); BUCKETS]; MODELS]);
        let mut sf_flat = Box::new([0u32; MODELS * BUCKETS]);
        let mut recip32_flat = Box::new([0u32; MODELS * BUCKETS]);
        let mut start = [[0u32; BUCKETS + 1]; MODELS];
        let mut thresh_i16 = [SimdThresholds([0i16; 8]); MODELS];
        let mut bucket = Box::new([[0u8; 256]; MODELS]);
        for m in 0..MODELS {
            for f in &mut freq[m] {
                *f = u32::from(r.u16());
            }
            // Model 16 g + shape has g + 2 buckets; bucket b > 0 holds 2^(b-1) symbols.
            let used = m / 16 + 2;
            let mut at = 0u32;
            for b in 0..used {
                if freq[m][b] == 0 {
                    return Err(Error("a model has an empty bucket"));
                }
                start[m][b] = at;
                let entry = match b {
                    0 => BucketEntry {
                        start: 1,
                        freq: freq[m][0].wrapping_sub(1),
                        recip: 0,
                    },
                    1 => BucketEntry {
                        start: at,
                        freq: freq[m][1],
                        recip: 0,
                    },
                    _ => BucketEntry {
                        start: at,
                        freq: freq[m][b],
                        recip: (1u64 << 32).div_ceil(u64::from(freq[m][b])),
                    },
                };
                entries[m][b] = entry;
                let flat_idx = m * BUCKETS + b;
                sf_flat[flat_idx] = (entry.freq << 16) | (entry.start & 0xffff);
                recip32_flat[flat_idx] = if b >= 2 && entry.freq == 1 {
                    u32::MAX
                } else {
                    entry.recip as u32
                };
                at += freq[m][b] << b.saturating_sub(1);
            }
            if at != 1 << 16 {
                return Err(Error("a model does not tile 65536"));
            }
            start[m][used..].fill(1 << 16);
            // For b in 1..9, `start[m][b]` is in `1..=65536` (since freq[m][0] >= 1),
            // so `start[m][b] - 1` fits in `u16` (`0..=65535`). XORing with `0x8000`
            // maps unsigned order onto signed `i16` order for `_mm_cmpgt_epi16`.
            for b in 1..BUCKETS {
                let s_m1 = (start[m][b] - 1) as u16;
                thresh_i16[m].0[b - 1] = (s_m1 ^ 0x8000) as i16;
            }
            for (window, b) in bucket[m].iter_mut().enumerate() {
                let first = (window as u32) << 8;
                *b = start[m][1..].iter().filter(|&&s| s <= first).count() as u8;
            }
        }
        let unpack_quads = |rank: [u8; 256]| -> [u32; 256] {
            let mut out = [0u32; 256];
            for (dst, &v) in out.iter_mut().zip(&rank) {
                *dst = u32::from_le_bytes([v & 3, (v >> 2) & 3, (v >> 4) & 3, (v >> 6) & 3]);
            }
            out
        };
        let unpack_pairs = |rank: [u8; 64]| -> [u16; 64] {
            let mut out = [0u16; 64];
            for (dst, &v) in out.iter_mut().zip(&rank) {
                *dst = u16::from_le_bytes([v & 7, (v >> 4) & 7]);
            }
            out
        };
        let rank1_quads = unpack_quads(r.bytes());
        let rank3a_pairs = unpack_pairs(r.bytes());
        let rank3c_quads = unpack_quads(r.bytes());
        let rank4_pairs = unpack_pairs(r.bytes());
        let rank5_pairs = unpack_pairs(r.bytes());
        let mut ctrl7 = [0u16; 512];
        for c in &mut ctrl7 {
            *c = r.u16();
        }
        let mut plain = |ep: usize, ix: usize| {
            (0..DICTIONARY)
                .map(|_| {
                    let mut p = Plain::default();
                    for v in &mut p.ep[..ep] {
                        *v = r.u8();
                    }
                    for v in &mut p.ix[..ix] {
                        *v = r.u8();
                    }
                    p
                })
                .collect::<Vec<_>>()
        };
        let bc1 = plain(6, 16);
        let bc3 = plain(8, 32);
        let bc4 = plain(2, 16);
        let bc5 = plain(4, 32);
        let bc6 = (0..DICTIONARY)
            .map(|_| {
                // The endpoint entry's mode byte plays no part in decoding.
                r.u8();
                let mut ep = Bc6Ep::default();
                for v in ep.e.as_flattened_mut() {
                    *v = r.u16();
                }
                let mut ix = Bc6Ix {
                    mode: r.u8(),
                    ..Default::default()
                };
                for v in &mut ix.ix {
                    *v = r.u16() as i16;
                }
                (ep, ix)
            })
            .collect();
        let bc7 = (0..DICTIONARY)
            .map(|_| {
                let mut ep = Bc7Ep {
                    ctrl: r.u16(),
                    ..Default::default()
                };
                for v in ep.rows.as_flattened_mut() {
                    *v = r.u16();
                }
                let mut ix = Bc7Ix {
                    bits: [r.u8(), r.u8()],
                    ..Default::default()
                };
                // Unused: the widths again in all entries but the first.
                r.u16();
                // Only 15 slots for set 1, which no entry uses (0 bits).
                for v in &mut ix.ix.as_flattened_mut()[..31] {
                    *v = r.u16() as i8;
                }
                (ep, ix)
            })
            .collect();
        Ok(Tables {
            freq,
            entries,
            sf_flat,
            recip32_flat,
            start,
            thresh_i16,
            bucket,
            rank1_quads,
            rank3a_pairs,
            rank3c_quads,
            rank4_pairs,
            rank5_pairs,
            ctrl7,
            bc1,
            bc3,
            bc4,
            bc5,
            bc6,
            bc7,
        })
    }
}
