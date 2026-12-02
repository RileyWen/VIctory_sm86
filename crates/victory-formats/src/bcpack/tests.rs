use super::blocks::{
    BC4_CODE, Bits, bc7_pack, bc7_precision, decode_bc1_chunk, decode_bc3_chunk, decode_bc4_chunk,
    decode_bc5_chunk, decode_bc7_chunk,
};
use super::lanes::{LaneDecoder, bucket_of, decode_symbol, lanes_with_fetch};
use super::tables::{Bc7Ep, Bc7Ix};
use super::*;

#[test]
fn the_shipped_tables_parse() {
    assert!(Tables::builtin().is_ok());
}

/// Tables we made: uniform models, identity ranks, a BC7 code per mode,
/// empty dictionaries.
fn tables() -> Vec<u8> {
    let mut t = Vec::new();
    for m in 0..MODELS {
        let g = m / 16;
        for b in 0..BUCKETS {
            let f: u16 = if b < g + 2 { 1 << (15 - g) } else { 0 };
            t.extend_from_slice(&f.to_le_bytes());
        }
    }
    t.extend((0..=255u8).map(|v| v & 0x77)); // rank1 (unused by the tests beyond 2-bit fields)
    t.extend(0..64u8); // rank3a
    t.extend(0..=255u8); // rank3c
    t.extend((0..64u8).map(|v| (v & 7) | (v >> 3) << 4)); // rank4: low 3 bits, next 3 bits
    t.extend(0..64u8); // rank5
    for code in 0..512u16 {
        // Code c: mode 6 (one subset), the only one the tests use.
        let ctrl: u16 = if code == 0 { 0x46 } else { 0 };
        t.extend_from_slice(&ctrl.to_le_bytes());
    }
    t.resize(TABLES_SIZE, 0);
    t
}

/// A lane's symbols as one fragment: uniform model, rANS from 2^24, no
/// reset, so the lane keeps 2^24 when it ends.
fn fragment(width: u8, symbols: &[u8]) -> Vec<u8> {
    let f = 1u32 << (15 - width);
    let mut x = LOW;
    let mut bytes = Vec::new();
    for &s in symbols.iter().rev() {
        let (freq, start) = if s == 0 {
            (f - 1, 1)
        } else {
            (f, u32::from(s) * f)
        };
        while x >= (freq << 16) {
            bytes.push(x as u8);
            x >>= 8;
        }
        x = ((x / freq) << 16) + x % freq + start;
    }
    bytes.extend_from_slice(&x.to_le_bytes());
    bytes.reverse();
    let mut out = vec![0];
    if bytes.len() > 256 {
        out[0] |= 0x20;
        let n = bytes.len() - 257;
        out.extend_from_slice(&[n as u8, (n >> 8) as u8]);
    } else {
        out.push((bytes.len() - 1) as u8);
    }
    out.extend(bytes);
    out
}

/// Interleaves per-lane fragments the way the decoder takes bytes. A lane
/// that has finished still asks: a filler fragment (two payload bytes)
/// brings its state to 2^24 with a byte latched, which parks it for good.
fn stream(t: &Tables, widths: &[u8], per: usize, records: &[Vec<u8>]) -> Vec<u8> {
    let stride = widths.len() * per;
    let mut queues: Vec<std::collections::VecDeque<u8>> = (0..widths.len())
        .map(|j| {
            let syms: Vec<u8> = records
                .iter()
                .flat_map(|r| r[j * per..j * per + per].to_vec())
                .collect();
            let mut bytes = fragment(widths[j], &syms);
            bytes.extend([0, 1, 0, 0]);
            bytes.into()
        })
        .collect();
    let mut out = Vec::new();
    let mut check = vec![0; records.len() * stride];
    let fetch = |j: usize| {
        let b = queues[j]
            .pop_front()
            .expect("a parked lane asked for input");
        out.push(b);
        Some(b)
    };
    lanes_with_fetch(t, widths, per, records.len(), fetch, &mut check).unwrap();
    assert_eq!(check, records.concat());
    out
}

const BC4_LANES: [u8; 12] = [7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5];

fn zigzag(v: i32) -> u8 {
    if v >= 0 {
        (2 * v) as u8
    } else {
        (-2 * v - 1) as u8
    }
}

#[test]
fn bc4_blocks_with_and_without_references() {
    let t = Tables::parse(&tables()).unwrap();
    // Block 0: endpoints 10, -3 (+128 stored), indices p -> p & 7.
    let mut b0 = vec![0, 0, zigzag(10), zigzag(-3)];
    b0.extend((0..8).map(|k| ((2 * k) & 7) | ((2 * k + 1) & 7) << 3));
    // Block 1 refers to block 0 for both: residual endpoints +1, +1; indices +1.
    let mut b1 = vec![0, 1, zigzag(1), zigzag(1)];
    b1.extend((0..8).map(|_| 1 | 1 << 3));
    let src = stream(&t, &BC4_LANES, 1, &[b0, b1]);
    let mut dst = [0u8; 16];
    decode(4, &src, &mut dst, &t).unwrap();
    let block = |e0: u8, e1: u8, ix: &dyn Fn(usize) -> usize| {
        let bits = (0..16).fold(0u64, |a, p| a | BC4_CODE[ix(p)] << (16 + 3 * p));
        (u64::from(e0) | u64::from(e1) << 8 | bits).to_le_bytes()
    };
    assert_eq!(dst[..8], block(138, 125, &|p| p & 7));
    assert_eq!(dst[8..], block(139, 126, &|p| (p + 1) & 7));
}

#[test]
fn lanes_take_bytes_in_schedule_order_and_long_fragments() {
    let t = Tables::parse(&tables()).unwrap();
    // Many blocks: long fragments (over 256 payload bytes) on the wide lanes.
    let records: Vec<Vec<u8>> = (0..400u32)
        .map(|i| {
            let mut r = vec![0, 0, (i * 7) as u8, (i * 13) as u8];
            r.extend((0..8).map(|k| ((i + k) * 5 % 64) as u8));
            r
        })
        .collect();
    let src = stream(&t, &BC4_LANES, 1, &records);
    let mut got = vec![0u8; records.len() * 12];
    let mut dec = LaneDecoder::new(&BC4_LANES, 1);
    let mut pos = 0;
    dec.decode_chunk(&t, &src, &mut pos, records.len(), &mut got, false)
        .unwrap();
    assert_eq!(got, records.concat());
}

#[test]
fn bc7_mode6_block() {
    let t = Tables::parse(&tables()).unwrap();
    // Control code 0 -> mode 6; endpoints R 8 bits (p-bit low), G B A 7 bits.
    let mut s = vec![0u8; 32];
    s[4] = zigzag(0x55); // R0 = 0x55: field 0x2a, p-bit 1
    s[5] = zigzag(-1); // R1 = 0xff (8 bits)
    s[6] = zigzag(3);
    s[10] = zigzag(0x7f >> 1);
    let src = stream(
        &t,
        &[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4],
        2,
        &[s],
    );
    let mut dst = [0u8; 16];
    decode(7, &src, &mut dst, &t).unwrap();
    let mut w = Bits::default();
    w.put(1 << 6, 7);
    for (v, n) in [
        (0x2a, 7),
        (0x7f, 7),
        (3, 7),
        (0, 7),
        (0, 7),
        (0, 7),
        (0x3f, 7),
        (0, 7),
    ] {
        w.put(v, n);
    }
    w.put(1, 1);
    w.put(1, 1);
    assert_eq!(dst, w.v.to_le_bytes());
}

#[test]
fn bc7_rotation_applies_only_to_modes_4_and_5() {
    const BC7_WIDTHS: [u8; 16] = [3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4];
    const CTRL7_OFFSET: usize = MODELS * BUCKETS * 2 + 256 + 64 + 256 + 64 + 64;
    let tables_for = |ctrl: u16| {
        let mut raw = tables();
        raw[CTRL7_OFFSET..CTRL7_OFFSET + 2].copy_from_slice(&ctrl.to_le_bytes());
        let t = Tables::parse(&raw).unwrap();
        assert_eq!(t.ctrl7[0], ctrl);
        t
    };

    let mut record = vec![0u8; 32];
    for (i, &val) in [11, 23, 5, 19, 13, 29, 7, 17, 3, 25, 9, 21, 15, 31, 1, 12]
        .iter()
        .enumerate()
    {
        record[4 + i] = zigzag(val);
    }
    record[20] = zigzag(6);
    record[21] = zigzag(14);

    for (mode, subsets) in [(0u16, 3u16), (1, 2), (2, 3), (3, 2), (6, 1), (7, 2)] {
        let base_ctrl = (subsets << 6) | mode;
        let base_tables = tables_for(base_ctrl);
        let base_src = stream(&base_tables, &BC7_WIDTHS, 2, std::slice::from_ref(&record));
        let mut want = [0u8; 16];
        decode(7, &base_src, &mut want, &base_tables).unwrap();

        for rot in 1..=3u16 {
            let ctrl = base_ctrl | (rot << 3);
            let t = tables_for(ctrl);
            let src = stream(&t, &BC7_WIDTHS, 2, std::slice::from_ref(&record));
            let mut got = [0u8; 16];
            decode(7, &src, &mut got, &t).unwrap();
            assert_eq!(got, want, "mode {mode} rot {rot}");
            assert_eq!(
                bc7_precision(ctrl),
                bc7_precision(base_ctrl),
                "mode {mode} rot {rot}"
            );
        }
    }

    for (mode, base_bits) in [(4u16, [5u8, 5, 5, 6]), (5u16, [7u8, 7, 7, 8])] {
        for rot in 1..=3usize {
            let ctrl = (1 << 6) | ((rot as u16) << 3) | mode;
            let mut expected_prec = base_bits;
            expected_prec.swap(3, rot - 1);
            assert_eq!(bc7_precision(ctrl), expected_prec, "mode {mode} rot {rot}");
        }

        let ctrl = (1 << 6) | (1 << 3) | mode;
        let t = tables_for(ctrl);
        let mut s = vec![0u8; 32];
        s[4] = zigzag(0x21);
        s[5] = zigzag(0x12);
        s[6] = zigzag(0x05);
        s[7] = zigzag(0x06);
        s[8] = zigzag(0x09);
        s[9] = zigzag(0x0a);
        s[10] = zigzag(0x0d);
        s[11] = zigzag(0x0e);
        let src = stream(&t, &BC7_WIDTHS, 2, &[s]);
        let mut dst = [0u8; 16];
        decode(7, &src, &mut dst, &t).unwrap();

        let color_bits = u32::from(base_bits[0]);
        let alpha_bits = u32::from(base_bits[3]);
        let mut w = Bits::default();
        w.put(1 << mode, u32::from(mode) + 1);
        w.put(1, 2);
        if mode == 4 {
            w.put(0, 1);
        }
        for (v, n) in [
            (0x0d, color_bits),
            (0x0e, color_bits),
            (0x05, color_bits),
            (0x06, color_bits),
            (0x09, color_bits),
            (0x0a, color_bits),
            (0x21, alpha_bits),
            (0x12, alpha_bits),
        ] {
            w.put(v, n);
        }
        assert_eq!(dst, w.v.to_le_bytes(), "mode {mode} rot 1");
    }
}

#[test]
fn malformed_input_is_an_error() {
    let t = Tables::parse(&tables()).unwrap();
    let records: Vec<Vec<u8>> = (0..64u8)
        .map(|i| vec![0, 0, i, i, 1, 2, 3, 4, 5, 6, 7, 8])
        .collect();
    let src = stream(&t, &BC4_LANES, 1, &records);
    let mut dst = vec![0u8; 64 * 8];
    decode(4, &src, &mut dst, &t).unwrap();
    assert!(decode(4, &src[..src.len() / 2], &mut dst, &t).is_err());
    let headers = [[0x30; 8], [0xff; 8]].concat();
    assert!(decode(4, &headers, &mut dst[..8], &t).is_err());
    assert!(decode(4, &[], &mut dst, &t).is_err());
    assert!(decode(4, &src, &mut dst[..12], &t).is_err());
    assert!(decode(4, &src, &mut [], &t).is_err());
    assert!(decode(4, &src, &mut vec![0u8; 65 * 8], &t).is_err());
    assert!(decode(2, &src, &mut dst, &t).is_err());
    assert!(Tables::parse(&[0; 16]).is_err());
    let mut no_tiling = tables();
    no_tiling[0] = 1;
    assert!(Tables::parse(&no_tiling).is_err());
}

#[test]
fn noise_never_panics() {
    let t = Tables::parse(&tables()).unwrap();
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    for round in 0..300 {
        let len = round * 7 % 900;
        let src: Vec<u8> = (0..len)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed as u8
            })
            .collect();
        for bc in [1, 3, 4, 5, 6, 7] {
            let mut dst = vec![0u8; 16 * (1 + round % 40)];
            let _ = decode(bc, &src, &mut dst, &t);
        }
    }
}

/// The SIMD threshold lookup finds the exact bucket a linear scan of `start`
/// finds, for every slot of every model, in the shipped tables, uniform tables,
/// and narrow single-slot buckets.
#[test]
fn bucket_lookup_matches_a_scan_of_the_starts() {
    let mut narrow = tables();
    for m in 0..MODELS {
        let used = m / 16 + 2;
        let rest = (1u32 << 16) - (1..used).map(|b| 1u32 << (b - 1)).sum::<u32>();
        for b in 0..used {
            let f = if b == 0 { rest } else { 1 };
            narrow[(m * BUCKETS + b) * 2..][..2].copy_from_slice(&(f as u16).to_le_bytes());
        }
    }
    for t in [
        Tables::builtin().unwrap(),
        Tables::parse(&tables()).unwrap(),
        Tables::parse(&narrow).unwrap(),
    ] {
        for model in 0..MODELS as u8 {
            let start = &t.start[usize::from(model)];
            for slot in 0..1u32 << 16 {
                let scan = start[1..].iter().filter(|&&s| s <= slot).count();
                assert_eq!(bucket_of(&t, model, slot), scan, "model {model} slot {slot}");
            }
        }
    }
}

/// One rANS decode as first written: scan for the bucket, divide for the
/// symbol, rebuild its frequency and start from the symbol.
fn reference_decode(t: &Tables, model: u8, x: u32) -> (u8, u32) {
    let (freq, start) = (&t.freq[usize::from(model)], &t.start[usize::from(model)]);
    let slot = x & 0xffff;
    let b = start[1..BUCKETS].iter().filter(|&&s| s <= slot).count();
    let sym = match b {
        0 => 0,
        1 => 1,
        _ => (1u32 << (b - 1)) + (slot - start[b]) / freq[b],
    } as u8;
    let (f, c) = if sym == 0 {
        (freq[0] - 1, 1)
    } else {
        let k = (8 - sym.leading_zeros()) as usize;
        let f = freq[k];
        (
            f,
            ((u32::from(sym) - (1 << (k - 1))) * f + start[k]) & 0xffff,
        )
    };
    (
        sym,
        (x >> 16).wrapping_mul(f).wrapping_sub(c).wrapping_add(slot),
    )
}

/// Payload decode matches the exact reference decoder for every model and slot
/// of the shipped tables and synthetic tables.
#[test]
fn payload_step_matches_the_reference_decode() {
    for t in [
        Tables::builtin().unwrap(),
        Tables::parse(&tables()).unwrap(),
    ] {
        for model in 0..MODELS as u8 {
            for high in [0x100u32, 0x1234, 0xffff] {
                for slot in 0..1u32 << 16 {
                    let x = high << 16 | slot;
                    if x <= LOW {
                        continue;
                    }
                    let (sym, next) = decode_symbol(&t, model, x);
                    let (ref_sym, ref_next) = reference_decode(&t, model, x);
                    assert_eq!(
                        (sym, next),
                        (ref_sym, ref_next),
                        "model {model} x {x:#x}"
                    );
                }
            }
        }
    }
}

/// Pseudo-random records that fit each lane's alphabet; BC7 keeps control
/// code 0 (mode 6), the only one the synthetic tables define.
fn random_records(widths: &[u8], per: usize, blocks: usize, bc7: bool) -> Vec<Vec<u8>> {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    (0..blocks)
        .map(|_| {
            let mut r: Vec<u8> = (0..widths.len() * per)
                .map(|k| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    let alphabet = 1u32 << (widths[k / per] + 1);
                    (seed as u32 % alphabet) as u8
                })
                .collect();
            if bc7 {
                r[30] = 0;
                r[31] = 0;
            }
            r
        })
        .collect()
}

/// Both the AVX2 and scalar fast paths decode identically to the general
/// one-lane-at-a-time decoder on every format's lane layout and across 256-block
/// chunk boundaries (`1, 2, 17, 255, 256, 257, 512, 1000`).
#[test]
fn every_layout_round_trips_through_the_lanes() {
    let t = Tables::parse(&tables()).unwrap();
    let layouts: [(&[u8], usize); 6] = [
        (&[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7], 1),
        (&[3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7], 2),
        (&BC4_LANES, 1),
        (&[3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 2),
        (&[3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4], 2),
        (&[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], 2),
    ];
    for (widths, per) in layouts {
        for blocks in [1, 2, 17, 255, 256, 257, 512, 1000] {
            let records = random_records(widths, per, blocks, false);
            let want = records.concat();
            let src = stream(&t, widths, per, &records);

            // Scalar SoA path (chunked by 256).
            let mut got_scalar = vec![0u8; want.len()];
            let stride = widths.len() * per;
            let mut dec = LaneDecoder::new(widths, per);
            let mut pos = 0;
            let mut done = 0;
            while done < blocks {
                let n = (blocks - done).min(256);
                dec.decode_chunk_impl(
                    &t,
                    &src,
                    &mut pos,
                    n,
                    &mut got_scalar[done * stride..(done + n) * stride],
                    false,
                )
                .unwrap();
                done += n;
            }
            assert_eq!(got_scalar, want, "scalar {widths:?} x{per}, {blocks} blocks");

            // AVX2+BMI1+BMI2+POPCNT path (chunked by 256) when supported on this CPU.
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("bmi1")
                && std::is_x86_feature_detected!("bmi2")
                && std::is_x86_feature_detected!("popcnt")
            {
                let mut got_avx2 = vec![0u8; want.len()];
                let mut dec = LaneDecoder::new(widths, per);
                let mut pos = 0;
                let mut done = 0;
                while done < blocks {
                    let n = (blocks - done).min(256);
                    dec.decode_chunk_impl(
                        &t,
                        &src,
                        &mut pos,
                        n,
                        &mut got_avx2[done * stride..(done + n) * stride],
                        true,
                    )
                    .unwrap();
                    done += n;
                }
                assert_eq!(got_avx2, want, "avx2 {widths:?} x{per}, {blocks} blocks");
            }
        }
    }
}

/// Verifies BC7 Mode 6 fast packer matches the generic packer bit-for-bit over
/// pseudo-random endpoints and 4-bit indices.
#[test]
fn bc7_mode6_fast_packer_matches_generic() {
    let t = Tables::parse(&tables()).unwrap();
    let widths = [3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4];
    let records = random_records(&widths, 2, 300, true);
    let src = stream(&t, &widths, 2, &records);
    let mut got = vec![0u8; 300 * 16];
    decode(7, &src, &mut got, &t).unwrap();

    // Cross-check Mode 6 block packing directly on synthetic Bc7Ep/Bc7Ix pairs.
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut next_u16 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed as u16
    };
    let prec = bc7_precision(0x46);
    for _ in 0..256 {
        let mut ep = Bc7Ep {
            ctrl: 0x46,
            rows: [[0; 8]; 3],
        };
        for c in 0..8 {
            ep.rows[0][c] = next_u16() & if c < 2 { 0xff00 } else { 0xfe00 };
        }
        let mut ix = Bc7Ix {
            bits: [4, 0],
            ix: [[0; 16]; 2],
        };
        for p in 0..16 {
            ix.ix[0][p] = (next_u16() & if p == 0 { 7 } else { 15 }) as i8;
        }
        let mut want = [0u8; 16];
        bc7_pack(&ep, &ix, prec, &mut want);
        // Verify bit-by-bit against manual Bits layout.
        let mut w = Bits::default();
        w.put(1 << 6, 7);
        for c in 0..2 {
            w.put(u64::from(ep.rows[0][c] >> 9), 7);
        }
        for c in 2..8 {
            w.put(u64::from(ep.rows[0][c] >> 9), 7);
        }
        w.put(u64::from((ep.rows[0][0] >> 8) & 1), 1);
        w.put(u64::from((ep.rows[0][1] >> 8) & 1), 1);
        w.put(u64::from(ix.ix[0][0] as u8), 3);
        for p in 1..16 {
            w.put(u64::from(ix.ix[0][p] as u8), 4);
        }
        assert_eq!(want, w.v.to_le_bytes());
    }
}

/// Decode throughput on synthetic streams (no game data):
/// `cargo test --release -p victory-formats bcpack_throughput -- --ignored --nocapture`.
#[test]
#[ignore = "benchmark"]
fn bcpack_throughput() {
    let t = Tables::parse(&tables()).unwrap();
    let cases: [(u8, &[u8], usize, usize); 5] = [
        (1, &[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7], 1, 8),
        (3, &[3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7], 2, 16),
        (4, &BC4_LANES, 1, 8),
        (5, &[3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 2, 16),
        (7, &[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], 2, 16),
    ];
    for (bc, widths, per, block) in cases {
        let blocks = 1 << 14;
        let records = random_records(widths, per, blocks, bc == 7);
        let src = stream(&t, widths, per, &records);
        let mut dst = vec![0u8; blocks * block];
        decode(bc, &src, &mut dst, &t).unwrap();
        let runs = 40;
        let started = std::time::Instant::now();
        for _ in 0..runs {
            decode(bc, std::hint::black_box(&src), &mut dst, &t).unwrap();
        }
        let secs = started.elapsed().as_secs_f64() / f64::from(runs);
        // Measure Stage 1 (`lanes`) alone vs full `decode` (Stage 1 + Stage 2).
        let stride = widths.len() * per;
        let mut rec_buf = vec![0u8; blocks * stride];
        let use_hw = cfg!(target_arch = "x86_64")
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("bmi1")
            && std::is_x86_feature_detected!("bmi2")
            && std::is_x86_feature_detected!("popcnt");
        let s1_start = std::time::Instant::now();
        for _ in 0..runs {
            let mut dec = LaneDecoder::new(widths, per);
            let mut pos = 0;
            let mut done = 0;
            while done < blocks {
                let n = (blocks - done).min(256);
                dec.decode_chunk(
                    &t,
                    std::hint::black_box(&src),
                    &mut pos,
                    n,
                    &mut rec_buf[done * stride..(done + n) * stride],
                    use_hw,
                )
                .unwrap();
                done += n;
            }
        }
        let s1_secs = s1_start.elapsed().as_secs_f64() / f64::from(runs);
        let total_ns = secs * 1e9 / blocks as f64;
        let s1_ns = s1_secs * 1e9 / blocks as f64;
        println!(
            "BC{bc}: {blocks} blocks, {:.1} MB out/s, total={total_ns:.1} ns/blk (lanes={s1_ns:.1} ns, blocks~={:.1} ns)",
            (blocks * block) as f64 / secs / 1e6,
            (total_ns - s1_ns).max(0.0),
        );
    }
}

/// Compares with reference outputs made outside the repository:
/// `VICTORY_BCPACK_TABLES` (the table file) and `VICTORY_BCPACK_CASES`, a
/// directory of `<name>.bc<n>` packed chunks with `<name>.out` beside them.
#[test]
#[ignore = "needs the format tables and reference chunks"]
fn reference_chunks() {
    let tables = std::env::var_os("VICTORY_BCPACK_TABLES").expect("VICTORY_BCPACK_TABLES");
    let cases = std::env::var_os("VICTORY_BCPACK_CASES").expect("VICTORY_BCPACK_CASES");
    let t = Tables::parse(&std::fs::read(tables).unwrap()).unwrap();
    let mut n = 0;
    for entry in std::fs::read_dir(cases).unwrap() {
        let path = entry.unwrap().path();
        let Some(bc) = path
            .extension()
            .and_then(|e| e.to_str()?.strip_prefix("bc")?.parse().ok())
        else {
            continue;
        };
        let want = std::fs::read(path.with_extension("out")).unwrap();
        let mut got = vec![0u8; want.len()];
        decode(bc, &std::fs::read(&path).unwrap(), &mut got, &t).unwrap();
        assert!(got == want, "{}", path.display());
        n += 1;
    }
    assert!(n > 0);
}

/// A dictionary entry stands in for a block the decoder made: a set with
/// 0 index bits holds no indices, and pixel 0 is the anchor (top bit clear).
#[test]
fn bc7_dictionary_indices_line_up() {
    let t = Tables::builtin().unwrap();
    for (k, (_, ix)) in t.bc7.iter().enumerate() {
        let anchor = 0..1i8 << (ix.bits[0] - 1);
        let ok = (ix.bits[1] != 0 || ix.ix[1] == [0; 16]) && anchor.contains(&ix.ix[0][0]);
        assert!(ok, "entry {k}: {:?}", ix.ix);
    }
}

/// Verifies Stage 2 SIMD (`use_hw = true`) and scalar (`use_hw = false`)
/// produce bit-identical outputs across BC1, BC3, BC4, BC5, and all BC7 modes
/// (0..=7, rotations, 1/2/3 subsets, history & dictionary references).
#[test]
fn hw_and_scalar_stage2_match_bit_for_bit() {
    #[cfg(target_arch = "x86_64")]
    if !std::is_x86_feature_detected!("avx2") {
        return;
    }
    let t = Tables::builtin().unwrap();
    let mut seed = 0x517c_c1b7_2722_0a95u64;
    let mut next_u8 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed as u8
    };
    let blocks = 512usize;

    // BC1 (stride 12, out 8)
    let rec1: Vec<u8> = (0..blocks * 12).map(|_| next_u8()).collect();
    let (mut hw1, mut sc1) = (vec![0u8; blocks * 8], vec![0u8; blocks * 8]);
    decode_bc1_chunk(&t, &rec1, &mut hw1, 0, true);
    decode_bc1_chunk(&t, &rec1, &mut sc1, 0, false);
    assert_eq!(hw1, sc1, "BC1 hw vs scalar mismatch");

    // BC3 (stride 24, out 16)
    let rec3: Vec<u8> = (0..blocks * 24).map(|_| next_u8()).collect();
    let (mut hw3, mut sc3) = (vec![0u8; blocks * 16], vec![0u8; blocks * 16]);
    decode_bc3_chunk(&t, &rec3, &mut hw3, 0, true);
    decode_bc3_chunk(&t, &rec3, &mut sc3, 0, false);
    assert_eq!(hw3, sc3, "BC3 hw vs scalar mismatch");

    // BC4 (stride 12, out 8)
    let rec4: Vec<u8> = (0..blocks * 12).map(|_| next_u8()).collect();
    let (mut hw4, mut sc4) = (vec![0u8; blocks * 8], vec![0u8; blocks * 8]);
    decode_bc4_chunk(&t, &rec4, &mut hw4, 0, true);
    decode_bc4_chunk(&t, &rec4, &mut sc4, 0, false);
    assert_eq!(hw4, sc4, "BC4 hw vs scalar mismatch");

    // BC5 (stride 24, out 16)
    let rec5: Vec<u8> = (0..blocks * 24).map(|_| next_u8()).collect();
    let (mut hw5, mut sc5) = (vec![0u8; blocks * 16], vec![0u8; blocks * 16]);
    decode_bc5_chunk(&t, &rec5, &mut hw5, 0, true);
    decode_bc5_chunk(&t, &rec5, &mut sc5, 0, false);
    assert_eq!(hw5, sc5, "BC5 hw vs scalar mismatch");

    // BC7 (stride 32, out 16) cycling through every valid `ctrl7` code in builtin tables.
    let valid_codes: Vec<usize> = t
        .ctrl7
        .iter()
        .enumerate()
        .filter_map(|(idx, &c)| (c != 0).then_some(idx))
        .collect();
    assert!(!valid_codes.is_empty());
    let mut rec7 = vec![0u8; blocks * 32];
    for b in 0..blocks {
        for j in 0..30 {
            rec7[b * 32 + j] = next_u8();
        }
        let code = valid_codes[b % valid_codes.len()];
        rec7[b * 32 + 30] = (code & 31) as u8;
        rec7[b * 32 + 31] = ((code >> 5) & 15) as u8;
    }
    let (mut hw7, mut sc7) = (vec![0u8; blocks * 16], vec![0u8; blocks * 16]);
    decode_bc7_chunk(&t, &rec7, &mut hw7, 0, true).unwrap();
    decode_bc7_chunk(&t, &rec7, &mut sc7, 0, false).unwrap();
    assert_eq!(hw7, sc7, "BC7 hw vs scalar mismatch");
}

/// Verifies Stage 1 AVX2+BMI2 matches scalar bit-for-bit on narrow (`freq == 1`
/// for all `b >= 1`) tables and on the shipped builtin tables.
#[test]
fn avx2_lanes_match_scalar_on_narrow_and_builtin_tables() {
    #[cfg(target_arch = "x86_64")]
    if !(std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("bmi1")
        && std::is_x86_feature_detected!("bmi2")
        && std::is_x86_feature_detected!("popcnt"))
    {
        return;
    }
    let mut narrow_raw = tables();
    for m in 0..MODELS {
        let used = m / 16 + 2;
        let rest = (1u32 << 16) - (1..used).map(|b| 1u32 << (b - 1)).sum::<u32>();
        for b in 0..used {
            let f = if b == 0 { rest } else { 1 };
            narrow_raw[(m * BUCKETS + b) * 2..][..2].copy_from_slice(&(f as u16).to_le_bytes());
        }
    }
    let narrow = Tables::parse(&narrow_raw).unwrap();
    let builtin = Tables::builtin().unwrap();

    // Encode fragments using arbitrary table frequencies (including `freq == 1`).
    let encode_frag = |t: &Tables, model: u8, symbols: &[u8]| -> Vec<u8> {
        let m = usize::from(model);
        let mut x = LOW;
        let mut bytes = Vec::new();
        for &s in symbols.iter().rev() {
            let (freq, start) = if s == 0 {
                (t.freq[m][0] - 1, 1)
            } else {
                let b = (8 - s.leading_zeros()) as usize;
                let f = t.freq[m][b];
                (f, t.start[m][b] + (u32::from(s) - (1 << (b - 1))) * f)
            };
            while x >= (freq << 16) {
                bytes.push(x as u8);
                x >>= 8;
            }
            x = ((x / freq) << 16) + x % freq + start;
        }
        bytes.extend_from_slice(&x.to_le_bytes());
        bytes.reverse();
        let mut out = vec![model & 15];
        if bytes.len() > 256 {
            out[0] |= 0x20;
            let n = bytes.len() - 257;
            out.extend_from_slice(&[n as u8, (n >> 8) as u8]);
        } else {
            out.push((bytes.len() - 1) as u8);
        }
        out.extend(bytes);
        out
    };

    for (name, t) in [("narrow", &narrow), ("builtin", &builtin)] {
        for (widths, per) in [
            (&BC4_LANES[..], 1usize),
            (&[3u8, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4][..], 2usize),
        ] {
            let blocks = 300;
            let records = random_records(widths, per, blocks, false);
            let want = records.concat();
            let mut queues: Vec<std::collections::VecDeque<u8>> = (0..widths.len())
                .map(|j| {
                    let syms: Vec<u8> = records
                        .iter()
                        .flat_map(|r| r[j * per..j * per + per].to_vec())
                        .collect();
                    let model = widths[j] * 16 + (j as u8 & 15);
                    let mut bytes = encode_frag(t, model, &syms);
                    bytes.extend([0, 1, 0, 0]);
                    bytes.into()
                })
                .collect();
            let mut src = Vec::new();
            let mut ref_out = vec![0u8; want.len()];
            lanes_with_fetch(
                t,
                widths,
                per,
                blocks,
                |j| {
                    let b = queues[j].pop_front().expect("parked lane asked for input");
                    src.push(b);
                    Some(b)
                },
                &mut ref_out,
            )
            .unwrap();
            assert_eq!(ref_out, want, "{name} ref");

            let (mut got_sc, mut got_hw) = (vec![0u8; want.len()], vec![0u8; want.len()]);
            let (mut dec_sc, mut dec_hw) =
                (LaneDecoder::new(widths, per), LaneDecoder::new(widths, per));
            let (mut pos_sc, mut pos_hw) = (0usize, 0usize);
            dec_sc
                .decode_chunk_impl(t, &src, &mut pos_sc, blocks, &mut got_sc, false)
                .unwrap();
            dec_hw
                .decode_chunk_impl(t, &src, &mut pos_hw, blocks, &mut got_hw, true)
                .unwrap();
            assert_eq!(got_sc, want, "{name} scalar");
            assert_eq!(got_hw, want, "{name} avx2");
            assert_eq!(pos_hw, pos_sc, "{name} src_pos");
        }
    }
}
