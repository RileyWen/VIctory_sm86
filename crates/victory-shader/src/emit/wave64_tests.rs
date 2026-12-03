//! A console wave64 compute program on a host of 32-lane waves: a wave reduction inside a
//! per-lane branch, with that branch taken wave-wide ([`crate::structure::structure_wide`])
//! so that the two host waves can exchange their halves inside it. Lowered, validated by
//! `dxil.dll` when present, and run on the host GPU when it takes waves of 32.

use std::collections::HashSet;

use super::host::{Dispatch, Host, Root, View};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{ShaderError, io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// 64 threads in one console wave. Each thread t holds the bit `1 << (t >> 1)`; the threads
/// below s0 (a root constant) OR theirs over the wave inside `if (t < s0) { ... }` and store
/// the result to dword 0 of the raw UAV.
/// `skip`: the branch past the body when no thread is below s0: `s_cbranch_execz`, or
/// `s_cbranch_scc0` on the SCC `s_and_saveexec` sets ("some lane is left").
fn program(skip: u32) -> NativeProgram {
    let mut words = vec![
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        skip | 23,   // the branch to the restore of EXEC
    ];
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    native(&words)
}

/// A wave64 compute program of 64 threads (one console wave; the thread index in v0) with 4
/// root constants in s0..s3 and a raw UAV's descriptor in s[8:11], then `body`.
fn native(body: &[u32]) -> NativeProgram {
    native_of(body, true, 64)
}

/// The same for a console of 32-lane waves when `wave64` is not set, with `threads` threads.
fn native_of(body: &[u32], wave64: bool, threads: u32) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1, // 5 user SGPRs: s0..s4
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `program()` for a host of 32-lane waves, with the branches closing `wide` taken wave-wide.
fn lowered(native: &NativeProgram, p: &ir::Program, wide: &HashSet<usize>) -> Result<HostShader, ShaderError> {
    lowered_on(native, p, wide, 32)
}

/// [`lowered`] for a host whose waves have at most `host_wave` lanes.
fn lowered_on(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
    host_wave: u32,
) -> Result<HostShader, ShaderError> {
    lowered_counted(native, p, wide, host_wave, false)
}

fn lowered_counted(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
    host_wave: u32,
    counted: bool,
) -> Result<HostShader, ShaderError> {
    let st = structure::structure_wide(p, wide).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(host_wave));
    let lowered = lower::lower_counted(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    }, counted);
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered?;
    Ok(HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
    })
}

#[test]
fn a_sum_of_halves_over_the_wave_is_the_consoles_tree_bit_for_bit() {
    // thread t holds the 16-bit float with bits 0x3C00 + 37 t (1.0 and up, with odd
    // mantissas, so that additions round); all of them store the wave's sum
    let mut words = vec![
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
    ];
    // (the wave OR's words with v_add_f16 for v_or_b32: opcode 50 for 28)
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert_eq!(p.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name() == "v_add_f16").count(), 6);
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // the console's sum: lanes 2k and 2k+1, then pairs, ... each addition rounded to 16 bits
    // (to nearest, ties to even); values here are normal numbers
    let wide = |h: u16| f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13);
    let narrow = |f: f32| {
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    let add = |a: u16, b: u16| narrow(wide(a) + wide(b));
    let terms: Vec<u16> = (0..64u16).map(|t| 0x3C00 + 37 * t).collect();
    let mut tree = terms.clone();
    while tree.len() > 1 {
        tree = tree.chunks(2).map(|c| add(c[0], c[1])).collect();
    }
    let in_a_row = terms.iter().copied().reduce(add).unwrap();
    assert_ne!(tree[0], in_a_row, "these terms tell the tree from another order");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    // (the high half is lane 0's term's: zero)
    assert_eq!(out[0][0], u32::from(tree[0]), "tree {:#x}, in a row {in_a_row:#x}", tree[0]);
    eprintln!("ran on the hardware device: the sum {:#x} of the console's tree", tree[0]);
}

/// "Some lane is left" of a mask operation as a number: an upscaler's programs wait for
/// other groups in a loop that ends when every lane saw its flag, or after enough rounds:
/// both tests become -1 or 0 and SCC of `timeout | ~waiting` ends it.
#[test]
fn some_lane_of_a_mask_is_a_number_the_whole_wave_agrees_on() {
    let native = native(&[
        0xD765_0001,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xD766_0001,
        0x0002_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
        0x7D84_0200, // v_cmp_eq_u32 vcc, s0, v1
        0x8792_7E6A, // s_and_b64 s[18:19], vcc, exec
        0x8592_80C1, // s_cselect_b64 s[18:19], -1, 0
        0xBF09_8501, // s_cmp_ge_u32 s1, 5
        0x8594_80C1, // s_cselect_b64 s[20:21], -1, 0
        0x8B92_1214, // s_orn2_b64 s[18:19], s[20:21], s[18:19]
        0x8506_8081, // s_cselect_b32 s6, 1, 0
        0x7E04_0206, // v_mov_b32 v2, s6
        0xE070_0000,
        0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
    ]);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = on_64_lanes(&native, &p);
    // (lane s0 waits, if there is one; s1 rounds)
    for (wait, rounds, done) in [(0, 0, 0), (37, 4, 0), (63, 4, 0), (64, 0, 1), (37, 5, 1), (64, 9, 1)] {
        let Some(out) = dispatched(&shader, &[wait, rounds]) else {
            return;
        };
        assert_eq!(out, done, "lane {wait} after {rounds} rounds");
    }
}

/// `native` for a host of 64-lane waves.
fn on_64_lanes(native: &NativeProgram, p: &ir::Program) -> HostShader {
    let st = structure::structure(p).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(64));
    let lowered = lower::lower(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered.expect("lower");
    assert_eq!(lowered.wave_size, Some(64));
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    shader
}

/// Dword 0 of the UAV after `shader` ran with root constants `constants`; none without a
/// device that takes it.
fn dispatched(shader: &HostShader, constants: &[u32]) -> Option<u32> {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let (root, pso) = match host.compute_pipeline(shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 64?): {e}; not run");
            return None;
        }
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if u.root == RootType::Constants {
            ud[u.index as usize] = constants.get(u.dword as usize).copied().unwrap_or(0);
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0][0])
}

/// The same sum inside `if (t >= s0) { ... }` on a host of 64-lane waves: the lanes below s0
/// are elsewhere, and count as +0 in the console's tree.
#[test]
fn a_sum_of_halves_where_not_every_lane_runs_on_a_wave_of_64() {
    let mut words = vec![
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
        0x7D86_0000, // v_cmp_le_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | 23, // s_cbranch_execz to the restore of EXEC
    ];
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = on_64_lanes(&native, &p);
    let wide = |h: u16| match h {
        0 => 0.0,
        h => f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13),
    };
    let narrow = |f: f32| {
        if f == 0.0 {
            return 0;
        }
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    for from in [0u32, 1, 5, 31, 32, 37, 63] {
        let mut tree: Vec<u16> = (0..64u16).map(|t| if u32::from(t) < from { 0 } else { 0x3C00 + 37 * t }).collect();
        while tree.len() > 1 {
            tree = tree.chunks(2).map(|c| narrow(wide(c[0]) + wide(c[1]))).collect();
        }
        let Some(out) = dispatched(&shader, &[from]) else {
            return;
        };
        assert_eq!(out, u32::from(tree[0]), "lanes from {from}");
    }
}

/// The console's 16-bit wave sum where the lanes at or past s0 have left the program (a
/// thread past the end of the data): on the console they add +0, and after each step of the
/// tree they hold their run's partial sum all the same. On a host of 64-lane waves (AMD) the
/// lanes that are here read each partner run's sum from a lane of it that is here.
#[test]
fn a_sum_of_halves_where_lanes_have_left_is_the_consoles_tree_bit_for_bit() {
    let mut words = vec![
        0x7DA8_0000, // v_cmpx_gt_u32 exec, s0, v0: the lanes below s0 stay
        0, // s_cbranch_execz to the end (filled in below)
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
    ];
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    // past every word after it, to the program's end
    words[1] = 0xBF88_0000 | (words.len() as u32 - 2);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered_on(&native, &p, &HashSet::new(), 64).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let wide = |h: u16| {
        if h == 0 {
            0.0
        } else {
            f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13)
        }
    };
    let narrow = |f: f32| {
        if f == 0.0 {
            return 0;
        }
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    let add = |a: u16, b: u16| narrow(wide(a) + wide(b));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = false;
    for stay in [64u32, 63, 40, 33, 32, 17, 5, 1] {
        let terms: Vec<u16> = (0..64u32)
            .map(|t| if t < stay { (0x3C00 + 37 * t) as u16 } else { 0 })
            .collect();
        let mut tree = terms.clone();
        while tree.len() > 1 {
            tree = tree.chunks(2).map(|c| add(c[0], c[1])).collect();
        }
        let Some(got) = on_the_card(&shader, [stay, 0]) else {
            return;
        };
        ran = true;
        // (the high half is lane 0's term's: zero)
        assert_eq!(got, u32::from(tree[0]), "{stay} lanes stay: got {got:#x}, the console's tree {:#x}", tree[0]);
    }
    if ran {
        eprintln!("ran on the hardware device: the console's tree with lanes gone, in every case");
    }
}

/// One `v_add_f16` whose exact result lies between two halves: 1 + 3/1024 (0x3C03) plus 2
/// (0x4000) is 3 + 1.5 steps of that range, which the console rounds up to 0x4202. The
/// host's `f32tof16` may give 0x4201 (toward zero); with `VICTORY_F16_NEAREST=1` the
/// translation gives the console's whatever the host does.
#[test]
fn a_16_bit_sum_rounds_to_nearest_when_asked_to() {
    let words = [
        0x7E0E_02FF,
        0x0000_3C03, // v_mov_b32 v7, 0x3c03
        0x7E0C_02FF,
        0x0000_4000, // v_mov_b32 v6, 0x4000
        0x6400_0D07, // v_add_f16 v0, v7, v6
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert!(p.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == "v_add_f16"));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for nearest in [false, true] {
        let was = lower::TEST_F16_NEAREST.replace(Some(nearest));
        let shader = lowered(&native, &p, &HashSet::new());
        lower::TEST_F16_NEAREST.set(was);
        let shader = shader.expect("lower");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        let Ok(host) = Host::new(false) else {
            eprintln!("no SM 6.6 hardware device; not run");
            return;
        };
        let Ok((root, pso)) = host.compute_pipeline(&shader) else {
            eprintln!("the hardware device does not take this program; not run");
            return;
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        let got = out[0][0] & 0xFFFF;
        eprintln!("v_add_f16 0x3c03 + 0x4000 on the hardware device, nearest {nearest}: {got:#x}");
        if nearest {
            assert_eq!(got, 0x4202);
        } else {
            assert!(got == 0x4201 || got == 0x4202, "{got:#x}");
        }
    }
}

#[test]
fn a_wave_or_inside_a_lane_branch_needs_the_branch_wave_wide() {
    for (skip, name) in [(0xBF88_0000, "s_cbranch_execz"), (0xBF84_0000, "s_cbranch_scc0")] {
        a_wave_or_inside(skip, name);
    }
}

fn a_wave_or_inside(skip: u32, name: &str) {
    let native = program(skip);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == name))
        .expect("the branch");
    // per lane, the two host waves cannot meet inside the branch
    lower::take_needs();
    let per_lane = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a wave reduction where not every lane runs"),
        "{:?}",
        per_lane.err()
    );
    // ... and the lowering names the block, around which that branch is the one to widen
    let needs = lower::take_needs();
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&p, &st, &needs), Some(vec![branch]));
    // (taken, past the body, when every lane's bit is clear)
    assert_eq!(st.wave_any[branch], Some(false));
    // wave-wide, every lane runs the reduction (EXEC stays a guard on what it does there)
    let wide = HashSet::from([branch]);
    let st = structure::structure_wide(&p, &wide).expect("structure");
    let inside = match p.blocks[branch].exit {
        ir::Exit::Branch { not_taken, .. } => not_taken,
        _ => unreachable!(),
    };
    assert!(st.guards[inside].iter().any(Option::is_some));
    let shader = lowered(&native, &p, &wide).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // On a GPU that takes waves of 32 (two host waves for the console's one): the OR is of
    // both halves, whichever half's lanes take the branch.
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    // (threads below s0 take the branch; thread t gives bit t >> 1)
    for (below, expected) in [(64u32, u32::MAX), (40, 0x000F_FFFF), (33, 0x0001_FFFF), (10, 0x1F), (1, 1)] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0, 0) = (u.root, u.slot, u.dword) {
                ud[u.index as usize] = below;
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        assert_eq!(out[0][0], expected, "{name}: {below} threads in the branch");
    }
    eprintln!("ran on the hardware device ({name}): the OR of both halves in every case");
}

/// Runs `shader` on the hardware device with the root constants `s0`, `s1` and gives dword 0
/// of the UAV; None (and a line) without a device that takes it.
fn on_the_card(shader: &HostShader, constants: [u32; 2]) -> Option<u32> {
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let Ok((root, pso)) = host.compute_pipeline(shader) else {
        eprintln!("the hardware device does not take this program; not run");
        return None;
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if let (RootType::Constants, 0, d @ 0..=1) = (u.root, u.slot, u.dword) {
            ud[u.index as usize] = constants[d as usize];
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0][0])
}

/// A 32-lane console wave. A register holds a lane mask on one path (the lanes below s0)
/// and a number on the other, and is read as a number after the join, as the trace programs
/// keep their lanes' masks and their node numbers on one stack
/// (`deferred_tiled:CS_LaserLightShadowRaytracing`, s46 at 0x104, 0x75c and 0x188). The
/// mask arrives as the ballot of its lanes.
#[test]
fn a_lane_mask_joined_with_a_number_is_read_as_the_number_it_is() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE94_036A, // s_mov_b32 s20, vcc_lo
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0xBF85_0001, // s_cbranch_scc1 over the next
        0xBE94_0385, // s_mov_b32 s20, 5
        0x7E00_0214, // v_mov_b32 v0, s20
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (below, other, expected) in [(32u32, 0u32, u32::MAX), (10, 0, 0x3FF), (0, 0, 0), (10, 1, 5)] {
        let Some(got) = on_the_card(&shader, [below, other]) else { return };
        assert_eq!(got, expected, "{below} lanes in the mask, s1 = {other}");
    }
    eprintln!("ran on the hardware device: the mask's bits, or the number");
}

/// A 32-lane console wave. `if (t < s0) { ... SCC = (s1 == 7) }` and a branch on SCC after
/// the join: the skip brings the SCC of `s_and_saveexec` ("some lane is left") along
/// (`rtdirectionalshadows:CS_RTShadowTrace32HQ_TiledFarOnly`, 0x360-0x39c). On the console
/// the skip is taken by the wave, so with some lane inside every lane sees the inner test.
/// A lane that skipped on its own would see "some lane is left" instead: refused per lane,
/// right with the branch taken wave-wide. Lane 31 stores what it saw.
#[test]
fn scc_of_a_mask_operation_joined_with_a_scalar_test_needs_the_skip_wave_wide() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE8D_3C6A, // s_and_saveexec_b32 s13, vcc_lo
        0xBF88_0001, // s_cbranch_execz over the next
        0xBF06_8701, // s_cmp_eq_u32 s1, 7
        0xBEFE_030D, // s_mov_b32 exec_lo, s13
        0xBF85_0002, // s_cbranch_scc1 to "seven"
        0x7E0A_0281, // v_mov_b32 v5, 1
        0xBF82_0001, // s_branch over the next
        0x7E0A_0282, // seven: v_mov_b32 v5, 2
        0x7DA4_009F, // v_cmpx_eq_u32 exec_lo, 31, v0
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 5 << 8, // buffer_store_dword v5, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz"))
        .expect("the skip");
    lower::take_needs();
    let per_lane = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a lane mask read as data"),
        "{:?}",
        per_lane.err()
    );
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&p, &st, &lower::take_needs()), Some(vec![branch]));
    let shader = lowered(&native, &p, &HashSet::from([branch])).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // (lanes below s0 inside, s1) -> what lane 31 stores: 2 if SCC was set at the branch
    for (below, s1, expected) in [(0u32, 7u32, 1u32), (10, 7, 2), (10, 3, 1), (32, 3, 1), (32, 7, 2)] {
        let Some(got) = on_the_card(&shader, [below, s1]) else { return };
        assert_eq!(got, expected, "{below} lanes inside, s1 = {s1}");
    }
    eprintln!("ran on the hardware device: the inner test's SCC for every lane once some lane is inside");
}

/// A dispatch counted in threads: of the last group only the lanes below the
/// count store (after DexNom/VIctory bc3cd4b0).
#[test]
fn the_lanes_past_a_count_of_threads_do_not_run() {
    // Each lane that runs adds 1 to counter[local x].
    let native = native(&[
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x7e04_0281, // v_mov_b32 v2, 1
        0xe0c8_1000, 0x8002_0201, // buffer_atomic_add v2, v1, s[8:11], 0 offen
    ]);
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let shader = lowered_counted(&native, &p, &HashSet::new(), 64, true).unwrap();
    let limit = shader
        .user_data
        .iter()
        .find(|u| u.root == RootType::Other(super::USER_DISPATCH_THREADS_X))
        .unwrap();
    assert_eq!((limit.slot, limit.dword), (0, 64));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(true) else { return };
    let Ok((root, pso)) = host.compute_pipeline(&shader) else { return };
    for count in [0u32, 1, 7, 63, 64, 65, 74, 77, 127, 128] {
        let mut constants = vec![0; shader.user_data_dwords() as usize];
        constants[limit.index as usize] = count;
        let result = host
            .dispatch(&root, &pso, &Dispatch {
                roots: vec![(0, Root::Constants(constants))],
                views: &[View::RawUav(68)],
                samplers: &[],
                groups: [2, 1, 1],
            })
            .unwrap();
        let active = if count == 0 { 128 } else { count };
        for (i, &word) in result[0].iter().enumerate().take(64) {
            let i = i as u32;
            assert_eq!(word, u32::from(i < active) + u32::from(i + 64 < active), "count {count}, word {i}");
        }
    }
}

/// The wave size a lowering of `native` at a host of 32-lane waves asks for, and the shader.
fn lowered_with_wave(
    native: &NativeProgram,
    p: &ir::Program,
    wide: &HashSet<usize>,
) -> (Option<u32>, HostShader) {
    let st = structure::structure_wide(p, wide).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let lowered = lower::lower(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered.expect("lower");
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
    };
    (lowered.wave_size, shader)
}

/// Two console waves in a group of 128 threads, each run as two host waves of 32. Lane t goes
/// round a per-lane loop (t >> 4) + 1 times: it writes its sum to LDS and adds that of lane
/// t ^ 63 (in the other host wave of its console wave) with no barrier between, as one console
/// wave may; after the loop every lane adds lane 63's sum (`v_readlane_b32`). The loop's back
/// edge is taken as the console takes it, by each console wave as a whole, and the two console
/// waves go round 4 and 8 times: their host waves meet per console wave
/// ([`lower::with_pair_meetings`]). A group barrier in the loop would wait for the threads of
/// the console wave that left it (`CS_DefragHeap_ComputeRelocations`, groups of 128, whose
/// console waves walk a heap each its own way).
#[test]
fn console_waves_of_one_group_meet_on_their_own_in_loops_of_their_own() {
    let words = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0: this lane's LDS dword
        0x3A06_00BF, // v_xor_b32 v3, 63, v0
        0x3406_0682, // v_lshlrev_b32 v3, 2, v3: the partner lane's (other half, same wave)
        0x4A04_0000, // v_add_nc_u32 v2, s0, v0: the sum starts at s0 + t
        0x2C0E_0084, // v_lshrrev_b32 v7, 4, v0
        0x4A0E_0E81, // v_add_nc_u32 v7, 1, v7: rounds (t >> 4) + 1
        0x7E0A_0280, // v_mov_b32 v5, 0
        0xBE8E_047E, // s_mov_b64 s[14:15], exec
        0xD834_0000,
        0x0000_0201, // loop: ds_write_b32 v1, v2
        0xD8D8_0000,
        0x0400_0003, // ds_read_b32 v4, v3
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x4A04_0902, // v_add_nc_u32 v2, v2, v4
        0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
        0x7DA8_0B07, // v_cmpx_gt_u32 exec, v7, v5: the lanes with rounds left
        0xBF89_FFF7, // s_cbranch_execnz loop
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
        0xD760_0007,
        0x0001_7F02, // v_readlane_b32 s7, v2, 63
        0x4A04_0407, // v_add_nc_u32 v2, s7, v2
        0xE070_1000,
        0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
    ];
    let mut native = native_of(&words, true, 128);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15; // 512 bytes of LDS
    }
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let back = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execnz"))
        .expect("the back edge");
    // per lane, the loop's LDS write and read stand where not every lane runs: still 64 lanes,
    // and the lowering names the loop
    lower::take_needs();
    let (wave, _) = lower::with_pair_meetings(|| lowered_with_wave(&native, &p, &HashSet::new()));
    assert_eq!(wave, Some(64));
    let needs = lower::take_needs();
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::with_pair_meetings(|| lower::branches_around(&p, &st, &needs)), Some(vec![back]));
    // the back edge taken per console wave: waves of 32, meeting per console wave
    let wide = HashSet::from([back]);
    let (wave, shader) = lower::with_pair_meetings(|| lowered_with_wave(&native, &p, &wide));
    assert_eq!(wave, Some(32));
    assert!(lower::take_needs().is_empty());
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // the console: each wave's lanes in step, writes before reads
    let console = |s0: u32| {
        let mut out = [0u32; 128];
        let mut lds = [0u32; 128];
        for w in 0..2u32 {
            let lanes = 64 * w..64 * w + 64;
            let mut sum: Vec<u32> = lanes.clone().map(|t| s0.wrapping_add(t)).collect();
            for round in 0..8 {
                let on: Vec<u32> = lanes.clone().filter(|t| round < (t >> 4) + 1).collect();
                if on.is_empty() {
                    break;
                }
                for &t in &on {
                    lds[t as usize] = sum[(t - 64 * w) as usize];
                }
                for &t in &on {
                    let k = (t - 64 * w) as usize;
                    sum[k] = sum[k].wrapping_add(lds[(t ^ 63) as usize]);
                }
            }
            let last = sum[63];
            for t in lanes {
                out[t as usize] = sum[(t - 64 * w) as usize].wrapping_add(last);
            }
        }
        out
    };
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program: {e}; not run");
            return;
        }
    };
    for s0 in [0u32, 1000, 0xFFFF_FF00] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0, 0) = (u.root, u.slot, u.dword) {
                ud[u.index as usize] = s0;
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(128)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        let want = console(s0);
        assert_eq!(&out[0][..128], &want[..], "s0 = {s0:#x}");
    }
    eprintln!("ran on the hardware device: both console waves' loops, as the console runs them");
}

/// Which LDS accesses need the host waves of their console wave to meet
/// ([`lower::LdsOrder`]): before a barrier a lane writes its dword and reads it back (the
/// order counts); after it the lanes read and add with atomics only (it does not: a read
/// there may see another lane's atomic, so it is not taken as alike in every lane).
#[test]
fn lds_accesses_after_the_last_plain_write_need_no_meeting() {
    let words = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xD834_0000,
        0x0000_0001, // ds_write_b32 v1, v0
        0xD8D8_0004,
        0x0400_0001, // ds_read_b32 v4, v1 offset:4 (reads neighbor lane's dword)
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        0xD8D8_0004,
        0x0500_0001, // ds_read_b32 v5, v1 offset:4
        0xD800_0000,
        0x0000_0001, // ds_add_u32 v1, v0
    ];
    let mut native = native_of(&words, true, 128);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15;
    }
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let order = lower::lds_order(&p, &st, &native);
    let name = |&(b, i): &(usize, usize)| (p.blocks[b].insts[i].name(), p.blocks[b].insts[i].machine.offset);
    let mut unordered: Vec<_> = order.unordered.iter().map(name).collect();
    unordered.sort_unstable_by_key(|x| x.1);
    let unstable: Vec<_> = order.unstable.iter().map(name).collect();
    assert_eq!(unordered.iter().map(|x| x.0).collect::<Vec<_>>(), ["ds_read_b32", "ds_add_u32"]);
    assert_eq!(unstable.iter().map(|x| x.0).collect::<Vec<_>>(), ["ds_read_b32"]);
    assert!(unordered[0].1 > 0x10, "the read after the barrier");
}

/// A console wave32 program with console lanes (`v_mbcnt`) in a 32 x 2 group: thread (x, y)
/// stores 1 at dword 32y + x. Every dword must be written once: the host's relabelled thread
/// ids are a bijection of the group. A 32-lane host need not give a host wave a 32-aligned run
/// of flat ids (2-D groups are filled from 16 x 2 tiles on NVIDIA and RDNA), so the first flat
/// id of a wave rounded down gave two waves the same ids (issue #1243); the waves now take
/// their threads from a group counter. With `VICTORY_THREAD_TICKET=0` (the old rounding) the
/// count of dwords written is printed, not checked: it depends on the card.
#[test]
fn the_console_threads_of_a_two_dimensional_group_are_each_given_once() {
    let words = [
        0xD765_0003, // v_mbcnt_lo_u32_b32 v3, exec_lo, 0
        0x0001_007E,
        0x3408_0285, // v_lshlrev_b32 v4, 5, v1
        0x4A08_0104, // v_add_nc_u32 v4, v4, v0
        0x3408_0882, // v_lshlrev_b32 v4, 2, v4
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 5 << 8 | 4, // buffer_store_dword v5, v4, s[8:11], 0 offen
    ];
    let mut native = native_of(&words, false, 64);
    native.io = StageIo::Cs(ComputeIo {
        rsrc2: 5 << 1 | 1 << 11, // 5 user SGPRs, thread ids x and y in v0, v1
        threads: [32, 2, 1],
    });
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let lower_with = |ticket: bool| {
        // SAFETY: tests that read this switch hold ONE_AT_A_TIME
        unsafe { std::env::set_var("VICTORY_THREAD_TICKET", if ticket { "1" } else { "0" }) };
        let shader = lowered_on(&native, &p, &HashSet::new(), 32);
        unsafe { std::env::remove_var("VICTORY_THREAD_TICKET") };
        shader.expect("lower")
    };
    let shader = lower_with(true);
    let old = lower_with(false);
    assert_ne!(shader.dxil, old.dxil, "the counter is used for a group of two host waves");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let run = |shader: &HostShader| -> Option<Vec<u32>> {
        let (root, pso) = match host.compute_pipeline(shader) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("the hardware device does not take this program: {e}; not run");
                return None;
            }
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(64)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        Some(out[0][..64].to_vec())
    };
    let Some(got) = run(&shader) else { return };
    let missing: Vec<usize> = (0..64).filter(|&i| got[i] != 1).collect();
    assert!(missing.is_empty(), "dwords not written once: {missing:?}");
    if let Some(before) = run(&old) {
        let written = before.iter().filter(|&&d| d == 1).count();
        eprintln!("the old rounding on this device: {written} of 64 dwords written");
    }
    eprintln!("ran on the hardware device: 64 of 64 console threads, each once");
}

/// LDS reads and writes inside a barrier piece where every LDS access is
/// provably guarded by `v0 == 0` in a 1-D `[N, 1, 1]` compute group run in at
/// most one thread of the whole group, so they need no inter-wave meeting
/// (`unordered`). In a 2-D group `[64, 2, 1]`, `v0 == 0` holds in two threads
/// (`(0, 0)` and `(0, 1)`), so the exact same code must remain ordered.
#[test]
fn lds_accesses_guarded_by_thread_zero_in_1d_group_need_no_meeting() {
    let words = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0004, // s_cbranch_execz +4 (over the two ds ops)
        0xD8D8_0004,
        0x0400_0001, // ds_read_b32 v4, v1 offset:4
        0xD834_0000,
        0x0000_0401, // ds_write_b32 v1, v4
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        0xD834_0000,
        0x0000_0001, // ds_write_b32 v1, v0
        0xD8D8_0004,
        0x0500_0001, // ds_read_b32 v5, v1 offset:4
    ];
    let mut native_1d = native_of(&words, true, 128);
    if let StageIo::Cs(cs) = &mut native_1d.io {
        cs.rsrc2 |= 1 << 15;
    }
    let p = ir::build(&native_1d.code, native_1d.wave64, native_1d.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let order_1d = lower::lds_order(&p, &st, &native_1d);
    let names = |order: &lower::LdsOrder| {
        let mut v: Vec<_> = order
            .unordered
            .iter()
            .map(|&(b, i)| (p.blocks[b].insts[i].name(), p.blocks[b].insts[i].machine.offset))
            .collect();
        v.sort_unstable_by_key(|x| x.1);
        v
    };
    let u1 = names(&order_1d);
    assert_eq!(
        u1.iter().map(|x| x.0).collect::<Vec<_>>(),
        ["ds_read_b32", "ds_write_b32"],
        "1-D thread-0-only piece is unordered; post-barrier multi-thread piece stays ordered"
    );
    assert!(order_1d.unstable.is_empty());

    // In a 2-D group, v0 == 0 matches multiple threads (one per y), so nothing
    // may be marked unordered.
    let mut native_2d = native_1d;
    if let StageIo::Cs(cs) = &mut native_2d.io {
        cs.threads = [64, 2, 1];
    }
    let order_2d = lower::lds_order(&p, &st, &native_2d);
    assert!(
        order_2d.unordered.is_empty(),
        "2-D group must NOT treat v0 == 0 as single-thread: {:?}",
        names(&order_2d)
    );
}

/// The wave-size-independent allocation idiom (`s_bcnt1_i32_b64` + `s_ff1_i32_b64`
/// + first-lane atomic add + `v_readfirstlane_b32` + `v_mbcnt`) is also valid
/// when reserving slots from an LDS atomic counter (`ds_add_rtn_u32`), as in
/// meshlet triangle collection shaders.
#[test]
fn wave_local_accepts_ds_add_rtn_u32_reservation() {
    let words = [
        0xD765_0001,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0xD766_0001,
        0x0002_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
        0xBE86_107E, // s_bcnt1_i32_b64 s6, exec
        0xBE87_147E, // s_ff1_i32_b64 s7, exec
        0x7D84_0207, // v_cmp_eq_u32 vcc, s7, v1
        0x7E04_0206, // v_mov_b32 v2, s6
        0x7E06_0280, // v_mov_b32 v3, 0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xD880_0000,
        0x0400_0203, // ds_add_rtn_u32 v4, v3, v2
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x7E1C_0504, // v_readfirstlane_b32 s14, v4
        0xD765_0005,
        0x0001_007E, // v_mbcnt_lo_u32_b32 v5, exec_lo, 0
        0xD766_0005,
        0x0002_0A7F, // v_mbcnt_hi_u32_b32 v5, exec_hi, v5
        0x4A0A_0A0E, // v_add_nc_u32 v5, s14, v5
        0x340C_0082, // v_lshlrev_b32 v6, 2, v0
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 5 << 8 | 6, // buffer_store_dword v5, v6, s[8:11], 0 offen
    ];
    let mut native = native_of(&words, true, 1024);
    if let StageIo::Cs(cs) = &mut native.io {
        // Full 32 KiB LDS (64 * 512 B = 8,192 dwords) to also cover the TGSM cap.
        cs.rsrc2 |= 64 << 15;
    }
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    lower::wave_local(&p, &st).expect("ds_add_rtn_u32 reservation should satisfy wave_local");
    let shader = lower::with_local_waves(|| lowered_on(&native, &p, &HashSet::new(), 32))
        .expect("local-wave lowering with 32 KiB LDS should succeed");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }

    // Negative check: the same wave total written to LDS via a plain ds_write_b32
    // (not an atomic reservation) must be rejected by wave_local.
    let mut bad = words;
    bad[10] = 0xD834_0000; // ds_write_b32 v3, v2
    bad[11] = 0x0000_0203;
    let bad_native = native_of(&bad, true, 1024);
    let bp = ir::build(&bad_native.code, bad_native.wave64, bad_native.vgprs).expect("ir::build");
    let bst = structure::structure(&bp).expect("structure");
    assert!(
        lower::wave_local(&bp, &bst).is_err(),
        "plain ds_write_b32 of wave total must be rejected by wave_local"
    );
}

/// Opt W4a & W4b: in a 1-D group, LDS accesses confined to `v0 < 32` (single
/// lower host wave) or touching strictly thread-private slices `v0 << 2`
/// (`offset + width <= 4`) need no inter-wave meeting (`unordered`), whereas
/// reading a neighbor lane (`offset:4`) stays strictly ordered.
#[test]
fn lds_disjoint_per_thread_and_single_half_slices_need_no_meeting() {
    // 1. Thread-private slice: every lane writes and reads only its own `v0 << 2`.
    let private_words = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xD834_0000,
        0x0000_0001, // ds_write_b32 v1, v0
        0xD8D8_0000,
        0x0400_0001, // ds_read_b32 v4, v1
    ];
    let mut native = native_of(&private_words, true, 128);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 1 << 15;
    }
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let order = lower::lds_order(&p, &st, &native);
    assert_eq!(
        order.unordered.len(),
        2,
        "thread-private `v0 << 2` write+read should both be unordered"
    );

    // 2. Single lower host wave (`v0 < 32`, `v_cmp_gt_u32 vcc, 32, v0`): even
    //    cross-lane reads (`offset:4`) stay within host wave 0 (lockstep).
    let lo_half_words = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x7D88_00A0, // v_cmp_gt_u32 vcc, 32, v0 (Const(128 + 32 = 160 = 0xA0))
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0004, // s_cbranch_execz +4
        0xD834_0000,
        0x0000_0001, // ds_write_b32 v1, v0
        0xD8D8_0004,
        0x0400_0001, // ds_read_b32 v4, v1 offset:4
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ];
    let mut lo_native = native_of(&lo_half_words, true, 128);
    if let StageIo::Cs(cs) = &mut lo_native.io {
        cs.rsrc2 |= 1 << 15;
    }
    let lp = ir::build(&lo_native.code, lo_native.wave64, lo_native.vgprs).expect("ir::build");
    let lst = structure::structure(&lp).expect("structure");
    let lo_order = lower::lds_order(&lp, &lst, &lo_native);
    assert_eq!(
        lo_order.unordered.len(),
        2,
        "single-half `v0 < 32` LDS piece should be unordered"
    );
}

/// Opt W1b: `v_writelane_b32` writing a wave-uniform scalar into a constant
/// VGPR lane followed by `v_readlane_b32` of that same SSA value and lane
/// records a provable spill-forwarding entry, while overwriting the VGPR with
/// a non-copy instruction clears it.
#[test]
fn writelane_readlane_spill_forwards_scalar_without_barrier() {
    let words = [
        0x7E04_0300, // v_mov_b32 v2, v0 (mixed-use VGPR so ir::build keeps v_writelane_b32)
        0xD761_0002,
        0x0001_0A00, // v_writelane_b32 v2, s0, 5 (src0=s0, src1=Const(128+5=0x85))
        0xD760_0006,
        0x0001_0B02, // v_readlane_b32 s6, v2, 5 (src0=v2=0x102, src1=0x85)
        0x7E06_0206, // v_mov_b32 v3, s6
        0x4A06_0702, // v_add_nc_u32 v3, v2, v3 (v2 read as a vector too, so ir::build cannot park it)
        0x3408_0082, // v_lshlrev_b32 v4, 2, v0
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 3 << 8 | 4, // buffer_store_dword v3, v4, s[8:11], 0 offen
    ];
    let native = native_of(&words, true, 64);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let all = vec![true; p.blocks.len()];
    let spills = lower::wave_opt::compute_writelane_spills(&p, &st, &all);
    let wl = p
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .find(|i| i.name() == "v_writelane_b32")
        .expect("v_writelane_b32");
    let v2_val = wl.write(crate::ir::Reg::V(2)).expect("v2 written");
    let s0_val = wl.read(crate::ir::Reg::S(0)).expect("s0 read");
    assert_eq!(
        spills.get(v2_val, 5),
        Some(lower::wave_opt::SpillSrc::Scalar(s0_val)),
        "v_writelane_b32 into constant lane 5 should record scalar spill"
    );
    assert_eq!(spills.get(v2_val, 6), None, "other lanes must not be forwarded");

    // Lowering to wave32 must succeed and validate cleanly.
    let shader = lowered_on(&native, &p, &HashSet::new(), 32).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
}

/// Static CFG safety gate (`wave_verify::verify_wide_safe`): accepts safe
/// forward widening in a 64-thread group, rejects `host_wide` conflicts,
/// rejects downgraded `s_barrier`, and enforces the multi-wave budget.
#[test]
fn wave_verify_accepts_safe_forward_and_rejects_unsafe_or_overbudget() {
    let words = [
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0001, // s_cbranch_execz +1
        0x7E02_0281, // v_mov_b32 v1, 1
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ];
    let native = native_of(&words, true, 64);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch_b = p
        .blocks
        .iter()
        .position(|b| matches!(b.exit, crate::ir::Exit::Branch { .. }))
        .expect("branch block");
    let wide: HashSet<usize> = [branch_b].into_iter().collect();
    let st = structure::structure_wide(&p, &wide).expect("structure_wide");

    // 1. Safe forward widening in group=64 passes.
    let stats = lower::wave_verify::verify_wide_safe(&p, &st, &wide, 64, false)
        .expect("safe forward widening in 64-thread group should pass");
    assert_eq!(stats.total_wide, 1);
    assert_eq!(stats.back_edges, 0);

    // 2. Mixing per-host-wave `host_wide` loop exit with barriers is rejected.
    let mut bad_host = st.clone();
    bad_host.host_wide.insert(branch_b);
    assert!(
        lower::wave_verify::verify_wide_safe(&p, &bad_host, &wide, 64, false).is_err(),
        "non-empty host_wide must be rejected"
    );

    // 3. An `s_barrier` inside a widened branch of a multi-wave (`group > 64`)
    //    group is downgraded to fence_only and must be rejected.
    let bar_words = [
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0001, // s_cbranch_execz +1
        0xBF8A_0000, // s_barrier (inside widened branch!)
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ];
    let bar_native = native_of(&bar_words, true, 128);
    let bp = ir::build(&bar_native.code, bar_native.wave64, bar_native.vgprs).expect("ir::build");
    let b_branch = bp
        .blocks
        .iter()
        .position(|b| matches!(b.exit, crate::ir::Exit::Branch { .. }))
        .expect("branch");
    let b_wide: HashSet<usize> = [b_branch].into_iter().collect();
    let bst = structure::structure_wide(&bp, &b_wide).expect("structure_wide");
    assert!(
        lower::wave_verify::verify_wide_safe(&bp, &bst, &b_wide, 128, true).is_err(),
        "s_barrier inside widened multi-wave branch must be rejected"
    );
}

/// Group-uniform LDS read proof (`wave_opt::group_uniform_values`):
/// - Positive: a constant-address `ds_read_b32` after an all-group `s_barrier`
///   with only a disjoint constant-address LDS write in between proves the
///   derived `v_cmp_gt_u32` + `s_cbranch_vccnz` branch group-uniform, keeping
///   an inner `s_barrier` safe in a 512-thread group with zero widening.
/// - Negative: an overlapping write, a dynamic-address write, or a missing
///   preceding `s_barrier` must all refuse to mark the branch group-uniform.
#[test]
fn group_uniform_lds_branch_preserves_barrier_and_rejects_aliased_writes() {
    // 1. Positive: write offset 4096 (0x1000) after s_barrier, read offset 4104 (0x1008).
    let good_words = [
        0x7E06_0280, // v_mov_b32 v3, 0
        0x7E08_0281, // v_mov_b32 v4, 1
        0xD800_1008, 0x0000_0403, // ds_add_u32 v3, v4 offset:4104
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier (all-group!)
        0xD834_1000, 0x0000_0403, // ds_write_b32 v3(=0), v4 offset:4096 (disjoint!)
        0xD8D8_1008, 0x0300_0003, // ds_read_b32 v3, v3(=0) offset:4104
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7D88_0682, // v_cmp_gt_u32 vcc, 2, v3
        0xBF87_0001, // s_cbranch_vccnz +1 (skips inner s_barrier)
        0xBF8A_0000, // s_barrier (inside group-uniform branch!)
        0x7E0A_0281, // v_mov_b32 v5, 1
    ];
    let mut native = native_of(&good_words, true, 512);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 |= 16 << 15; // 8 KiB LDS
    }
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let stats = lower::wave_verify::verify_wide_safe(&p, &st, &HashSet::new(), 512, true)
        .expect("group-uniform LDS branch must keep inner s_barrier safe with zero widening");
    assert_eq!(stats.total_wide, 0);

    // 2. Negative: overlapping write to offset 4104 after s_barrier must be rejected.
    let mut alias_words = good_words;
    alias_words[6] = 0xD834_1008; // ds_write_b32 v3(=0), v4 offset:4104 (aliases read!)
    let alias_native = native_of(&alias_words, true, 512);
    let ap = ir::build(&alias_native.code, alias_native.wave64, alias_native.vgprs).expect("ir");
    let ast = structure::structure(&ap).expect("st");
    assert!(
        lower::wave_verify::verify_wide_safe(&ap, &ast, &HashSet::new(), 512, true).is_err(),
        "overlapping LDS write after barrier must reject group-uniform proof"
    );

    // 3. Negative: dynamic-address write (addr = v0) after s_barrier must be rejected.
    let mut dyn_words = good_words;
    dyn_words[7] = 0x0000_0400; // ds_write_b32 v0, v4 offset:4096 (dynamic addr!)
    let dyn_native = native_of(&dyn_words, true, 512);
    let dp = ir::build(&dyn_native.code, dyn_native.wave64, dyn_native.vgprs).expect("ir");
    let dst = structure::structure(&dp).expect("st");
    assert!(
        lower::wave_verify::verify_wide_safe(&dp, &dst, &HashSet::new(), 512, true).is_err(),
        "dynamic-address LDS write after barrier must reject group-uniform proof"
    );

    // 4. Negative: missing s_barrier before ds_read_b32 must be rejected.
    let mut nobar_words = good_words;
    nobar_words[5] = 0xBF80_0000; // replace s_barrier with s_nop
    let nobar_native = native_of(&nobar_words, true, 512);
    let np = ir::build(&nobar_native.code, nobar_native.wave64, nobar_native.vgprs).expect("ir");
    let nst = structure::structure(&np).expect("st");
    assert!(
        lower::wave_verify::verify_wide_safe(&np, &nst, &HashSet::new(), 512, true).is_err(),
        "ds_read_b32 without preceding s_barrier must reject group-uniform proof"
    );

    // 5. Positive: guarded constant-address disjoint write (same guard on addr
    //    mov and ds_write_b32, as produced by `ir::without_skips`) still proves
    //    the subsequent unguarded `ds_read_b32` group-uniform.
    let guarded_words = [
        0x7E06_0280, // v_mov_b32 v3, 0
        0x7E08_0281, // v_mov_b32 v4, 1
        0xD800_1008, 0x0000_0403, // ds_add_u32 v3, v4 offset:4104
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE94_246A, // s_and_saveexec_b64 s[20:21], vcc
        0x7E06_0280, // v_mov_b32 v3, 0 (guarded!)
        0xD834_1000, 0x0000_0403, // ds_write_b32 v3, v4 offset:4096 (same guard, disjoint!)
        0xBEFE_0414, // s_mov_b64 exec, s[20:21]
        0x7E06_0280, // v_mov_b32 v3, 0 (unguarded!)
        0xD8D8_1008, 0x0300_0003, // ds_read_b32 v3, v3 offset:4104
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7D88_0682, // v_cmp_gt_u32 vcc, 2, v3
        0xBF87_0001, // s_cbranch_vccnz +1
        0xBF8A_0000, // s_barrier
        0x7E0A_0281, // v_mov_b32 v5, 1
    ];
    let mut g_native = native_of(&guarded_words, true, 512);
    if let StageIo::Cs(cs) = &mut g_native.io {
        cs.rsrc2 |= 16 << 15;
    }
    let gp = ir::build(&g_native.code, g_native.wave64, g_native.vgprs).expect("ir");
    let gst = structure::structure(&gp).expect("st");
    let gstats = lower::wave_verify::verify_wide_safe(&gp, &gst, &HashSet::new(), 512, true)
        .expect("same-guard disjoint write must still allow group-uniform proof");
    assert_eq!(gstats.total_wide, 0);
}

/// Regression test for black water tile artifacts in `water_shading:CS_TransmissionVolumetrics_Tiled`:
/// In a lockstep 64-lane Wave64→Wave32 shader (`!PAIR_MEETINGS && !LOCAL_WAVES`), a barrier-free
/// LDS piece containing both an atomic reduction (`ds_add_u32` / `ds_min` / `ds_max`) and a
/// subsequent `ds_read_b32` MUST keep inter-wave barriers (`self.meet()`) so host wave 0 cannot
/// read the reduced LDS value before host wave 1's atomics land.
/// Meanwhile, a pure read-only piece (after `s_barrier`) stays unordered (0 extra barriers).
#[test]
fn wave64_single_wave_atomic_then_read_keeps_meeting_barrier() {
    let words = [
        0x7E06_0280, // v_mov_b32 v3, 0
        0x7E08_0281, // v_mov_b32 v4, 1
        // Piece 0 (atomic + read without s_barrier — e.g. tile depth/light reduction):
        0xD800_0000,
        0x0000_0403, // ds_add_u32 v3(=0), v4(=1)
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xD8D8_0000,
        0x0500_0003, // ds_read_b32 v5, v3(=0)
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        // Piece 1 (read-only after barrier — stays unordered):
        0xD8D8_0000,
        0x0500_0003, // ds_read_b32 v5, v3(=0)
    ];
    let mut native = native_of(&words, true, 64);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.threads = [8, 8, 1];
        cs.rsrc2 |= 1 << 15;
    }
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let order = lower::lds_order(&p, &st, &native);
    // Piece 0's `ds_add_u32` and `ds_read_b32` are flagged in `atomic_read_race`,
    // while Piece 1's pure `ds_read_b32` is NOT.
    assert_eq!(order.atomic_read_race.len(), 2);
    assert_eq!(order.unordered.len(), 3);

    // Lowered as lockstep Wave64→Wave32 (`!PAIR_MEETINGS && !LOCAL_WAVES`):
    // Piece 0 stays ordered (`self.meet()` barriers kept) and validates cleanly.
    let shader = lowered_on(&native, &p, &HashSet::new(), 32).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }

    // Now put `ds_add_u32` + `ds_read_b32` inside a lane branch (`s_cbranch_execz`)
    // in a 64-thread `[8, 8, 1]` group: because lockstep Wave64→Wave32 keeps
    // `atomic_read_race` ordered, `lds_meetings` must detect the read+atomic
    // inside the lane branch and demand widening (`wave == Some(64)` + non-empty
    // `needs`) instead of silently omitting barriers!
    let branched_words = [
        0x7E06_0280, // v_mov_b32 v3, 0
        0x7E08_0281, // v_mov_b32 v4, 1
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0005, // s_cbranch_execz +5 (skips ds_add + wait + ds_read)
        0xD800_0000,
        0x0000_0403, // ds_add_u32 v3(=0), v4(=1)
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xD8D8_0000,
        0x0500_0003, // ds_read_b32 v5, v3(=0)
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ];
    let mut b_native = native_of(&branched_words, true, 64);
    if let StageIo::Cs(cs) = &mut b_native.io {
        cs.threads = [8, 8, 1];
        cs.rsrc2 |= 1 << 15;
    }
    let bp = ir::build(&b_native.code, b_native.wave64, b_native.vgprs).expect("ir::build");
    let bst = structure::structure(&bp).expect("structure");
    let bres = resource::track(&bp, &b_native.layout, b_native.stage, Some(&bst)).expect("track");
    let bio = io::raise(&bp, &b_native).expect("io");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    lower::take_needs();
    let res = lower::lower_counted(
        &lower::Parts {
            native: &b_native,
            p: &bp,
            st: &bst,
            io: &bio,
            res: &bres,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        },
        false,
    );
    let needs = lower::take_needs();
    lower::TEST_HOST_WAVE.set(was);
    let lowered_b = res.expect("lower branched");
    assert_eq!(
        lowered_b.wave_size,
        Some(64),
        "atomic+read inside a lane branch must require widening instead of silently lowering without barriers"
    );
    assert!(
        !needs.is_empty(),
        "atomic+read inside a lane branch must report `needs` for widen()"
    );

    // Fix W1 regression: multi-wave `PAIR_MEETINGS` (`group = 128`, 2-D `[16, 8, 1]`
    // with `v_readlane_b32` so `console_lanes = true`) MUST also keep
    // `atomic_read_race` ordered (`wave_size == Some(64)` + non-empty `needs`
    // when branched) rather than dropping `self.meet()` barriers!
    let mut mw_branched = branched_words.to_vec();
    mw_branched.extend([0xD760_0007, 0x0001_7F05]); // v_readlane_b32 s7, v5, 63
    let mut mw_native = native_of(&mw_branched, true, 128);
    if let StageIo::Cs(cs) = &mut mw_native.io {
        cs.threads = [16, 8, 1];
        cs.rsrc2 |= 1 << 15;
    }
    let mwp = ir::build(&mw_native.code, mw_native.wave64, mw_native.vgprs).expect("ir::build");
    let mwst = structure::structure(&mwp).expect("structure");
    let mwres = resource::track(&mwp, &mw_native.layout, mw_native.stage, Some(&mwst)).expect("track");
    let mwio = io::raise(&mwp, &mw_native).expect("io");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    lower::take_needs();
    let mw_res = lower::with_pair_meetings(|| {
        lower::lower_counted(
            &lower::Parts {
                native: &mw_native,
                p: &mwp,
                st: &mwst,
                io: &mwio,
                res: &mwres,
                inputs: Vec::new(),
                outputs: Vec::new(),
                prims: Vec::new(),
                mesh_stride: 0,
            },
            false,
        )
    });
    let mw_needs = lower::take_needs();
    lower::TEST_HOST_WAVE.set(was);
    let mw_lowered = mw_res.expect("lower multi-wave branched");
    assert_eq!(
        mw_lowered.wave_size,
        Some(64),
        "PAIR_MEETINGS multi-wave atomic+read must stay wave64 and request widening"
    );
    assert!(
        !mw_needs.is_empty(),
        "PAIR_MEETINGS multi-wave atomic+read must remain ordered and request widening"
    );
}

/// Fix W2 & W3 regressions:
/// 1. A single `ds_add_rtn_u32` inside a loop (`fwd[k] == true`) must be
///    flagged in `atomic_read_race` so the two 32-lane host halves cannot
///    interleave loop iterations out-of-order.
/// 2. `piece_is_thread_disjoint` must reject a potentially wave-varying SGPR
///    base in a multi-wave (`group = 128`) compute group while still accepting
///    a workgroup-uniform input SGPR base (or any SGPR in a 64-thread group).
#[test]
fn wave64_looped_atomic_rtn_and_multiwave_sgpr_disjoint_are_guarded() {
    // 1. Loop with a single `ds_add_rtn_u32` (no plain reads/writes):
    let loop_words = [
        0x7E06_0280, // v_mov_b32 v3, 0
        0x7E08_0281, // v_mov_b32 v4, 1
        0x7E0A_0280, // v_mov_b32 v5, 0
        0x7E0E_0284, // v_mov_b32 v7, 4
        // loop:
        0xD880_0000,
        0x0500_0403, // ds_add_rtn_u32 v6, v3(=0), v4(=1)
        0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
        0x7DA8_0B07, // v_cmpx_gt_u32 exec, v7, v5
        0xBF89_FFFB, // s_cbranch_execnz loop
    ];
    let mut native = native_of(&loop_words, true, 128);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.threads = [128, 1, 1];
        cs.rsrc2 |= 1 << 15;
    }
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let order = lower::lds_order(&p, &st, &native);
    assert!(
        !order.atomic_read_race.is_empty(),
        "single looped ds_add_rtn_u32 must be flagged in atomic_read_race"
    );

    // 2. Workgroup-uniform input SGPR `s0 + (v0 << 2)` stays disjoint in both
    //    64-thread and 128-thread groups, whereas a wave-varying SGPR computed
    //    via `v_readfirstlane_b32 s7, v0` is disjoint ONLY in a single-wave
    //    64-thread group and MUST keep barriers in a 128-thread multi-wave group.
    let input_sgpr_words = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x4A02_0200, // v_add_nc_u32 v1, s0, v1
        0xD834_0000,
        0x0000_0201, // ds_write_b32 v1, v2
        0xD8D8_0000,
        0x0300_0001, // ds_read_b32 v3, v1
    ];
    let mut n128_in = native_of(&input_sgpr_words, true, 128);
    if let StageIo::Cs(cs) = &mut n128_in.io {
        cs.threads = [128, 1, 1];
        cs.rsrc2 |= 1 << 15;
    }
    let p128_in = ir::build(&n128_in.code, n128_in.wave64, n128_in.vgprs).expect("ir::build");
    let st128_in = structure::structure(&p128_in).expect("structure");
    assert_eq!(lower::lds_order(&p128_in, &st128_in, &n128_in).unordered.len(), 2);

    let wave_sgpr_words = [
        0x7E0E_0500, // v_readfirstlane_b32 s7, v0 (wave-varying in multi-wave group)
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x4A02_0207, // v_add_nc_u32 v1, s7, v1
        0xD834_0000,
        0x0000_0201, // ds_write_b32 v1, v2
        0xD8D8_0000,
        0x0300_0001, // ds_read_b32 v3, v1
    ];
    let mut n64 = native_of(&wave_sgpr_words, true, 64);
    if let StageIo::Cs(cs) = &mut n64.io {
        cs.threads = [64, 1, 1];
        cs.rsrc2 |= 1 << 15;
    }
    let p64 = ir::build(&n64.code, n64.wave64, n64.vgprs).expect("ir::build");
    let st64 = structure::structure(&p64).expect("structure");
    assert_eq!(lower::lds_order(&p64, &st64, &n64).unordered.len(), 2);

    let mut n128 = native_of(&wave_sgpr_words, true, 128);
    if let StageIo::Cs(cs) = &mut n128.io {
        cs.threads = [128, 1, 1];
        cs.rsrc2 |= 1 << 15;
    }
    let p128 = ir::build(&n128.code, n128.wave64, n128.vgprs).expect("ir::build");
    let st128 = structure::structure(&p128).expect("structure");
    assert!(
        lower::lds_order(&p128, &st128, &n128).unordered.is_empty(),
        "multi-wave group must not assume wave-varying SGPR base is disjoint across waves"
    );
}

/// Pure 32-lane native local-wave lowering (`local_native32`): an 8×8 wave64
/// compute program with zero title LDS and a divergent wave-coalesced append
/// (matching `water_shading:CS_TransmissionVolumetrics_GenerateTiles`) lowers
/// with zero LDS, zero group barriers, passes `dxil.dll` validation, and gives
/// every participating thread a unique slot on real 32-lane hardware.
#[test]
fn local_native32_divergent_allocation_idiom_runs_zero_lds_on_hardware() {
    // 8×8 group: v0 = x (0..7), v1 = y (0..7), flat = (y << 3) + x (0..63).
    // Only lanes with `(x & 1) == 0` (32 threads across both 32-lane host warps)
    // reserve slots via `buffer_atomic_add` at byte offset 0 (`s[8:11]`), then
    // store `flat + 1` into `out[1 + slot]` (byte offset `(1 + slot) * 4`).
    let words = [
        0x3408_0283, // v_lshlrev_b32 v4, 3, v1       (y << 3)
        0x4A08_0104, // v_add_nc_u32 v4, v4, v0       (flat = 0..63)
        0x360C_0081, // v_and_b32 v6, 1, v0           (x & 1)
        0x7D84_0C80, // v_cmp_eq_u32 vcc, 0, v6       ((x & 1) == 0)
        0xBE80_246A, // s_and_saveexec_b64 s[0:1], vcc
        0xD765_0005,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v5, -1, 0
        0xBE82_047E, // s_mov_b64 s[2:3], exec
        0xBE8E_147E, // s_ff1_i32_b64 s14, exec
        0xBE8C_047E, // s_mov_b64 s[12:13], exec
        0xD766_0006,
        0x0002_0AC1, // v_mbcnt_hi_u32_b32 v6, -1, v5
        0x7E0A_0280, // v_mov_b32 v5, 0
        0x7D24_0C0E, // v_cmpx_eq_i32 exec, s14, v6
        0xBE82_1002, // s_bcnt1_i32_b64 s2, s[2:3]
        0x7E0A_0202, // v_mov_b32 v5, s2
        0xE0C8_4000,
        0x8002_0500, // buffer_atomic_add v5, off, s[8:11], 0 glc
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0xD765_0006,
        0x0001_007E, // v_mbcnt_lo_u32_b32 v6, exec_lo, 0
        0x7E04_0505, // v_readfirstlane_b32 s2, v5
        0xD766_0005,
        0x0002_0C7F, // v_mbcnt_hi_u32_b32 v5, exec_hi, v6
        0x4A0A_0A02, // v_add_nc_u32 v5, s2, v5       (slot = base + rank)
        0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5        (slot + 1, past counter dword 0)
        0x340A_0A82, // v_lshlrev_b32 v5, 2, v5       (byte offset)
        0x4A08_0881, // v_add_nc_u32 v4, 1, v4        (flat + 1, non-zero tag)
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 4 << 8 | 5, // buffer_store_dword v4, v5, s[8:11], 0 offen
        0xBEFE_0400, // s_mov_b64 exec, s[0:1]
    ];
    let mut native = native_of(&words, true, 64);
    native.io = StageIo::Cs(ComputeIo {
        rsrc2: 5 << 1 | 1 << 11, // 5 user SGPRs, x and y in v0, v1, 0 LDS
        threads: [8, 8, 1],
    });
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    lower::wave_local(&p, &st).expect("divergent 8x8 allocation idiom must pass wave_local");
    let shader = lower::with_local_waves(|| lowered_on(&native, &p, &HashSet::new(), 32))
        .expect("local_native32 lowering must succeed");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program: {e}; not run");
            return;
        }
    };
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(65)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    // Counter at dword 0 must equal 32, and slots 1..=32 must hold the exact 32
    // even-x threads (`flat + 1`) with zero overwrites or missing tiles.
    assert_eq!(out[0][0], 32, "counter mismatch: {:?}", &out[0][..34]);
    let mut got: Vec<u32> = out[0][1..=32].to_vec();
    got.sort_unstable();
    let expected: Vec<u32> = (0..64u32).filter(|&f| (f & 1) == 0).map(|f| f + 1).collect();
    assert_eq!(got, expected, "slots overwritten or missing!");
    assert!(out[0][33..].iter().all(|&v| v == 0), "unexpected write past slot 32");
    eprintln!("ran on hardware (local_native32): 32/32 unique slots, 0 overwrites");
}

/// Regression test for SM86 ITS + `VICTORY_WRITE_TAG=1` in `local_native32`:
/// verifies a divergent `FRONT` + `BACK` dual-list wave-coalesced append
/// (matching `water_shading:CS_TransmissionVolumetrics_GenerateTiles`):
/// 1. With `VICTORY_WRITE_TAG=1`, lowers with zero LDS and passes `dxil.dll`
///    validation while keeping each leader atomic in a clean 2-way diamond.
/// 2. Across 16 workgroups (1,024 threads = 32 warps) on real 32-lane hardware,
///    both `FRONT` and `BACK` counters equal 512 with 100% unique slots and 0
///    overwrites.
#[test]
fn local_native32_front_back_dual_append_and_write_tag_run_on_hardware() {
    // 8×8 group: v0 = x (0..7), v1 = y (0..7), s5 = groupId.x (5 user SGPRs s0..s4).
    // Global id = (groupId.x << 6) + (y << 3) + x (0..1023 across 16 groups).
    // Even x -> FRONT counter at byte 0, stores (gid + 1) at out[2 + slot].
    // Odd  x -> BACK  counter at byte 4, stores (gid + 1) at out[2 + 512 + slot].
    // Includes real `s_cbranch_execz` diamonds around FRONT, BACK, and both
    // leader-only atomic blocks so `local_ballots` and `leader_defer_to` are
    // exercised identically to `water_shading:CS_TransmissionVolumetrics_GenerateTiles`.
    let words = [
        0x3408_0283, //  0: v_lshlrev_b32 v4, 3, v1          (y << 3)
        0x4A08_0104, //  1: v_add_nc_u32 v4, v4, v0          (local = 0..63)
        0xD746_0004,
        0x0411_0C06, //  2..3: v_lshl_add_u32 v4, s6, 6, v4  (gid = groupId.x*64 + local)
        0x360E_0081, //  4: v_and_b32 v7, 1, v0              (x & 1)
        0xBE80_047E, //  5: s_mov_b64 s[0:1], exec           (save all lanes)
        // ---- FRONT: (x & 1) == 0 ----
        0x7DA4_0E80, //  6: v_cmpx_eq_u32 exec, 0, v7
        0xBF88_0017, //  7: s_cbranch_execz +23 -> word 31 (BACK)
        0xD765_0005,
        0x0001_00C1, //  8..9: v_mbcnt_lo_u32_b32 v5, -1, 0
        0xBE82_047E, // 10: s_mov_b64 s[2:3], exec
        0xBE8E_147E, // 11: s_ff1_i32_b64 s14, exec
        0xBE8C_047E, // 12: s_mov_b64 s[12:13], exec
        0xD766_0006,
        0x0002_0AC1, // 13..14: v_mbcnt_hi_u32_b32 v6, -1, v5
        0x7E0A_0280, // 15: v_mov_b32 v5, 0
        0x7D24_0C0E, // 16: v_cmpx_eq_i32 exec, s14, v6
        0xBF88_0005, // 17: s_cbranch_execz +5 -> word 23 (FRONT merge)
        0xBE82_1002, // 18: s_bcnt1_i32_b64 s2, s[2:3]
        0x7E0A_0202, // 19: v_mov_b32 v5, s2
        0xE0C8_4000,
        0x8002_0500, // 20..21: buffer_atomic_add v5, off, s[8:11], 0 glc
        0xBF8C_3F70, // 22: s_waitcnt vmcnt(0)
        0xBEFE_040C, // 23: s_mov_b64 exec, s[12:13]         (FRONT merge)
        0xD765_0006,
        0x0001_007E, // 24..25: v_mbcnt_lo_u32_b32 v6, exec_lo, 0
        0x7E04_0505, // 26: v_readfirstlane_b32 s2, v5
        0xD766_0005,
        0x0002_0C7F, // 27..28: v_mbcnt_hi_u32_b32 v5, exec_hi, v6
        0x4A0A_0A02, // 29: v_add_nc_u32 v5, s2, v5          (front slot)
        0x4A0A_0A82, // 30: v_add_nc_u32 v5, 2, v5           (past 2 counters)
        // ---- BACK: (x & 1) != 0 ----
        0x8AFE_7E00, // 31: s_andn2_b64 exec, s[0:1], exec
        0xBF88_0018, // 32: s_cbranch_execz +24 -> word 57 (common store)
        0xD765_0003,
        0x0001_00C1, // 33..34: v_mbcnt_lo_u32_b32 v3, -1, 0
        0xBE82_047E, // 35: s_mov_b64 s[2:3], exec
        0xBE8E_147E, // 36: s_ff1_i32_b64 s14, exec
        0xBE8C_047E, // 37: s_mov_b64 s[12:13], exec
        0xD766_0006,
        0x0002_06C1, // 38..39: v_mbcnt_hi_u32_b32 v6, -1, v3
        0x7E06_0280, // 40: v_mov_b32 v3, 0
        0x7D24_0C0E, // 41: v_cmpx_eq_i32 exec, s14, v6
        0xBF88_0005, // 42: s_cbranch_execz +5 -> word 48 (BACK merge)
        0xBE82_1002, // 43: s_bcnt1_i32_b64 s2, s[2:3]
        0x7E06_0202, // 44: v_mov_b32 v3, s2
        0xE0C8_4004,
        0x8002_0300, // 45..46: buffer_atomic_add v3, off, s[8:11], 0 offset:4 glc
        0xBF8C_3F70, // 47: s_waitcnt vmcnt(0)
        0xBEFE_040C, // 48: s_mov_b64 exec, s[12:13]         (BACK merge)
        0xD765_0006,
        0x0001_007E, // 49..50: v_mbcnt_lo_u32_b32 v6, exec_lo, 0
        0x7E04_0503, // 51: v_readfirstlane_b32 s2, v3
        0xD766_0003,
        0x0002_0C7F, // 52..53: v_mbcnt_hi_u32_b32 v3, exec_hi, v6
        0x4A0A_0602, // 54: v_add_nc_u32 v5, s2, v3          (back slot)
        0x4A0A_0AFF,
        514,         // 55..56: v_add_nc_u32 v5, 514, v5     (past 2 counters + 512 front)
        // ---- Common store ----
        0xBEFE_0400, // 57: s_mov_b64 exec, s[0:1]
        0x340A_0A82, // 58: v_lshlrev_b32 v5, 2, v5          (byte offset)
        0x4A08_0881, // 59: v_add_nc_u32 v4, 1, v4           (gid + 1)
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 4 << 8 | 5, // 60..61: buffer_store_dword v4, v5, s[8:11], 0 offen
    ];
    let mut native = native_of(&words, true, 64);
    native.io = StageIo::Cs(ComputeIo {
        rsrc2: 6 << 1 | 1 << 7 | 1 << 11, // 6 user SGPRs (s5 cleared by preamble), tgidx in s6, x/y in v0/v1, 0 LDS
        threads: [8, 8, 1],
    });
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    lower::wave_local(&p, &st).expect("dual FRONT+BACK idiom must pass wave_local");

    // 1. Validate with `VICTORY_WRITE_TAG=1` enabled (exercises leader_defer_to).
    super::WRITE_TAG_FOR_TESTS.with(|f| f.set(Some(true)));
    let tagged = lower::with_local_waves(|| lowered_on(&native, &p, &HashSet::new(), 32))
        .expect("write-tagged local_native32 lowering must succeed");
    super::WRITE_TAG_FOR_TESTS.with(|f| f.set(None));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = tagged.dxil.clone();
        v.validate(&mut copy).expect("write-tagged DXIL validation failed");
    }

    // 2. Run on real 32-lane hardware across 16 groups (1,024 threads).
    let shader = lower::with_local_waves(|| lowered_on(&native, &p, &HashSet::new(), 32))
        .expect("local_native32 lowering must succeed");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program: {e}; not run");
            return;
        }
    };
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1026)],
                samplers: &[],
                groups: [16, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    assert_eq!(out[0][0], 512, "FRONT counter mismatch");
    assert_eq!(out[0][1], 512, "BACK counter mismatch");
    let mut front: Vec<u32> = out[0][2..514].to_vec();
    let mut back: Vec<u32> = out[0][514..1026].to_vec();
    front.sort_unstable();
    back.sort_unstable();
    let exp_front: Vec<u32> = (0..1024u32).filter(|&g| (g & 1) == 0).map(|g| g + 1).collect();
    let exp_back: Vec<u32> = (0..1024u32).filter(|&g| (g & 1) == 1).map(|g| g + 1).collect();
    assert_eq!(front, exp_front, "FRONT slots overwritten or missing!");
    assert_eq!(back, exp_back, "BACK slots overwritten or missing!");
    eprintln!("ran on hardware (local_native32 FRONT+BACK 16 groups): 512+512 unique slots, 0 overwrites");
}

/// Regression test for `CS_TransmissionVolumetrics_Tiled_LocalLights` (0x2ea4..0x48c4):
/// `ir::without_skips` must keep an `s_cbranch_execz` guarding an outer `v_cmp_eq_u32` +
/// `s_cbranch_vccz` loop that contains an inner `s_cmp_eq_u32` + `s_cbranch_scc0` loop and
/// `v_readfirstlane_b32`. When `s0 == 0` (no lane active inside the skip), the wave-wide
/// skip must jump cleanly to the post-merge UAV store instead of spinning 4,096 times and
/// aborting the shader before writing its output.
#[test]
fn skip_around_vccz_loop_does_not_abort_when_no_lane_is_active() {
    let words = [
        0x7E04_0280, //  0: v_mov_b32 v2, 0          (loop word counter)
        0x7E06_0282, //  1: v_mov_b32 v3, 2          (loop target word = 2 -> 3 outer iterations)
        0x7E08_0280, //  2: v_mov_b32 v4, 0          (per-lane accumulated count)
        0x7D88_0000, //  3: v_cmp_gt_u32 vcc, s0, v0 (v0 < s0)
        0xBE8C_246A, //  4: s_and_saveexec_b64 s[12:13], vcc
        0xBF88_000C, //  5: s_cbranch_execz +12 -> word 18 (after)
        // outer: (word 6)
        0x7E0C_0502, //  6: v_readfirstlane_b32 s6, v2
        0xBE87_0380, //  7: s_mov_b32 s7, 0
        // inner: (word 8)
        0x8107_8107, //  8: s_add_i32 s7, s7, 1
        0x4A08_0881, //  9: v_add_nc_u32 v4, 1, v4
        0xBF06_8207, // 10: s_cmp_eq_u32 s7, 2
        0xBF84_FFFC, // 11: s_cbranch_scc0 inner (-4 -> word 8)
        // outer latch: (word 12)
        0x7D84_0606, // 12: v_cmp_eq_u32 vcc, s6, v3
        0xBF87_0003, // 13: s_cbranch_vccnz +3 -> word 17 (break)
        0x8106_8106, // 14: s_add_i32 s6, s6, 1
        0x7E04_0206, // 15: v_mov_b32 v2, s6
        0xBF86_FFF5, // 16: s_cbranch_vccz outer (-11 -> word 6)
        // break: (word 17)
        0xBF80_0000, // 17: s_nop 0
        // after: (word 18)
        0xBEFE_040C, // 18: s_mov_b64 exec, s[12:13]
        0x4A08_08FF,
        0x1234_5600, // 19..20: v_add_nc_u32 v4, 0x12345600, v4
        0x7D84_0080, // 21: v_cmp_eq_u32 vcc, 0, v0  (only lane 0 stores to dword 0)
        0xBE8C_246A, // 22: s_and_saveexec_b64 s[12:13], vcc
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 4 << 8, // 23..24: buffer_store_dword v4, off, s[8:11], 0
        0xBEFE_040C, // 25: s_mov_b64 exec, s[12:13]
    ];
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert!(
        ir::without_skips(&p, true).is_none(),
        "skip guarding nested vccz+scc0 loop must be preserved by ir::without_skips"
    );

    // Run through the same `widen()` path as live translation (with 32-lane host wave).
    let container = crate::Container {
        digest: [0; 16],
        version: (1, 0),
        parts: Vec::new(),
    };
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let (shader, wave) = super::widen(&container, &native, &p, false, false, false, false)
        .expect("widen must succeed with wave-wide skip");
    assert_ne!(wave, Some(64), "must lower to 32-lane host waves");

    // Also validate under `VICTORY_WRITE_TAG=1`.
    super::WRITE_TAG_FOR_TESTS.with(|f| f.set(Some(true)));
    let (tagged, tagged_wave) = super::widen(&container, &native, &p, false, false, false, false)
        .expect("write-tagged widen must succeed");
    super::WRITE_TAG_FOR_TESTS.with(|f| f.set(None));
    lower::TEST_HOST_WAVE.set(was);
    assert_ne!(tagged_wave, Some(64));

    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        for s in [&shader, &tagged] {
            let mut copy = s.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
    }

    // Dispatch on real 32-lane hardware across all boundary lane counts:
    // - s0 = 0: NO lanes enter the loop -> must skip cleanly and still write 0x12345600!
    // - s0 = 1, 40, 64: lane 0 runs 3 outer * 2 inner = 6 increments -> 0x12345606.
    for (s0, expected) in [(0u32, 0x1234_5600u32), (1, 0x1234_5606), (40, 0x1234_5606), (64, 0x1234_5606)] {
        let Some(out) = dispatched(&shader, &[s0]) else {
            return;
        };
        assert_eq!(out, expected, "unexpected output for s0={s0}");
    }
    eprintln!("ran on hardware: skip around nested vccz+scc0 loop does not abort when s0=0");
}
