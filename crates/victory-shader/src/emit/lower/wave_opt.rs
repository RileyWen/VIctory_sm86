//! Modular static analyses for Wave64→Wave32 cross-lane & LDS optimizations.
//!
//! Keeps specialized Wave64→Wave32 proofs cleanly separated from the main
//! instruction emitter (`lower/mod.rs` and `lower/valu.rs`):
//! - **Opt W1b (`SpillMap`)**: tracks `v_writelane_b32` → `v_readlane_b32`
//!   constant-lane SGPR spill pairs so reads forward the wave-uniform scalar
//!   directly with zero LDS exchange and zero barriers.
//! - **Opt W1c / W4a / W5 (`LaneRange`)**: exact BDD proofs over `v0 == 0`
//!   (single thread) and `v0 < 32` (lower 32-lane host wave) in 1-D compute
//!   threadgroups, eliminating unnecessary inter-wave LDS barriers, cross-half
//!   `ballot` exchanges, and local `v_readlane_b32` exchanges.
//! - **Group-uniform LDS proof (`group_uniform_values`)**: proves that a
//!   constant-address `ds_read_b32` synchronized by an all-group `s_barrier`
//!   with no intervening potentially-aliasing LDS writes/atomics produces an
//!   identical value across the entire workgroup, keeping derived `v_cmp_*` +
//!   `s_cbranch_vcc*` branches group-uniform with native hardware `s_barrier`s.

use std::collections::{HashMap, HashSet};

use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{self, Inst, Program, Reg, Value};
use crate::native::{NativeProgram, StageIo};
use crate::structure::{Atom, Bool, Bools, Structured};

/// Source written into a constant VGPR lane by `v_writelane_b32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpillSrc {
    /// A wave-uniform scalar SSA value (non-mask SGPR).
    Scalar(Value),
    /// An inline 32-bit constant encoded directly in the instruction.
    Const(u32),
}

/// Maps `(vgpr_ssa_value, constant_lane_0_to_63) -> SpillSrc` for unguarded
/// `v_writelane_b32` SGPR spills in all-lanes blocks.
#[derive(Debug, Default)]
pub(crate) struct SpillMap {
    lanes: HashMap<Value, HashMap<u32, SpillSrc>>,
}

impl SpillMap {
    /// Looks up a provably forwarded scalar/constant source for
    /// `v_readlane_b32 dst, vgpr_val, const_lane`.
    pub(crate) fn get(&self, vgpr: Value, lane: u32) -> Option<SpillSrc> {
        self.lanes.get(&vgpr).and_then(|m| m.get(&lane).copied())
    }
}

/// Decodes an RDNA2 inline integer constant operand (`0..=64`) if `op` is one.
pub(crate) fn inline_lane_const(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Const(code @ 128..=191) => Some(u32::from(code - 128)),
        _ => None,
    }
}

/// Decodes a general RDNA2 inline constant operand to its 32-bit bit pattern
/// (`0..=64`, `-16..=-1`, `0.5`, `-0.5`, `1.0`, `-1.0`, `2.0`, `-2.0`, `4.0`,
/// `-4.0`, `1/(2*pi)`).
fn inline_u32_const(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Const(c @ 128..=192) => Some(u32::from(c - 128)),
        Operand::Const(c @ 193..=208) => Some((-(i32::from(c) - 192)) as u32),
        Operand::Const(240) => Some(0.5f32.to_bits()),
        Operand::Const(241) => Some((-0.5f32).to_bits()),
        Operand::Const(242) => Some(1.0f32.to_bits()),
        Operand::Const(243) => Some((-1.0f32).to_bits()),
        Operand::Const(244) => Some(2.0f32.to_bits()),
        Operand::Const(245) => Some((-2.0f32).to_bits()),
        Operand::Const(246) => Some(4.0f32.to_bits()),
        Operand::Const(247) => Some((-4.0f32).to_bits()),
        Operand::Const(248) => Some(0x3e22_f983), // 1 / (2 * pi)
        Operand::Literal(v) => Some(v),
        _ => None,
    }
}

/// Computes provable `v_writelane_b32` → `v_readlane_b32` SGPR spill entries.
///
/// Soundness: only tracks unguarded `v_writelane_b32` in blocks where every
/// lane runs (`all[b] == true`) writing a non-mask scalar SGPR or constant
/// into a constant lane `0..63`, plus unguarded `v_mov_b32` copies of tracked
/// VGPRs. Because the written value is wave-uniform across both 32-lane host
/// halves, any dominated `v_readlane_b32` of the same SSA VGPR value and lane
/// observes that exact scalar without needing an LDS exchange or barrier.
pub(crate) fn compute_writelane_spills(
    p: &Program,
    st: &Structured,
    all: &[bool],
) -> SpillMap {
    let mut map = SpillMap::default();
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);

    for b in ir::reverse_postorder(&p.blocks) {
        if !all.get(b).copied().unwrap_or(false) {
            continue;
        }
        let blk = &p.blocks[b];
        for (i, inst) in blk.insts.iter().enumerate() {
            if st.guards[b][i].is_some() {
                continue;
            }
            let name = inst.name();
            let Fields::Valu(v) = &inst.fields else {
                continue;
            };
            if name == "v_writelane_b32" {
                let Some(Operand::Vector { reg: dst_reg, .. }) = v.dst else {
                    continue;
                };
                let Some(dst_val) = inst.write(Reg::V(dst_reg)) else {
                    continue;
                };
                let Some(lane) = v.src.get(1).and_then(inline_lane_const) else {
                    continue;
                };
                let spill_src = match v.src.first() {
                    Some(Operand::Scalar { code, .. }) if *code != NULL => {
                        let Some(sv) = inst.read(Reg::S(*code)) else {
                            continue;
                        };
                        if is_mask(sv) {
                            continue;
                        }
                        SpillSrc::Scalar(sv)
                    }
                    Some(op) => match inline_u32_const(op) {
                        Some(bits) => SpillSrc::Const(bits),
                        None => continue,
                    },
                    None => continue,
                };
                let mut entry = inst
                    .read(Reg::V(dst_reg))
                    .and_then(|old| map.lanes.get(&old))
                    .cloned()
                    .unwrap_or_default();
                entry.insert(lane, spill_src);
                map.lanes.insert(dst_val, entry);
            } else if name == "v_mov_b32"
                && v.dpp.is_none()
                && v.sdwa.is_none()
                && v.clamp == false
                && v.omod == 0
                && v.abs == 0
                && v.neg == 0
                && let Some(Operand::Vector { reg: dst_reg, .. }) = v.dst
                && let Some(Operand::Vector { reg: src_reg, .. }) = v.src.first()
                && let Some(src_val) = inst.read(Reg::V(*src_reg))
                && let Some(dst_val) = inst.write(Reg::V(dst_reg))
                && let Some(existing) = map.lanes.get(&src_val).cloned()
            {
                map.lanes.insert(dst_val, existing);
            }
        }
    }
    map
}

/// Exact BDD-backed lane-range predicates for a 1-D `[N, 1, 1]` compute group.
///
/// - `t0_cmps`: compare results testing `v0 == 0` (at most 1 thread in the
///   entire group).
/// - `lo_half_cmps`: compare results testing `v0 < K` with `K <= 32` (or
///   `v0 <= K` with `K <= 31`, or `v0 == K` with `K < 32`), meaning every
///   active thread lies strictly inside the lower 32-lane host wave (lanes
///   `0..31`).
#[derive(Debug, Default)]
pub(crate) struct LaneRange {
    t0_cmps: HashSet<Value>,
    lo_half_cmps: HashSet<Value>,
}

impl LaneRange {
    pub(crate) fn analyze(p: &Program, native: &NativeProgram) -> Self {
        let mut out = Self::default();
        let StageIo::Cs(cs) = native.io else {
            return out;
        };
        if cs.threads[1] != 1 || cs.threads[2] != 1 {
            return out;
        }
        let Some(v0) = p.inputs.iter().find(|&&(r, _)| r == Reg::V(0)).map(|&(_, v)| v) else {
            return out;
        };

        for blk in &p.blocks {
            for inst in &blk.insts {
                let Fields::Valu(v) = &inst.fields else {
                    continue;
                };
                let Some(written) = cmp_dst_value(inst, v.dst) else {
                    continue;
                };
                let (is_t0, is_lo_half) = classify_v0_compare(inst, v0, &v.src);
                if is_t0 {
                    out.t0_cmps.insert(written);
                }
                if is_lo_half {
                    out.lo_half_cmps.insert(written);
                }
            }
        }
        out
    }

    /// True when BDD `root == true` logically forces `v0 == 0` (at most 1
    /// thread in the entire group can execute there).
    pub(crate) fn forces_thread_zero(&self, bools: &Bools, root: Bool) -> bool {
        forces_any(bools, root, &self.t0_cmps)
    }

    /// True when BDD `root == true` logically forces `v0 < 32` (all active
    /// threads lie inside host wave 0, lanes `0..31`).
    pub(crate) fn forces_low_half(&self, bools: &Bools, root: Bool) -> bool {
        forces_any(bools, root, &self.lo_half_cmps)
    }

    /// True when instruction `(b, i)` is guaranteed to run only in thread 0
    /// (`v0 == 0`) via either its block's reachability or its instruction guard.
    pub(crate) fn inst_is_thread_zero(&self, st: &Structured, b: usize, i: usize) -> bool {
        let reach_ok = st
            .reach
            .get(b)
            .copied()
            .is_some_and(|r| self.forces_thread_zero(&st.bools, r));
        reach_ok
            || st
                .guards
                .get(b)
                .and_then(|g| g.get(i))
                .copied()
                .flatten()
                .is_some_and(|g| self.forces_thread_zero(&st.bools, g))
    }

    /// True when instruction `(b, i)` is guaranteed to run only in the lower
    /// 32-lane half (`v0 < 32`) via either its block's reachability or its
    /// instruction guard.
    pub(crate) fn inst_is_low_half(&self, st: &Structured, b: usize, i: usize) -> bool {
        let reach_ok = st
            .reach
            .get(b)
            .copied()
            .is_some_and(|r| self.forces_low_half(&st.bools, r));
        reach_ok
            || st
                .guards
                .get(b)
                .and_then(|g| g.get(i))
                .copied()
                .flatten()
                .is_some_and(|g| self.forces_low_half(&st.bools, g))
    }

    /// True when EVERY use of SSA value `val` (e.g. a 64-bit ballot low word)
    /// lies inside blocks whose reachability forces `v0 < 32` (Opt W5).
    pub(crate) fn uses_all_in_low_half(&self, p: &Program, st: &Structured, val: Value) -> bool {
        if self.lo_half_cmps.is_empty() {
            return false;
        }
        for (b, blk) in p.blocks.iter().enumerate() {
            let used_in_phi = blk.phis.iter().any(|phi| phi.args.contains(&val));
            let used_in_inst = blk
                .insts
                .iter()
                .any(|inst| inst.reads.iter().any(|&(_, v)| v == val));
            if (used_in_phi || used_in_inst)
                && !st
                    .reach
                    .get(b)
                    .copied()
                    .is_some_and(|r| self.forces_low_half(&st.bools, r))
            {
                return false;
            }
        }
        true
    }
}

/// Canonical wave-uniform base of a per-thread disjoint LDS address slice
/// `base + (v0 << shift) + offset` (Opt W4b).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SliceBase {
    Zero,
    Const(u32),
    Scalar(Value),
}

/// Checks whether EVERY LDS access `(b, i)` in `sites` touches strictly
/// thread-private bytes `base + (v0 << shift) + [offset, offset + width)` with
/// the same `(base, shift)` and `offset + width <= (1 << shift)` in a 1-D
/// `[N, 1, 1]` compute group. When true, no two threads (and thus no two host
/// waves) can ever alias in LDS during this barrier piece.
pub(crate) fn piece_is_thread_disjoint(
    p: &Program,
    native: &NativeProgram,
    sites: &[(usize, usize)],
) -> bool {
    let StageIo::Cs(cs) = native.io else {
        return false;
    };
    if cs.threads[1] != 1 || cs.threads[2] != 1 || sites.is_empty() {
        return false;
    }
    // In a multi-wave group (`group > 64`), an SGPR computed inside the shader
    // (e.g. via `v_readfirstlane`) can vary across console waves, whereas
    // kernel-entry SGPR inputs (`p.inputs`, user data / workgroup IDs) are
    // identical across the entire workgroup. In a single-wave group (`<= 64`),
    // every SGPR is shared across the whole group.
    let single_wave_group = cs.threads.iter().product::<u32>() <= 64;
    let uniform_sgprs: HashSet<Value> = if single_wave_group {
        HashSet::new()
    } else {
        p.inputs
            .iter()
            .filter_map(|&(r, v)| matches!(r, Reg::S(_)).then_some(v))
            .collect()
    };
    let Some(v0) = p.inputs.iter().find(|&&(r, _)| r == Reg::V(0)).map(|&(_, v)| v) else {
        return false;
    };
    // Index SSA value definitions once lazily only for values we touch.
    let mut defs: HashMap<Value, (usize, usize)> = HashMap::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        for (i, inst) in blk.insts.iter().enumerate() {
            for &(_, w) in &inst.writes {
                defs.insert(w, (b, i));
            }
        }
    }

    let mut common: Option<(SliceBase, u32)> = None;
    for &(b, i) in sites {
        let inst = &p.blocks[b].insts[i];
        let Fields::Ds {
            addr: Some(Operand::Vector { reg, .. }),
            offset0,
            offset1,
            gds: false,
            ..
        } = &inst.fields
        else {
            return false;
        };
        let Some(width) = ds_access_span(inst.name(), *offset0, *offset1) else {
            return false;
        };
        let Some(addr_val) = inst.read(Reg::V(*reg)) else {
            return false;
        };
        let Some((base, shift)) =
            match_v0_slice(p, &defs, v0, addr_val, single_wave_group, &uniform_sgprs)
        else {
            return false;
        };
        let stride = 1u32.checked_shl(shift).unwrap_or(0);
        if stride < 4 || width > stride {
            return false;
        }
        match common {
            None => common = Some((base, shift)),
            Some(prev) if prev == (base, shift) => {}
            Some(_) => return false,
        }
    }
    common.is_some()
}

/// Returns the upper bound `(max_offset_end)` in bytes accessed by a DS op
/// relative to its base `addr`, or `None` for unrecognized/two-address ops.
fn ds_access_span(name: &str, offset0: u8, offset1: u8) -> Option<u32> {
    if name.contains("2_b32") || name.contains("2_b64") || name.contains("2st64") {
        let elem = if name.contains("b64") { 8u32 } else { 4u32 };
        let scale = if name.contains("2st64") { 64 * elem } else { elem };
        let end0 = u32::from(offset0).checked_mul(scale)?.checked_add(elem)?;
        let end1 = u32::from(offset1).checked_mul(scale)?.checked_add(elem)?;
        return Some(end0.max(end1));
    }
    let offset = u32::from(offset0) | (u32::from(offset1) << 8);
    let elem = if name.ends_with("_b32")
        || name.ends_with("_u32")
        || name.ends_with("_i32")
        || name.ends_with("_f32")
    {
        4
    } else if name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64") {
        8
    } else if name.ends_with("_b96") {
        12
    } else if name.ends_with("_b128") {
        16
    } else if name.ends_with("_u16") || name.ends_with("_i16") || name.ends_with("_b16") {
        2
    } else if name.ends_with("_u8") || name.ends_with("_i8") || name.ends_with("_b8") {
        1
    } else {
        return None;
    };
    offset.checked_add(elem)
}

/// Matches `addr_val` against `base + (v0 << shift)` (`2 <= shift <= 12`).
fn match_v0_slice(
    p: &Program,
    defs: &HashMap<Value, (usize, usize)>,
    v0: Value,
    addr_val: Value,
    single_wave_group: bool,
    uniform_sgprs: &HashSet<Value>,
) -> Option<(SliceBase, u32)> {
    let &(b, i) = defs.get(&addr_val)?;
    let inst = &p.blocks[b].insts[i];
    let Fields::Valu(v) = &inst.fields else {
        return None;
    };
    if v.dpp.is_some() || v.sdwa.is_some() || v.clamp || v.omod != 0 || v.abs != 0 || v.neg != 0 {
        return None;
    }
    let is_v0 = |op: &Operand| match *op {
        Operand::Vector { reg, .. } => inst.read(Reg::V(reg)) == Some(v0),
        _ => false,
    };
    let as_base = |op: &Operand| -> Option<SliceBase> {
        match *op {
            Operand::Scalar { code, .. } if code != NULL => {
                let sv = inst.read(Reg::S(code))?;
                if single_wave_group || uniform_sgprs.contains(&sv) {
                    Some(SliceBase::Scalar(sv))
                } else {
                    None
                }
            }
            Operand::Scalar { .. } => None,
            _ => inline_u32_const(op).map(|c| {
                if c == 0 {
                    SliceBase::Zero
                } else {
                    SliceBase::Const(c)
                }
            }),
        }
    };
    match inst.name() {
        // `v_lshlrev_b32 dst, shift, v0`
        "v_lshlrev_b32" => {
            let [sh_op, src_op] = v.src.as_slice() else {
                return None;
            };
            let shift = inline_u32_const(sh_op)?;
            if (2..=12).contains(&shift) && is_v0(src_op) {
                Some((SliceBase::Zero, shift))
            } else {
                None
            }
        }
        // `v_lshl_add_u32 dst, v0, shift, base`
        "v_lshl_add_u32" => {
            let [src_op, sh_op, base_op] = v.src.as_slice() else {
                return None;
            };
            let shift = inline_u32_const(sh_op)?;
            if (2..=12).contains(&shift) && is_v0(src_op) {
                Some((as_base(base_op)?, shift))
            } else {
                None
            }
        }
        // `v_add_nc_u32 dst, base, scaled_v0` (or swapped)
        "v_add_nc_u32" => {
            let [a, b_op] = v.src.as_slice() else {
                return None;
            };
            let try_pair = |vec_op: &Operand, base_op: &Operand| -> Option<(SliceBase, u32)> {
                let Operand::Vector { reg, .. } = *vec_op else {
                    return None;
                };
                let inner = inst.read(Reg::V(reg))?;
                let (SliceBase::Zero, shift) =
                    match_v0_slice(p, defs, v0, inner, single_wave_group, uniform_sgprs)?
                else {
                    return None;
                };
                Some((as_base(base_op)?, shift))
            };
            try_pair(a, b_op).or_else(|| try_pair(b_op, a))
        }
        _ => None,
    }
}

fn cmp_dst_value(inst: &Inst, dst: Option<Operand>) -> Option<Value> {
    let name = inst.name();
    if name.starts_with("v_cmpx_") {
        inst.write(Reg::S(ir::EXEC))
    } else if name.starts_with("v_cmp_") {
        if let Some(Operand::Scalar { code, .. }) = dst {
            inst.write(Reg::S(code))
        } else {
            None
        }
    } else {
        None
    }
}

/// Classifies a `v_cmp_*` / `v_cmpx_*` instruction comparing `v0` against an
/// inline constant, returning `(forces_v0_eq_0, forces_v0_lt_32)`.
fn classify_v0_compare(inst: &Inst, v0: Value, src: &[Operand]) -> (bool, bool) {
    let [a, b] = src else {
        return (false, false);
    };
    let is_v0 = |op: &Operand| match *op {
        Operand::Vector { reg, .. } => inst.read(Reg::V(reg)) == Some(v0),
        _ => false,
    };
    // Determine (v0_on_left, constant_value)
    let (v0_left, k) = if is_v0(a) {
        let Some(k) = inline_u32_const(b) else {
            return (false, false);
        };
        (true, k)
    } else if is_v0(b) {
        let Some(k) = inline_u32_const(a) else {
            return (false, false);
        };
        (false, k)
    } else {
        return (false, false);
    };

    // Strip v_cmp_ / v_cmpx_ prefix to inspect the comparison kind.
    let op = inst
        .name()
        .strip_prefix("v_cmpx_")
        .or_else(|| inst.name().strip_prefix("v_cmp_"))
        .unwrap_or("");

    match op {
        "eq_u32" | "eq_i32" => (k == 0, k < 32),
        // `v0 < k` (v0_left) or `k > v0` (!v0_left) -> unsigned v0 in 0..k
        "lt_u32" if v0_left => (k == 1, k <= 32),
        "gt_u32" if !v0_left => (k == 1, k <= 32),
        // `v0 <= k` (v0_left) or `k >= v0` (!v0_left) -> unsigned v0 in 0..=k
        "le_u32" if v0_left => (k == 0, k < 32),
        "ge_u32" if !v0_left => (k == 0, k < 32),
        // Signed comparisons with small non-negative `k` also imply `v0 < 32`
        // since compute thread IDs `v0` are non-negative (`0..1024`).
        "lt_i32" if v0_left && (k as i32) >= 0 => (k == 1, k <= 32),
        "gt_i32" if !v0_left && (k as i32) >= 0 => (k == 1, k <= 32),
        "le_i32" if v0_left && (k as i32) >= 0 => (k == 0, k < 32),
        "ge_i32" if !v0_left && (k as i32) >= 0 => (k == 0, k < 32),
        _ => (false, false),
    }
}

/// True when BDD `root == true` logically requires at least one atom in `atoms`
/// to be true (i.e., `Bool::TRUE` is unreachable when every atom in `atoms` is
/// forced false).
fn forces_any(bools: &Bools, root: Bool, atoms: &HashSet<Value>) -> bool {
    if atoms.is_empty() || root == Bool::FALSE {
        return false;
    }
    let mut stack = vec![root];
    let mut seen = HashSet::new();
    while let Some(b) = stack.pop() {
        if b == Bool::TRUE {
            return false;
        }
        if b == Bool::FALSE || !seen.insert(b) {
            continue;
        }
        let Some((atom, lo, hi)) = bools.node(b) else {
            continue;
        };
        let is_target = matches!(atom, Atom::Lane(v) if atoms.contains(&v));
        stack.push(lo);
        if !is_target {
            stack.push(hi);
        }
    }
    true
}

/// Computes SSA values guaranteed to hold the exact same bit pattern in every
/// thread of the entire workgroup (not merely within one wave).
///
/// Seeds from compile-time constants and barrier-synchronized constant-address
/// `ds_read_b32` loads where EVERY backward CFG path hits an all-group
/// `s_barrier` with zero potentially-aliasing LDS writes/atomics in between,
/// then propagates through unguarded pure lane-independent VALU ops (and
/// `v_readfirstlane_b32` of already-proven values) in all-group blocks.
///
/// Soundness: unlike wave-local `lane_uniform`, arbitrary SGPRs are NOT assumed
/// group-uniform (a multi-wave compute group's SGPRs may hold wave-varying data
/// such as `v_readfirstlane` of a divergent VGPR). Only inline constants,
/// proven barrier-synchronized constant-address LDS reads, and pure functions
/// thereof enter the set.
pub(crate) fn group_uniform_values(
    p: &Program,
    st: &Structured,
    all_group: &[bool],
) -> HashSet<Value> {
    // Fast O(1) bailout: only programs with both `ds_read_b32` and `s_barrier`
    // can produce barrier-synchronized group-uniform LDS values.
    let mut has_ds_read = false;
    let mut has_barrier = false;
    for (b, blk) in p.blocks.iter().enumerate() {
        for inst in &blk.insts {
            let n = inst.name();
            if n == "ds_read_b32" {
                has_ds_read = true;
            } else if n == "s_barrier" && all_group.get(b).copied().unwrap_or(false) {
                has_barrier = true;
            }
        }
    }
    if !has_ds_read || !has_barrier {
        return HashSet::new();
    }

    let order = ir::reverse_postorder(&p.blocks);
    let mut reachable = vec![false; p.blocks.len()];
    for &b in &order {
        reachable[b] = true;
    }

    // Track constant VGPR values (along with the guard under which each holds)
    // across all reachable blocks so both unguarded `ds_read_b32` and guarded
    // intervening `ds_write_*` constant addresses resolve accurately even after
    // `ir::without_skips`.
    let const_vgprs = compute_const_vgprs(p, st, &order);

    let mut same: HashSet<Value> = HashSet::new();
    for &b in &order {
        if !all_group.get(b).copied().unwrap_or(false) {
            continue;
        }
        let blk = &p.blocks[b];
        for (i, inst) in blk.insts.iter().enumerate() {
            if st.guards[b][i].is_some() {
                continue;
            }
            let name = inst.name();
            match &inst.fields {
                Fields::Ds {
                    addr: Some(Operand::Vector { reg, dwords: 1 }),
                    offset0,
                    offset1,
                    gds: false,
                    ..
                } if name == "ds_read_b32" => {
                    let Some(addr_val) = inst.read(Reg::V(*reg)) else {
                        continue;
                    };
                    let Some(&(base, None)) = const_vgprs.get(&addr_val) else {
                        continue;
                    };
                    let off = u32::from(*offset0) | (u32::from(*offset1) << 8);
                    let Some(byte_addr) = base.checked_add(off) else {
                        continue;
                    };
                    if byte_addr.checked_add(4).is_none_or(|hi| hi > 65536) {
                        continue;
                    }
                    if lds_read_is_group_uniform(
                        p,
                        st,
                        all_group,
                        &reachable,
                        &const_vgprs,
                        b,
                        i,
                        byte_addr,
                    ) {
                        same.extend(inst.writes.iter().map(|w| w.1));
                    }
                }
                Fields::Valu(v) if name == "v_readfirstlane_b32" => {
                    if let Some(Operand::Vector { reg, .. }) = v.src.first()
                        && inst.read(Reg::V(*reg)).is_some_and(|x| same.contains(&x))
                    {
                        same.extend(inst.writes.iter().filter(|w| w.0 != Reg::Scc).map(|w| w.1));
                    }
                }
                Fields::Valu(v)
                    if v.dpp.is_none()
                        && v.sdwa.is_none()
                        && !name.starts_with("v_mbcnt")
                        && !name.starts_with("v_cmpx")
                        && !name.contains("lane") =>
                {
                    let alike = v.src.iter().all(|op| match *op {
                        Operand::Vector { reg, dwords } => {
                            let end = reg.saturating_add(dwords);
                            let mut any = false;
                            let ok = inst
                                .reads
                                .iter()
                                .filter(|r| matches!(r.0, Reg::V(x) if x >= reg && x < end))
                                .all(|r| {
                                    any = true;
                                    same.contains(&r.1)
                                });
                            any && ok
                        }
                        Operand::Scalar { code, .. } if code != NULL => {
                            inst.read(Reg::S(code)).is_some_and(|x| same.contains(&x))
                        }
                        Operand::Const(_) | Operand::Literal(_) => true,
                        _ => false,
                    });
                    let reads_ok = inst.reads.iter().all(|&(reg, val)| {
                        reg == Reg::S(ir::EXEC)
                            || reg == Reg::S(ir::EXEC + 1)
                            || same.contains(&val)
                    });
                    if alike && reads_ok {
                        same.extend(inst.writes.iter().filter(|w| w.0 != Reg::Scc).map(|w| w.1));
                    }
                }
                _ => {}
            }
        }
    }
    same
}

/// Computes compile-time constant VGPR values produced by plain `v_mov_b32`
/// (constant or copy) and `v_add_nc_u32` of constants, paired with the guard
/// `Option<Bool>` under which each value is guaranteed to hold.
fn compute_const_vgprs(
    p: &Program,
    st: &Structured,
    order: &[usize],
) -> HashMap<Value, (u32, Option<Bool>)> {
    let mut consts: HashMap<Value, (u32, Option<Bool>)> = HashMap::new();
    for &b in order {
        let blk = &p.blocks[b];
        for (i, inst) in blk.insts.iter().enumerate() {
            let guard = st.guards[b][i];
            let Fields::Valu(v) = &inst.fields else {
                continue;
            };
            if v.dpp.is_some()
                || v.sdwa.is_some()
                || v.clamp
                || v.omod != 0
                || v.abs != 0
                || v.neg != 0
            {
                continue;
            }
            let Some(Operand::Vector { reg: dst_reg, dwords: 1 }) = v.dst else {
                continue;
            };
            let Some(dst_val) = inst.write(Reg::V(dst_reg)) else {
                continue;
            };
            let resolve = |op: &Operand| -> Option<u32> {
                match *op {
                    Operand::Vector { reg, dwords: 1 } => inst.read(Reg::V(reg)).and_then(|val| {
                        let &(c, vg) = consts.get(&val)?;
                        (vg.is_none() || vg == guard).then_some(c)
                    }),
                    _ => inline_u32_const(op),
                }
            };
            match inst.name() {
                "v_mov_b32" => {
                    if let Some(val) = v.src.first().and_then(resolve) {
                        consts.insert(dst_val, (val, guard));
                    }
                }
                "v_add_nc_u32" => {
                    if let [a, b_op] = v.src.as_slice()
                        && let (Some(va), Some(vb)) = (resolve(a), resolve(b_op))
                    {
                        consts.insert(dst_val, (va.wrapping_add(vb), guard));
                    }
                }
                _ => {}
            }
        }
    }
    consts
}

/// Proves that EVERY backward CFG path from `ds_read_b32` at `(b, i)` hits an
/// all-group `s_barrier` before program entry, with no potentially-aliasing LDS
/// write/atomic to `[byte_addr, byte_addr + 4)` in between.
#[allow(clippy::too_many_arguments)]
fn lds_read_is_group_uniform(
    p: &Program,
    st: &Structured,
    all_group: &[bool],
    reachable: &[bool],
    const_vgprs: &HashMap<Value, (u32, Option<Bool>)>,
    b: usize,
    i: usize,
    byte_addr: u32,
) -> bool {
    let rd_lo = byte_addr;
    let rd_hi = byte_addr + 4;

    // 1. Scan instructions before `i` in the same block `b`.
    for (prev_i, prev) in p.blocks[b].insts[..i].iter().enumerate().rev() {
        if prev.name() == "s_barrier" && all_group[b] {
            return true;
        }
        if ds_write_may_overlap(prev, st.guards[b][prev_i], const_vgprs, rd_lo, rd_hi) {
            return false;
        }
    }
    if b == 0 {
        // Reached entry without passing an all-group `s_barrier`.
        return false;
    }

    // 2. Walk backward across all reachable predecessors until every path hits
    //    an all-group `s_barrier`.
    let mut visited_end: HashSet<usize> = HashSet::new();
    let mut stack: Vec<usize> = Vec::new();
    for &pred in &p.blocks[b].preds {
        if reachable.get(pred).copied().unwrap_or(false) && visited_end.insert(pred) {
            stack.push(pred);
        }
    }
    if stack.is_empty() {
        return false;
    }

    while let Some(cur) = stack.pop() {
        let mut hit_barrier = false;
        for (inst_i, inst) in p.blocks[cur].insts.iter().enumerate().rev() {
            if inst.name() == "s_barrier" && all_group.get(cur).copied().unwrap_or(false) {
                hit_barrier = true;
                break;
            }
            if ds_write_may_overlap(inst, st.guards[cur][inst_i], const_vgprs, rd_lo, rd_hi) {
                return false;
            }
        }
        if hit_barrier {
            continue;
        }
        if cur == 0 {
            return false;
        }
        let mut pushed_any = false;
        for &pred in &p.blocks[cur].preds {
            if reachable.get(pred).copied().unwrap_or(false) {
                pushed_any = true;
                if visited_end.insert(pred) {
                    stack.push(pred);
                }
            }
        }
        if !pushed_any {
            return false;
        }
    }
    true
}

/// True if `inst` is a non-GDS LDS write/atomic that may overlap `[rd_lo, rd_hi)`.
/// Conservatively returns `true` for any LDS write/atomic whose exact constant
/// byte range(s) cannot be proved disjoint.
fn ds_write_may_overlap(
    inst: &Inst,
    guard: Option<Bool>,
    const_vgprs: &HashMap<Value, (u32, Option<Bool>)>,
    rd_lo: u32,
    rd_hi: u32,
) -> bool {
    let Fields::Ds {
        addr,
        offset0,
        offset1,
        gds: false,
        ..
    } = &inst.fields
    else {
        return false;
    };
    let name = inst.name();
    // Pure LDS reads and cross-lane shuffles never modify LDS.
    if name.starts_with("ds_read")
        || name.starts_with("ds_swizzle")
        || name.starts_with("ds_permute")
        || name.starts_with("ds_bpermute")
        || name == "ds_nop"
    {
        return false;
    }
    let Some(Operand::Vector { reg, dwords: 1 }) = *addr else {
        return true;
    };
    let Some(addr_val) = inst.read(Reg::V(reg)) else {
        return true;
    };
    let Some(&(base, vg)) = const_vgprs.get(&addr_val) else {
        return true;
    };
    if vg.is_some() && vg != guard {
        return true;
    }
    let Some(ranges) = ds_write_byte_ranges(name, base, *offset0, *offset1) else {
        return true;
    };
    ranges
        .into_iter()
        .any(|(lo, hi)| lo < hi && lo < rd_hi && rd_lo < hi)
}

/// Returns up to two exact `[lo, hi)` LDS byte ranges touched by a constant-base
/// DS write/atomic, or `None` if the instruction's footprint cannot be bounded.
fn ds_write_byte_ranges(
    name: &str,
    base: u32,
    offset0: u8,
    offset1: u8,
) -> Option<[(u32, u32); 2]> {
    if name.contains("2_b32") || name.contains("2_b64") || name.contains("2st64") {
        let elem = if name.contains("b64") { 8u32 } else { 4u32 };
        let scale = if name.contains("2st64") { 64 * elem } else { elem };
        let lo0 = base.checked_add(u32::from(offset0).checked_mul(scale)?)?;
        let hi0 = lo0.checked_add(elem)?;
        let lo1 = base.checked_add(u32::from(offset1).checked_mul(scale)?)?;
        let hi1 = lo1.checked_add(elem)?;
        if hi0 > 65536 || hi1 > 65536 {
            return None;
        }
        return Some([(lo0, hi0), (lo1, hi1)]);
    }
    let offset = u32::from(offset0) | (u32::from(offset1) << 8);
    let elem = if name.ends_with("_b32")
        || name.ends_with("_u32")
        || name.ends_with("_i32")
        || name.ends_with("_f32")
    {
        4
    } else if name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64") {
        8
    } else if name.ends_with("_b96") {
        12
    } else if name.ends_with("_b128") {
        16
    } else if name.ends_with("_u16")
        || name.ends_with("_i16")
        || name.ends_with("_b16")
        || name.ends_with("_b16_d16_hi")
    {
        2
    } else if name.ends_with("_u8")
        || name.ends_with("_i8")
        || name.ends_with("_b8")
        || name.ends_with("_b8_d16_hi")
    {
        1
    } else {
        return None;
    };
    let lo = base.checked_add(offset)?;
    let hi = lo.checked_add(elem)?;
    if hi > 65536 {
        return None;
    }
    Some([(lo, hi), (0, 0)])
}
