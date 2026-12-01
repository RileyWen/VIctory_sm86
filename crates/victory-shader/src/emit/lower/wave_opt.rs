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
        let Some((base, shift)) = match_v0_slice(p, &defs, v0, addr_val) else {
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
                Some(SliceBase::Scalar(inst.read(Reg::S(code))?))
            }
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
                let (SliceBase::Zero, shift) = match_v0_slice(p, defs, v0, inner)? else {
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
