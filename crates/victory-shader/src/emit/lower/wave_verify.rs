//! Static CFG safety and cost verification for Wave64→Wave32 branch widening.
//!
//! Running a console Wave64 compute program as two 32-lane host waves with
//! `widen()` inserts inter-wave meetings (`group_sync` barriers for 64-thread
//! groups, or per-console-wave `pair_meetings` counters for larger multiples of
//! 64) inside widened branches and loops. An unsafe widening can either hang
//! the GPU (when one host wave exits a loop/branch early and misses a hardware
//! barrier) or burn excessive frame time (when a large multi-wave group widens
//! dozens of spin-waiting loops).
//!
//! This module proves mathematically that a candidate widening is deadlock-free
//! and within bounded cost before accepting it; any shader that fails the gate
//! safely falls back to the existing unsupported warning.

use std::collections::HashSet;

use crate::ir::{self, Exit, Program};
use crate::structure::{LaneExit, Structured};

/// Maximum widened back-edge loops allowed automatically in multi-wave
/// (`group > 64`, `pair_meetings`) mode. Protects against spinning dozens of
/// per-console-wave meetings inside hot loops (cf. commit `255df7c`).
pub(crate) const MAX_PAIR_BACK_EDGES: usize = 4;

/// Maximum total widened branches allowed automatically in multi-wave
/// (`group > 64`, `pair_meetings`) mode.
pub(crate) const MAX_PAIR_WIDE_BRANCHES: usize = 16;

/// Whether the static safe-widening gate (`VICTORY_WAVE_SAFE_WIDE`) is active.
/// Defaults to enabled (`true`) unless explicitly set to `"0"`.
pub(crate) fn safe_wide_enabled() -> bool {
    std::env::var_os("VICTORY_WAVE_SAFE_WIDE").is_none_or(|v| v != "0")
}

/// Static verification result for a `widen()` candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WideStats {
    pub total_wide: usize,
    pub back_edges: usize,
}

/// Strictly verifies that widening `wide` on `p` / `st` is deadlock-free and
/// within bounded synchronization cost.
pub(crate) fn verify_wide_safe(
    p: &Program,
    st: &Structured,
    wide: &HashSet<usize>,
    group: u32,
    pairs: bool,
) -> Result<WideStats, &'static str> {
    if group < 64 || group % 64 != 0 {
        return Err("thread group is not a whole multiple of 64");
    }
    if pairs != (group > 64) {
        return Err("pair-meeting mode does not match group size");
    }
    // Never combine per-host-wave loop exits (`WAVE-LOOPS`) with wave-wide
    // hardware barriers: one host wave can leave the loop while its partner
    // remains inside and waits on a barrier forever.
    if !st.host_wide.is_empty() {
        return Err("per-host-wave loop exit conflicts with wave-wide barriers");
    }

    let order = ir::reverse_postorder(&p.blocks);
    let mut rpo = vec![usize::MAX; p.blocks.len()];
    for (idx, &b) in order.iter().enumerate() {
        rpo[b] = idx;
    }
    let idom = ir::idoms(&p.blocks, &order, &rpo);

    let is_back = |from: usize, to: usize| -> bool {
        let a = rpo.get(from).copied().unwrap_or(usize::MAX);
        let b = rpo.get(to).copied().unwrap_or(usize::MAX);
        a != usize::MAX && b != usize::MAX && b <= a
    };

    // 1. Every original `s_barrier` must remain reachable by every lane in the
    //    CFG (a widened branch must never strand a group barrier on a path
    //    only some lanes/waves take).
    let all = super::all_lane_blocks_of(p, st, pairs)
        .ok_or("program has an indirect exit and cannot prove barrier convergence")?;
    if has_downgraded_barrier(p, &all) {
        return Err("s_barrier is not reachable by all lanes under widened CFG");
    }

    // 2. Every `Exit::End` (`s_endpgm`) reachable in the CFG must be in an
    //    all-lanes block so neither half can exit early while the other half
    //    continues to a barrier.
    if has_asymmetric_end(p, &rpo, &all) {
        return Err("asymmetric s_endpgm reachable under an unwidened per-lane branch");
    }

    // 3. Every widened branch must be a reachable conditional branch, and
    //    every widened back-edge must form a reducible, single-entry natural
    //    loop (its header dominates the latch). Also verify no plain-jump
    //    back-edge jumps to an irreducible (non-dominating) header.
    for (b, e) in st.exits.iter().enumerate() {
        if let LaneExit::Jump(target) = *e
            && is_back(b, target)
            && !dominates(&idom, target, b)
        {
            return Err("plain-jump back-edge targets an irreducible loop header");
        }
    }
    let mut back_edges = 0usize;
    for &b in wide {
        if rpo.get(b).copied().unwrap_or(usize::MAX) == usize::MAX {
            continue;
        }
        let Exit::Branch { taken, not_taken } = p.blocks[b].exit else {
            return Err("widened block is not a conditional branch");
        };
        for target in [taken, not_taken] {
            if is_back(b, target) {
                back_edges += 1;
                if !dominates(&idom, target, b) {
                    return Err("widened back-edge is an irreducible (multi-entry) loop");
                }
            }
        }
    }

    // 4. Multi-wave (`group > 64`) performance gate: prevent widening dozens of
    //    spin-waiting loops in `pair_meetings` mode.
    if pairs && (back_edges > MAX_PAIR_BACK_EDGES || wide.len() > MAX_PAIR_WIDE_BRANCHES) {
        return Err("multi-wave pair-meeting widening exceeds safe performance budget");
    }

    Ok(WideStats {
        total_wide: wide.len(),
        back_edges,
    })
}

fn has_downgraded_barrier(p: &Program, all: &[bool]) -> bool {
    p.blocks.iter().enumerate().any(|(b, blk)| {
        blk.insts.iter().any(|i| i.name() == "s_barrier") && !all.get(b).copied().unwrap_or(false)
    })
}

fn has_asymmetric_end(p: &Program, rpo: &[usize], all: &[bool]) -> bool {
    p.blocks.iter().enumerate().any(|(b, blk)| {
        rpo.get(b).copied().unwrap_or(usize::MAX) != usize::MAX
            && matches!(blk.exit, Exit::End)
            && !all.get(b).copied().unwrap_or(false)
    })
}

fn dominates(idom: &[usize], header: usize, mut node: usize) -> bool {
    loop {
        if node == header {
            return true;
        }
        let next = idom.get(node).copied().unwrap_or(usize::MAX);
        if next == usize::MAX || next == node {
            return false;
        }
        node = next;
    }
}
