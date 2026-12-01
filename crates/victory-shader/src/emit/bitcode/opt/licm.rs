//! [`LICM`]: Loop-Invariant Code Motion over natural loops.
//!
//! Identifies natural loops via dominator-tree backedges (`latch -> header`
//! where `header` dominates `latch`), processes loops innermost-first, and
//! hoists trap-free pure instructions (arithmetic, casts, compares, selects,
//! constant-table loads, pure math intrinsics, `cbufferLoadLegacy`,
//! `getDimensions`, heap handle construction, and immutable host metadata
//! SRV loads) from unconditionally-executed loop blocks into the loop's
//! unique outside predecessor (`preheader`).
//!
//! Preserves CFG topology and SSA dominance without inserting new blocks.

use super::super::{Bin, Module, Op, V, for_each_operand, successors};
use super::{Effect, Tree};

/// True if block `a` dominates block `b` in `tree` (both must be reachable).
#[inline]
fn dominates(idom: &[usize], a: usize, mut b: usize) -> bool {
    loop {
        if b == a {
            return true;
        }
        if b == 0 {
            return false;
        }
        let next = idom[b];
        if next == usize::MAX || next == b {
            return false;
        }
        b = next;
    }
}

impl Module {
    /// True if instruction `i` is a trap-free, side-effect-free operation
    /// whose result depends solely on its operands and may safely be hoisted
    /// out of a natural loop into its preheader.
    fn is_licm_hoistable(&self, effects: &[Effect], i: u32) -> bool {
        let inst = &self.insts[i as usize];
        match &inst.op {
            Op::Bin(op, ..) => {
                // Integer division/remainder can trap on a zero divisor.
                if matches!(op, Bin::SDiv | Bin::UDiv | Bin::URem)
                    && self.int_bits(inst.ty).is_some()
                {
                    return false;
                }
                true
            }
            Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) | Op::Gep(..) => true,
            Op::Load(p) => {
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                matches!(base, V::Global(g) if self.globals[g as usize].init.is_some())
            }
            Op::Call(f, args) => self.is_movable_pure_call(effects, *f, args),
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Phi(_) => false,
        }
    }

    /// Runs [`super::LICM`] over all natural loops with a unique outside
    /// preheader. Returns whether at least one instruction was hoisted.
    pub(super) fn hoist_loop_invariants(&mut self) -> bool {
        if self.blocks.len() <= 1 {
            return false;
        }
        let tree: Tree = self.dominator_tree();
        let n_blocks = self.blocks.len();

        // Collect natural-loop backedges grouped by header.
        let mut latches: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];
        let mut has_loop = false;
        for &u in &tree.order {
            for &h in successors(self.blocks[u].term).iter() {
                if dominates(&tree.idom, h, u) {
                    latches[h].push(u);
                    has_loop = true;
                }
            }
        }
        if !has_loop {
            return false;
        }

        let effects = self.effects();
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            let blk = &self.blocks[b];
            for &i in blk.phis.iter().chain(&blk.body) {
                def_block[i as usize] = b;
            }
        }

        let mut in_loop = vec![false; n_blocks];
        let mut work = Vec::new();
        let mut changed = false;

        // Walk headers in reverse RPO so inner loops hoist before outer loops:
        // invariants lifted out of an inner loop immediately become eligible
        // to lift out of enclosing loops in the same pass.
        for &h in tree.order.iter().rev() {
            if latches[h].is_empty() {
                continue;
            }
            // Build natural loop body by reverse BFS from all latches to `h`.
            in_loop.fill(false);
            in_loop[h] = true;
            work.clear();
            for &l in &latches[h] {
                if !in_loop[l] {
                    in_loop[l] = true;
                    work.push(l);
                }
            }
            while let Some(x) = work.pop() {
                for &p in &tree.preds[x] {
                    if !in_loop[p] {
                        in_loop[p] = true;
                        work.push(p);
                    }
                }
            }

            // Require a unique predecessor of `h` outside the loop (`preheader`).
            let mut preheader = None;
            let mut multiple = false;
            for &p in &tree.preds[h] {
                if !in_loop[p] {
                    match preheader {
                        None => preheader = Some(p),
                        Some(prev) if prev == p => {}
                        Some(_) => {
                            multiple = true;
                            break;
                        }
                    }
                }
            }
            let (false, Some(preheader)) = (multiple, preheader) else {
                continue;
            };

            // Collect loop blocks that have an exit edge leaving the loop.
            let mut exits = Vec::new();
            let mut loop_order = Vec::new();
            for &b in &tree.order {
                if !in_loop[b] {
                    continue;
                }
                loop_order.push(b);
                if successors(self.blocks[b].term)
                    .iter()
                    .any(|&s| !in_loop[s])
                {
                    exits.push(b);
                }
            }

            // Only hoist from blocks guaranteed to execute on every trip of
            // the loop (dominating all latches and all loop-exit blocks).
            let must_exec: Vec<usize> = loop_order
                .into_iter()
                .filter(|&b| {
                    b == h
                        || (latches[h].iter().all(|&l| dominates(&tree.idom, b, l))
                            && exits.iter().all(|&e| dominates(&tree.idom, b, e)))
                })
                .collect();

            // Fixed-point hoist within this loop (handles chains like
            // `base + off -> load -> extract -> mul`).
            for _ in 0..8 {
                let mut loop_changed = false;
                for &b in &must_exec {
                    if self.blocks[b].body.is_empty() {
                        continue;
                    }
                    let body = std::mem::take(&mut self.blocks[b].body);
                    let mut kept = Vec::with_capacity(body.len());
                    for i in body {
                        let hoistable = self.is_licm_hoistable(&effects, i) && {
                            let mut invariant = true;
                            for_each_operand(&self.insts[i as usize].op, |v| {
                                if let V::Inst(op_id) = v {
                                    let db = def_block[op_id as usize];
                                    if db < n_blocks && in_loop[db] {
                                        invariant = false;
                                    }
                                }
                            });
                            invariant
                        };
                        if hoistable {
                            self.blocks[preheader].body.push(i);
                            def_block[i as usize] = preheader;
                            loop_changed = true;
                            changed = true;
                        } else {
                            kept.push(i);
                        }
                    }
                    self.blocks[b].body = kept;
                }
                if !loop_changed {
                    break;
                }
            }
        }
        changed
    }
}
