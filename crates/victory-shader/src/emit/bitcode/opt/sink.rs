//! [`SINK`]: sinks pure, side-effect-free instructions (including pure DXIL
//! calls such as math intrinsics, `cbufferLoadLegacy`, `getDimensions`, heap
//! handle creation/annotation, and immutable host metadata SRV loads) whose
//! every use lies in a single dominated child block `b` with sole predecessor
//! `a` (`preds[b] == [a]`) from `a` into the start of `b`. This shrinks VGPR
//! live ranges across branches and avoids computing values on untaken paths,
//! without ever sinking into loops or across Phi operands.

use super::super::{Module, Op, Term, V, for_each_operand};

impl Module {
    pub(super) fn sink_single_use(&mut self) {
        if self.blocks.len() <= 1 {
            return;
        }
        let tree = self.dominator_tree();
        let effects = self.effects();
        let n_insts = self.insts.len();
        let mut use_block: Vec<Option<usize>> = vec![None; n_insts];
        let mut prepend: Vec<Vec<u32>> = vec![Vec::new(); self.blocks.len()];
        for _ in 0..4 {
            use_block.fill(None);
            let note = |ub: &mut [Option<usize>], v: V, blk: usize| {
                let V::Inst(i) = v else { return };
                let slot = &mut ub[i as usize];
                match *slot {
                    None => *slot = Some(blk),
                    Some(prev) if prev == blk => {}
                    Some(_) => *slot = Some(usize::MAX),
                }
            };
            for &b in &tree.order {
                let blk = &self.blocks[b];
                // Phi operands must remain in/dominating their predecessor block;
                // pin them by marking multi-block (`usize::MAX`).
                for &p in &blk.phis {
                    for_each_operand(&self.insts[p as usize].op, |v| {
                        note(&mut use_block, v, usize::MAX);
                    });
                }
                for &i in &blk.body {
                    for_each_operand(&self.insts[i as usize].op, |v| {
                        note(&mut use_block, v, b);
                    });
                }
                if let Some(Term::CondBr(c, ..)) = blk.term {
                    note(&mut use_block, c, b);
                }
            }
            let mut changed = false;
            for &a in tree.order.iter().rev() {
                if self.blocks[a].body.is_empty() {
                    continue;
                }
                let mut touched: Vec<usize> = Vec::new();
                let mut kept = Vec::with_capacity(self.blocks[a].body.len());
                for &i in self.blocks[a].body.iter().rev() {
                    let sinkable = match &self.insts[i as usize].op {
                        Op::Bin(..)
                        | Op::Cast(..)
                        | Op::Cmp(..)
                        | Op::Select(..)
                        | Op::Extract(..)
                        | Op::Gep(..) => true,
                        Op::Call(f, args) => self.is_movable_pure_call(&effects, *f, args),
                        _ => false,
                    };
                    if sinkable
                        && let Some(b) = use_block[i as usize]
                        && b != a
                        && b != usize::MAX
                        && tree.preds[b].len() == 1
                        && tree.preds[b][0] == a
                    {
                        if prepend[b].is_empty() {
                            touched.push(b);
                        }
                        prepend[b].push(i);
                        changed = true;
                        continue;
                    }
                    kept.push(i);
                }
                if !touched.is_empty() {
                    kept.reverse();
                    self.blocks[a].body = kept;
                    for b in touched {
                        let mut moved = std::mem::take(&mut prepend[b]);
                        moved.reverse();
                        moved.extend_from_slice(&self.blocks[b].body);
                        self.blocks[b].body = moved;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }
}
