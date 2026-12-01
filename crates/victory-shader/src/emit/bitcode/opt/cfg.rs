//! [`CFG`]: Control-Flow Graph simplification (`SimplifyCFG`).
//!
//! Eliminates the heavy CFG fragmentation produced by RDNA branch
//! structurization and dead-branch pruning:
//! 1. Collapses `CondBr(c, T, T)` into `Br(T)`.
//! 2. Collapses empty `if/else` diamonds whose branches carry identical `Phi`
//!    values into a single `Br(M)`, exposing the branch condition to `DEAD`.
//! 3. Bypasses empty trampoline blocks (`0` phis, `0` body, `Br(M)`) whenever
//!    redirecting a predecessor does not create conflicting `Phi` edges.
//! 4. Merges single-predecessor `Br` chains (`A -> Br(B)` with `preds[B] == [A]`
//!    and `B.phis.is_empty()`), unlocking intra-block `LOADS` CSE and
//!    `GUARD_ELIM` across formerly split straight-line code.

use super::super::{Module, Op, Term, V, successors};

impl Module {
    /// Runs one full pass of CFG simplification, returning whether the CFG
    /// changed.
    pub(super) fn simplify_cfg(&mut self) -> bool {
        if self.blocks.len() <= 1 {
            return false;
        }
        let mut any_changed = false;
        for _ in 0..32 {
            let mut changed = false;
            changed |= self.collapse_same_target_branches();
            changed |= self.collapse_empty_diamonds();
            changed |= self.bypass_empty_trampolines();
            changed |= self.merge_single_pred_blocks();
            if changed {
                self.prune_unreachable_phi_edges();
                any_changed = true;
            } else {
                break;
            }
        }
        any_changed
    }

    /// Computes incoming predecessor lists over reachable blocks only.
    fn reachable_preds(&self, reached: &[bool]) -> Vec<Vec<usize>> {
        let mut preds = vec![Vec::new(); self.blocks.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &s in successors(blk.term).iter() {
                preds[s].push(b);
            }
        }
        preds
    }

    /// Returns the incoming value for predecessor `from` in every `Phi` of
    /// block `target`, if every `Phi` has a matching entry.
    fn phi_values_from(&self, target: usize, from: usize) -> Option<Vec<V>> {
        let phis = &self.blocks[target].phis;
        let mut vals = Vec::with_capacity(phis.len());
        for &p in phis {
            let Op::Phi(inc) = &self.insts[p as usize].op else {
                return None;
            };
            let v = inc.iter().find(|&&(_, f)| f == from).map(|&(v, _)| v)?;
            vals.push(v);
        }
        Some(vals)
    }

    /// 1. `CondBr(c, T, T) -> Br(T)`, deduplicating `(v, B)` in `T`'s `Phi`s.
    fn collapse_same_target_branches(&mut self) -> bool {
        let reached = self.reached();
        let mut changed = false;
        for b in 0..self.blocks.len() {
            if !reached[b] {
                continue;
            }
            let Some(Term::CondBr(_, t, f)) = self.blocks[b].term else {
                continue;
            };
            if t != f {
                continue;
            }
            // Verify every Phi in `t` agrees on the value from `b`.
            let consistent = self.blocks[t].phis.iter().all(|&p| {
                let Op::Phi(inc) = &self.insts[p as usize].op else {
                    return false;
                };
                let mut first = None;
                for &(v, from) in inc {
                    if from == b {
                        match first {
                            None => first = Some(v),
                            Some(prev) if prev == v => {}
                            Some(_) => return false,
                        }
                    }
                }
                true
            });
            if !consistent {
                continue;
            }
            self.blocks[b].term = Some(Term::Br(t));
            for n in 0..self.blocks[t].phis.len() {
                let p = self.blocks[t].phis[n];
                if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                    let mut seen_b = false;
                    inc.retain(|&(_, from)| {
                        if from == b {
                            if seen_b {
                                return false;
                            }
                            seen_b = true;
                        }
                        true
                    });
                }
            }
            changed = true;
        }
        changed
    }

    /// 2. Collapses empty `if-then` / `if-else` diamonds whose branches
    ///    perform no work and deliver identical `Phi` values into the merge.
    fn collapse_empty_diamonds(&mut self) -> bool {
        let reached = self.reached();
        let preds = self.reachable_preds(&reached);
        let mut touched = vec![false; self.blocks.len()];
        let mut changed = false;
        for b in 0..self.blocks.len() {
            if !reached[b] || touched[b] {
                continue;
            }
            let Some(Term::CondBr(_, t, f)) = self.blocks[b].term else {
                continue;
            };
            if t == f || touched[t] || touched[f] {
                continue;
            }
            let t_empty = t != 0
                && t != b
                && preds[t].len() == 1
                && self.blocks[t].phis.is_empty()
                && self.blocks[t].body.is_empty();
            let f_empty = f != 0
                && f != b
                && preds[f].len() == 1
                && self.blocks[f].phis.is_empty()
                && self.blocks[f].body.is_empty();

            // Case A: symmetric empty diamond `b -> (t -> m, f -> m)`
            if t_empty
                && f_empty
                && let (Some(Term::Br(mt)), Some(Term::Br(mf))) =
                    (self.blocks[t].term, self.blocks[f].term)
                && mt == mf
                && !touched[mt]
                && mt != b
                && mt != t
                && mt != f
                && let (Some(vt), Some(vf)) =
                    (self.phi_values_from(mt, t), self.phi_values_from(mt, f))
                && vt == vf
                && !self.blocks[mt].phis.iter().any(|&p| {
                    matches!(&self.insts[p as usize].op, Op::Phi(inc) if inc.iter().any(|&(_, from)| from == b))
                })
            {
                self.blocks[b].term = Some(Term::Br(mt));
                for (idx, &v) in vt.iter().enumerate() {
                    let p = self.blocks[mt].phis[idx];
                    if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                        inc.retain(|&(_, from)| from != t && from != f);
                        inc.push((v, b));
                    }
                }
                touched[b] = true;
                touched[t] = true;
                touched[f] = true;
                touched[mt] = true;
                changed = true;
                continue;
            }

            // Case B: asymmetric empty `if-then` (`t -> Br(f)`)
            if t_empty
                && matches!(self.blocks[t].term, Some(Term::Br(x)) if x == f)
                && f != b
                && let (Some(vt), Some(vb)) =
                    (self.phi_values_from(f, t), self.phi_values_from(f, b))
                && vt == vb
            {
                self.blocks[b].term = Some(Term::Br(f));
                for n in 0..self.blocks[f].phis.len() {
                    let p = self.blocks[f].phis[n];
                    if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                        inc.retain(|&(_, from)| from != t);
                    }
                }
                touched[b] = true;
                touched[t] = true;
                touched[f] = true;
                changed = true;
                continue;
            }

            // Case C: asymmetric empty `if-else` (`f -> Br(t)`)
            if f_empty
                && matches!(self.blocks[f].term, Some(Term::Br(x)) if x == t)
                && t != b
                && let (Some(vf), Some(vb)) =
                    (self.phi_values_from(t, f), self.phi_values_from(t, b))
                && vf == vb
            {
                self.blocks[b].term = Some(Term::Br(t));
                for n in 0..self.blocks[t].phis.len() {
                    let p = self.blocks[t].phis[n];
                    if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                        inc.retain(|&(_, from)| from != f);
                    }
                }
                touched[b] = true;
                touched[f] = true;
                touched[t] = true;
                changed = true;
            }
        }
        changed
    }

    /// 3. Bypasses empty trampoline blocks (`0` phis, `0` body, `Br(M)`).
    fn bypass_empty_trampolines(&mut self) -> bool {
        let reached = self.reached();
        let preds = self.reachable_preds(&reached);
        let mut touched = vec![false; self.blocks.len()];
        let mut changed = false;
        for b in 1..self.blocks.len() {
            if !reached[b] || touched[b] || preds[b].is_empty() {
                continue;
            }
            if !self.blocks[b].phis.is_empty() || !self.blocks[b].body.is_empty() {
                continue;
            }
            let Some(Term::Br(m)) = self.blocks[b].term else {
                continue;
            };
            if m == b || touched[m] {
                continue;
            }
            let Some(vals_from_b) = self.phi_values_from(m, b) else {
                continue;
            };
            // Deduplicate predecessors list for iteration.
            let mut unique_preds = preds[b].clone();
            unique_preds.sort_unstable();
            unique_preds.dedup();
            if unique_preds.iter().any(|&p| touched[p]) {
                continue;
            }

            let mut redirected_all = true;
            let mut redirected_any = false;
            for &p in &unique_preds {
                if p == b {
                    redirected_all = false;
                    continue;
                }
                // Check if `p` already branches to `m` (or already has an entry
                // in `m`'s Phis from an earlier redirect this round).
                let p_already_to_m = successors(self.blocks[p].term).contains(&m);
                let p_in_m_phis = !vals_from_b.is_empty()
                    && self.blocks[m].phis.iter().any(|&phi| {
                        matches!(&self.insts[phi as usize].op, Op::Phi(inc) if inc.iter().any(|&(_, from)| from == p))
                    });
                if p_already_to_m || p_in_m_phis {
                    // Only safe to redirect when `m` has no Phis or `p`'s
                    // existing Phi values in `m` match `vals_from_b` exactly.
                    if !vals_from_b.is_empty()
                        && self.phi_values_from(m, p).as_ref() != Some(&vals_from_b)
                    {
                        redirected_all = false;
                        continue;
                    }
                }
                // Redirect every edge `p -> b` to `m`.
                let new_term = match self.blocks[p].term {
                    Some(Term::Br(t)) if t == b => Some(Term::Br(m)),
                    Some(Term::CondBr(c, t, f)) if t == b || f == b => {
                        let nt = if t == b { m } else { t };
                        let nf = if f == b { m } else { f };
                        if nt == nf {
                            Some(Term::Br(nt))
                        } else {
                            Some(Term::CondBr(c, nt, nf))
                        }
                    }
                    _ => {
                        redirected_all = false;
                        continue;
                    }
                };
                self.blocks[p].term = new_term;
                if !vals_from_b.is_empty() && !p_in_m_phis {
                    for (idx, &v) in vals_from_b.iter().enumerate() {
                        let phi = self.blocks[m].phis[idx];
                        if let Op::Phi(inc) = &mut self.insts[phi as usize].op {
                            inc.push((v, p));
                        }
                    }
                }
                touched[p] = true;
                redirected_any = true;
            }
            if redirected_any {
                if redirected_all && !vals_from_b.is_empty() {
                    for n in 0..self.blocks[m].phis.len() {
                        let phi = self.blocks[m].phis[n];
                        if let Op::Phi(inc) = &mut self.insts[phi as usize].op {
                            inc.retain(|&(_, from)| from != b);
                        }
                    }
                }
                touched[b] = true;
                touched[m] = true;
                changed = true;
            }
        }
        changed
    }

    /// 4. Merges `A -> Br(B)` whenever `B` has `A` as its sole reachable
    ///    predecessor, `B != 0`, `B != A`, and `B.phis.is_empty()`.
    fn merge_single_pred_blocks(&mut self) -> bool {
        let reached = self.reached();
        let preds = self.reachable_preds(&reached);
        let mut pred_count: Vec<usize> = preds.iter().map(Vec::len).collect();
        let mut merged = vec![false; self.blocks.len()];
        let mut changed = false;

        for a in 0..self.blocks.len() {
            if !reached[a] || merged[a] {
                continue;
            }
            loop {
                let Some(Term::Br(b)) = self.blocks[a].term else {
                    break;
                };
                if b == 0
                    || b == a
                    || merged[b]
                    || pred_count[b] != 1
                    || !self.blocks[b].phis.is_empty()
                {
                    break;
                }
                let b_body = std::mem::take(&mut self.blocks[b].body);
                let b_term = self.blocks[b].term.take();
                self.blocks[a].body.extend(b_body);
                self.blocks[a].term = b_term;
                merged[b] = true;
                pred_count[b] = 0;
                // Rewrite `Phi` predecessor references `b -> a` in every
                // successor of `b`. Because `a` previously ended in `Br(b)`,
                // `a` had no prior edge to any successor of `b`.
                for &s in successors(b_term).iter() {
                    for n in 0..self.blocks[s].phis.len() {
                        let phi = self.blocks[s].phis[n];
                        if let Op::Phi(inc) = &mut self.insts[phi as usize].op {
                            for entry in inc.iter_mut() {
                                if entry.1 == b {
                                    entry.1 = a;
                                }
                            }
                        }
                    }
                }
                changed = true;
            }
        }
        changed
    }

    /// Strips `Phi` incoming entries referencing unreachable blocks and clears
    /// unreachable blocks' bodies/phis.
    fn prune_unreachable_phi_edges(&mut self) {
        let reached = self.reached();
        let (blocks, insts) = (&mut self.blocks, &mut self.insts);
        for (b, blk) in blocks.iter_mut().enumerate() {
            if reached[b] {
                for &p in &blk.phis {
                    if let Op::Phi(inc) = &mut insts[p as usize].op {
                        inc.retain(|&(_, from)| reached[from]);
                    }
                }
            } else {
                blk.phis.clear();
                blk.body.clear();
            }
        }
    }
}
