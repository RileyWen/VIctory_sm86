//! Phase K.2 (`FLOAT_SIMPLIFY` post-lowering pass): exact post-optimization
//! floating-point cleanup over a finished [`Module`].
//!
//! Runs after `FOLD` / `REUSE` / `BITCAST` / `GUARD_ELIM` / `ALGEBRA` have
//! simplified the IR and populated every `Phi`:
//! 1. **Dead `-0.0` sign elimination for `max_min`**: strips the 9-instruction
//!    `-0.0 < +0.0` sign-ordering wrapper around `dx.op.binary.f32(FMax/FMin)`
//!    whenever backward sensitivity analysis proves no consumer can observe
//!    the sign bit of `±0.0` (e.g. fed into float comparisons, `FAbs`, `Cos`,
//!    `FpToSi`/`FpToUi`, non-zero constant `Add`/`Sub`, positive `FMax`,
//!    negative `FMin`, or texture sample coordinates).
//! 2. **Post-lowering `legacy_mul` simplification**: re-evaluates `bounded()`
//!    (now seeing through populated `Phi`s, `Bitcast`s, `max_min` wrappers,
//!    and `clamp(x, c1, c2)` chains) to collapse `0 * anything = 0` guards
//!    into plain `fmul` (or single-operand checks).

use super::super::{Bin, Cast, Module, Op, Term, V, for_each_operand, pred};
use super::{map_operands, resolve};

impl Module {
    /// If `v` is the `max_min` `-0.0/+0.0` wrapper emitted by `lower/mod.rs`:
    /// ```text
    /// r      = dx.op.binary.f32(35 | 36, a, b)
    /// zeros  = icmp eq (and (or bitcast(a), bitcast(b)), 0x7FFF_FFFF), 0
    /// signed = bitcast (and|or bitcast(a), bitcast(b)) to f32
    /// s      = select zeros, signed, r
    /// ```
    /// returns `Some(r)`.
    pub(super) fn unwrap_max_min_select(&self, v: V) -> Option<V> {
        let V::Inst(i) = v else { return None };
        let Op::Select(zeros, signed, r) = self.insts[i as usize].op else {
            return None;
        };
        // `r` must be `dx.op.binary.f32` FMax (35) or FMin (36).
        let V::Inst(ri) = r else { return None };
        let Op::Call(rf, ref rargs) = self.insts[ri as usize].op else {
            return None;
        };
        if !self.funcs[rf as usize].name.ends_with("binary.f32") || rargs.len() != 3 {
            return None;
        }
        let code = self.int_k(rargs[0])?.1;
        if code != 35 && code != 36 {
            return None;
        }
        // `zeros` must be `icmp eq masked, 0` where `masked = and(_, 0x7FFF_FFFF)`.
        let V::Inst(zi) = zeros else { return None };
        let Op::Cmp(pred::EQ, za, zb) = self.insts[zi as usize].op else {
            return None;
        };
        let masked = if self.int_k(zb).is_some_and(|(bits, k)| bits == 32 && k == 0) {
            za
        } else if self.int_k(za).is_some_and(|(bits, k)| bits == 32 && k == 0) {
            zb
        } else {
            return None;
        };
        let V::Inst(mi) = masked else { return None };
        let Op::Bin(Bin::And, ma, mb) = self.insts[mi as usize].op else {
            return None;
        };
        let has_mag = self
            .int_k(ma)
            .is_some_and(|(bits, k)| bits == 32 && k == 0x7FFF_FFFF)
            || self
                .int_k(mb)
                .is_some_and(|(bits, k)| bits == 32 && k == 0x7FFF_FFFF);
        if !has_mag {
            return None;
        }
        // `signed` must be `bitcast i32 -> f32` (or a constant ±0.0 after folding).
        let signed_ok = match signed {
            V::Inst(si) => matches!(self.insts[si as usize].op, Op::Cast(Cast::Bitcast, _)),
            _ => self.float_k(signed).is_some_and(|k| k == 0.0),
        };
        signed_ok.then_some(r)
    }

    /// Runs both post-lowering exact float cleanups (`max_min` dead `-0.0`
    /// sign elimination and post-lowering `legacy_mul` simplification).
    pub(super) fn optimise_floats(&mut self) -> bool {
        let mut changed = false;
        changed |= self.eliminate_dead_signed_zero_max_min();
        changed |= self.simplify_post_legacy_mul();
        changed
    }

    /// 1. Strips `-0.0 < +0.0` sign wrappers around `FMax`/`FMin` when no
    ///    reachable consumer can observe the sign bit of `±0.0`.
    fn eliminate_dead_signed_zero_max_min(&mut self) -> bool {
        let reached = self.reached();
        let n_insts = self.insts.len();
        if n_insts == 0 {
            return false;
        }
        // First collect candidates; bail in O(N) if none exist.
        let mut candidates: Vec<(u32, V)> = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if let Some(r) = self.unwrap_max_min_select(V::Inst(i)) {
                    candidates.push((i, r));
                }
            }
        }
        if candidates.is_empty() {
            return false;
        }

        // Backward sensitivity propagation: `sensitive[i]` is true if the sign
        // bit of `±0.0` in value `i` might affect any observable output.
        let mut sensitive = vec![false; n_insts];
        let mut worklist: Vec<u32> = Vec::new();
        let mark = |v: V, sensitive: &mut [bool], worklist: &mut Vec<u32>| {
            if let V::Inst(u) = v
                && !sensitive[u as usize]
            {
                sensitive[u as usize] = true;
                worklist.push(u);
            }
        };

        // Helper: returns true if `k` is a non-zero finite f32 constant.
        let nonzero_finite = |m: &Self, v: V| -> Option<f32> {
            m.float_k(v).filter(|&k| k != 0.0 && k.is_finite())
        };

        // Seed directly observing consumers.
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                match &self.insts[i as usize].op {
                    // Float comparisons treat -0.0 == +0.0 identically.
                    Op::Cmp(..) => {}
                    // Integer/float arithmetic that only propagates sensitivity
                    // is handled in the backward worklist below.
                    Op::Bin(Bin::Add | Bin::Sub | Bin::Mul, ..) => {}
                    // Float division (`Bin::SDiv` on float type in this IR)
                    // observes divisor sign (`1.0 / -0.0 = -Inf`); conservatively
                    // mark all other binary ops sensitive.
                    Op::Bin(_, a, b) => {
                        mark(*a, &mut sensitive, &mut worklist);
                        mark(*b, &mut sensitive, &mut worklist);
                    }
                    // Converting float to int maps ±0.0 -> 0.
                    Op::Cast(Cast::FpToSi | Cast::FpToUi, _) => {}
                    // Bitcast and all other casts observe raw bits.
                    Op::Cast(_, x) => mark(*x, &mut sensitive, &mut worklist),
                    Op::Select(..) | Op::Phi(..) => {}
                    Op::Call(f, args) => {
                        let name = &self.funcs[*f as usize].name;
                        let code = args.first().and_then(|&a| self.int_k(a)).map(|(_, c)| c);
                        let skips_seed = match (name.as_str(), code) {
                            // `FAbs` (6) and `Cos` (12) destroy the sign of ±0.0.
                            (n, Some(6 | 12)) if n.ends_with("unary.f32") => true,
                            // `Saturate` (7), `Frc` (22), `Round_*` (26..=29) propagate.
                            (n, Some(7 | 22 | 26..=29)) if n.ends_with("unary.f32") => true,
                            // `FMax` (35), `FMin` (36) propagate.
                            (n, Some(35 | 36)) if n.ends_with("binary.f32") => true,
                            // `FMad` (46) propagates.
                            (n, Some(46)) if n.ends_with("tertiary.f32") => true,
                            // Texture sampling coordinates treat -0.0 == +0.0.
                            (n, _)
                                if n.starts_with("dx.op.sample")
                                    && !n.contains("Cmp") =>
                            {
                                true
                            }
                            _ => false,
                        };
                        if !skips_seed {
                            for &a in args {
                                mark(a, &mut sensitive, &mut worklist);
                            }
                        }
                    }
                    // Stores, atomics, extracts, loads, GEPs: conservatively sensitive.
                    op => {
                        for_each_operand(op, |v| mark(v, &mut sensitive, &mut worklist));
                    }
                }
            }
        }

        // Propagate sensitivity backward through propagating ops.
        while let Some(i) = worklist.pop() {
            match &self.insts[i as usize].op {
                Op::Bin(Bin::Add, a, b) => {
                    // `±0.0 + k == k` for any non-zero finite constant `k`.
                    if nonzero_finite(self, *b).is_none() {
                        mark(*a, &mut sensitive, &mut worklist);
                    }
                    if nonzero_finite(self, *a).is_none() {
                        mark(*b, &mut sensitive, &mut worklist);
                    }
                }
                Op::Bin(Bin::Sub, a, b) => {
                    // `±0.0 - k == -k` for any non-zero finite `k`; `k - ±0.0 == k`.
                    if nonzero_finite(self, *b).is_none() {
                        mark(*a, &mut sensitive, &mut worklist);
                    }
                    if nonzero_finite(self, *a).is_none() {
                        mark(*b, &mut sensitive, &mut worklist);
                    }
                }
                Op::Bin(Bin::Mul, a, b) => {
                    mark(*a, &mut sensitive, &mut worklist);
                    mark(*b, &mut sensitive, &mut worklist);
                }
                Op::Select(_, t, f) => {
                    mark(*t, &mut sensitive, &mut worklist);
                    mark(*f, &mut sensitive, &mut worklist);
                }
                Op::Phi(inc) => {
                    for &(v, _) in inc {
                        mark(v, &mut sensitive, &mut worklist);
                    }
                }
                Op::Call(f, args) => {
                    let name = &self.funcs[*f as usize].name;
                    let code = args.first().and_then(|&a| self.int_k(a)).map(|(_, c)| c);
                    match (name.as_str(), code, args.as_slice()) {
                        (n, Some(6 | 12), _) if n.ends_with("unary.f32") => {
                            // `FAbs` / `Cos` destroy sign of ±0.0 even if result is sensitive.
                        }
                        (n, Some(7 | 22 | 26..=29), [_, x]) if n.ends_with("unary.f32") => {
                            mark(*x, &mut sensitive, &mut worklist);
                        }
                        (n, Some(35), [_, a, b]) if n.ends_with("binary.f32") => {
                            // `FMax(±0.0, k) == k` when `k > 0.0`.
                            if !self.float_k(*b).is_some_and(|k| k > 0.0) {
                                mark(*a, &mut sensitive, &mut worklist);
                            }
                            if !self.float_k(*a).is_some_and(|k| k > 0.0) {
                                mark(*b, &mut sensitive, &mut worklist);
                            }
                        }
                        (n, Some(36), [_, a, b]) if n.ends_with("binary.f32") => {
                            // `FMin(±0.0, k) == k` when `k < 0.0`.
                            if !self.float_k(*b).is_some_and(|k| k < 0.0) {
                                mark(*a, &mut sensitive, &mut worklist);
                            }
                            if !self.float_k(*a).is_some_and(|k| k < 0.0) {
                                mark(*b, &mut sensitive, &mut worklist);
                            }
                        }
                        (n, Some(46), [_, a, b, c]) if n.ends_with("tertiary.f32") => {
                            // `FMad(±0.0, x, k) == k` when `k != 0.0` is finite.
                            let c_nz = nonzero_finite(self, *c).is_some();
                            if !c_nz {
                                mark(*a, &mut sensitive, &mut worklist);
                                mark(*b, &mut sensitive, &mut worklist);
                            }
                            mark(*c, &mut sensitive, &mut worklist);
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }

        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        let mut changed = false;
        for (s, r) in candidates {
            if !sensitive[s as usize] {
                repl[s as usize] = Some(r);
                changed = true;
            }
        }
        if !changed {
            return false;
        }
        let (blocks, insts) = (&mut self.blocks, &mut self.insts);
        for (b, blk) in blocks.iter_mut().enumerate() {
            if !reached[b] {
                continue;
            }
            blk.body.retain(|&i| repl[i as usize].is_none());
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        true
    }

    /// Matches `fcmp oeq x, 0.0` (either operand order), returning `Some(x)`.
    fn as_fcmp_oeq_zero(&self, v: V) -> Option<V> {
        let V::Inst(i) = v else { return None };
        let Op::Cmp(pred::OEQ, a, b) = self.insts[i as usize].op else {
            return None;
        };
        if self.float_k(b).is_some_and(|k| k == 0.0) {
            Some(a)
        } else if self.float_k(a).is_some_and(|k| k == 0.0) {
            Some(b)
        } else {
            None
        }
    }

    /// 2. Re-evaluates `legacy_mul` guards after optimization and `Phi`
    ///    population using upgraded `bounded()`.
    fn simplify_post_legacy_mul(&mut self) -> bool {
        let reached = self.reached();
        let n_insts = self.insts.len();
        if n_insts == 0 {
            return false;
        }
        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        let mut changed = false;

        for b in 0..self.blocks.len() {
            if !reached[b] {
                continue;
            }
            for idx in 0..self.blocks[b].body.len() {
                let i = self.blocks[b].body[idx];
                let Op::Select(cond, t_val, f_val) = self.insts[i as usize].op else {
                    continue;
                };
                // Must select `+0.0` on true and `Mul(a, b)` on false.
                if !self.float_k(t_val).is_some_and(|k| k.to_bits() == 0) {
                    continue;
                }
                let V::Inst(mi) = f_val else { continue };
                let Op::Bin(Bin::Mul, a, b_op) = self.insts[mi as usize].op else {
                    continue;
                };
                let not_zero =
                    |x: V| self.float_k(x).is_some_and(|k| k != 0.0 && k.is_finite());

                // Case A: `cond = Or(fcmp oeq a, 0.0, fcmp oeq b, 0.0)`.
                if let V::Inst(ci) = cond
                    && let Op::Bin(Bin::Or, c1, c2) = self.insts[ci as usize].op
                    && let (Some(x1), Some(x2)) =
                        (self.as_fcmp_oeq_zero(c1), self.as_fcmp_oeq_zero(c2))
                    && ((x1 == a && x2 == b_op) || (x1 == b_op && x2 == a))
                {
                    let fa = self.bounded(a, 14).is_some();
                    let fb = self.bounded(b_op, 14).is_some();
                    if a == b_op || (fa && fb) || not_zero(a) || not_zero(b_op) {
                        repl[i as usize] = Some(f_val);
                        changed = true;
                    } else if fa {
                        let keep_cmp = if x1 == a { c1 } else { c2 };
                        self.insts[i as usize].op = Op::Select(keep_cmp, t_val, f_val);
                        changed = true;
                    } else if fb {
                        let keep_cmp = if x1 == b_op { c1 } else { c2 };
                        self.insts[i as usize].op = Op::Select(keep_cmp, t_val, f_val);
                        changed = true;
                    }
                    continue;
                }

                // Case B: single-check `cond = fcmp oeq (a|b), 0.0`.
                if let Some(x) = self.as_fcmp_oeq_zero(cond)
                    && (x == a || x == b_op)
                {
                    let fa = self.bounded(a, 14).is_some();
                    let fb = self.bounded(b_op, 14).is_some();
                    if a == b_op || (fa && fb) || not_zero(a) || not_zero(b_op) {
                        repl[i as usize] = Some(f_val);
                        changed = true;
                    }
                }
            }
        }

        if !changed {
            return false;
        }
        let (blocks, insts) = (&mut self.blocks, &mut self.insts);
        for (b, blk) in blocks.iter_mut().enumerate() {
            if !reached[b] {
                continue;
            }
            blk.body.retain(|&i| repl[i as usize].is_none());
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        true
    }
}
