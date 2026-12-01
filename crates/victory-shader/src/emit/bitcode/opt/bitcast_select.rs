//! Phase K2 (`BITCAST`) and Phase K3 (`GUARD_ELIM`) optimization passes.
//!
//! - [`Module::eliminate_select_phi_bitcasts`] (`BITCAST`): rewrites `i32`
//!   `Select` and `Phi` instructions that live inside `f32 -> i32 -> Select/Phi -> f32`
//!   chains directly into `f32`, eliminating both entry and exit `Bitcast`s
//!   with 100% bit-exact semantics (preserving NaN payloads and `-0.0`).
//! - [`Module::eliminate_redundant_guards`] (`GUARD_ELIM`): within each basic
//!   block, propagates backward the guard predicate required by all observable
//!   consumers of a value; when `x = Select(g, new, old)` is only consumed
//!   through pure, non-trapping ops gated by `g` (or a stronger predicate
//!   `g & ...`), replaces `x` directly with `new`, cutting both `Select` count
//!   and long-lived `old` VGPR live ranges.

use super::super::{Attr, Bin, Cast, Const, Inst, Module, Op, Term, Ty, TypeDef, V, for_each_operand};
use super::{map_operands, resolve};

/// Backward liveness-guard lattice for [`Module::eliminate_redundant_guards`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum GuardState {
    /// No observable consumer seen yet.
    Unused,
    /// Every observable consumer of this value only uses it when `V == bool`.
    Need(V, bool),
    /// Used unconditionally, across blocks, by a side-effecting/trapping op,
    /// or under incompatible predicates.
    Any,
}

impl Module {
    /// Returns whether predicate `outer` logically implies `inner == true`
    /// (up to a bounded `And` tree depth).
    fn guard_implies(&self, outer: V, inner: V, depth: u32) -> bool {
        if outer == inner {
            return true;
        }
        if depth == 0 {
            return false;
        }
        let V::Inst(i) = outer else { return false };
        match self.insts[i as usize].op {
            Op::Bin(Bin::And, a, b) => {
                self.guard_implies(a, inner, depth - 1) || self.guard_implies(b, inner, depth - 1)
            }
            _ => false,
        }
    }

    /// Returns whether `outer == true` logically implies `inner == false`
    /// (e.g., `outer = Xor(inner, true)` or `And(Xor(inner, true), _)`).
    fn guard_implies_false(&self, outer: V, inner: V, depth: u32) -> bool {
        if depth == 0 {
            return false;
        }
        let V::Inst(i) = outer else { return false };
        match self.insts[i as usize].op {
            Op::Bin(Bin::Xor, a, b) => {
                (a == inner && self.int_k(b).is_some_and(|(bits, k)| bits == 1 && k == 1))
                    || (b == inner && self.int_k(a).is_some_and(|(bits, k)| bits == 1 && k == 1))
            }
            Op::Bin(Bin::And, a, b) => {
                self.guard_implies_false(a, inner, depth - 1)
                    || self.guard_implies_false(b, inner, depth - 1)
            }
            _ => false,
        }
    }

    fn meet_guard(&self, a: GuardState, b: GuardState) -> GuardState {
        match (a, b) {
            (GuardState::Unused, x) | (x, GuardState::Unused) => x,
            (GuardState::Any, _) | (_, GuardState::Any) => GuardState::Any,
            (GuardState::Need(g1, b1), GuardState::Need(g2, b2)) => {
                if g1 == g2 && b1 == b2 {
                    GuardState::Need(g1, b1)
                } else if b1 && b2 {
                    if self.guard_implies(g1, g2, 4) {
                        GuardState::Need(g2, true)
                    } else if self.guard_implies(g2, g1, 4) {
                        GuardState::Need(g1, true)
                    } else {
                        GuardState::Any
                    }
                } else {
                    GuardState::Any
                }
            }
        }
    }

    /// True if `i` is a pure, non-trapping, block-local-safe value operation
    /// whose result can safely be computed speculatively when discarded by a
    /// downstream `Select`.
    fn is_speculable_pure(&self, i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Bin(op, ..) => !matches!(op, Bin::UDiv | Bin::SDiv | Bin::URem),
            Op::Cast(..) | Op::Cmp(..) | Op::Extract(..) => true,
            // Restrict calls strictly to `Attr::ReadNone` pure math intrinsics
            // (e.g. fabs, fmin, fmax, fma, sat, frc) — never memory/handle ops.
            Op::Call(f, _) => {
                let func = &self.funcs[*f as usize];
                func.attr == Some(Attr::ReadNone)
                    && !func.name.contains("createHandle")
                    && !func.name.contains("annotateHandle")
            }
            _ => false,
        }
    }

    /// Simplifies a single operand `v` when it is only observable under
    /// `GuardState::Need(g, want)`. Works across basic blocks because any
    /// `Select` operand `t`/`f` dominates the `Select`, which dominates `v`'s
    /// consumer.
    fn simplify_under_guard(&self, v: V, guard: GuardState, repl: &[Option<V>]) -> V {
        let mut v = resolve(repl, v);
        let GuardState::Need(g, want) = guard else {
            return v;
        };
        for _ in 0..4 {
            let V::Inst(s) = v else { break };
            let Op::Select(c_s, t_s, f_s) = self.insts[s as usize].op else {
                break;
            };
            if want {
                if self.guard_implies(g, c_s, 4) {
                    v = resolve(repl, t_s);
                } else if self.guard_implies_false(g, c_s, 4) {
                    v = resolve(repl, f_s);
                } else {
                    break;
                }
            } else if c_s == g || self.guard_implies(c_s, g, 4) {
                // Contrapositive: `(c_s => g)` implies `(!g => !c_s)`.
                v = resolve(repl, f_s);
            } else {
                break;
            }
        }
        v
    }

    /// Phase K3 (`GUARD_ELIM`): eliminates redundant guarded `Select(g, t, f)`
    /// instructions and performs per-use operand rewriting (including across
    /// dominating blocks) whenever a consumer is gated by `g`, a stronger
    /// predicate `g & ...`, or its negation.
    pub(super) fn eliminate_redundant_guards(&mut self) -> bool {
        let reached = self.reached();
        let n_insts = self.insts.len();
        if n_insts == 0 {
            return false;
        }
        // Record which block defines each instruction, and mark any instruction
        // used across blocks, in any Phi, or in any CondBr as `pinned`.
        let mut def_block = vec![usize::MAX; n_insts];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                def_block[i as usize] = b;
            }
        }
        let mut pinned = vec![false; n_insts];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(i) = v {
                        pinned[i as usize] = true;
                    }
                });
            }
            for &i in &blk.body {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v
                        && def_block[u as usize] != b
                    {
                        pinned[u as usize] = true;
                    }
                });
            }
            if let Some(Term::CondBr(c, ..)) = blk.term
                && let V::Inst(i) = c
            {
                pinned[i as usize] = true;
            }
        }

        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        let mut state = vec![GuardState::Unused; n_insts];
        let mut changed = false;

        for b in 0..self.blocks.len() {
            if !reached[b] || self.blocks[b].body.is_empty() {
                continue;
            }
            // Seed `state` for instructions in block `b`.
            for &i in &self.blocks[b].body {
                state[i as usize] = if pinned[i as usize] {
                    GuardState::Any
                } else {
                    GuardState::Unused
                };
            }
            // Backward pass across `b.body`.
            for idx in (0..self.blocks[b].body.len()).rev() {
                let i = self.blocks[b].body[idx];
                let cur = state[i as usize];
                if cur == GuardState::Unused {
                    // Check if `i` itself has side effects (must stay live as `Any`).
                    let has_side_effect = match &self.insts[i as usize].op {
                        Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                        Op::Call(f, _) => {
                            super::effect(&self.funcs[*f as usize]) == super::Effect::Writes
                        }
                        _ => false,
                    };
                    if !has_side_effect {
                        continue;
                    }
                    state[i as usize] = GuardState::Any;
                }
                let cur = state[i as usize];
                match self.insts[i as usize].op {
                    Op::Select(c, t, f) => {
                        // Can we eliminate this Select completely under `cur`?
                        let chosen = match cur {
                            GuardState::Need(g, true) if self.guard_implies(g, c, 4) => Some(t),
                            GuardState::Need(g, true) if self.guard_implies_false(g, c, 4) => {
                                Some(f)
                            }
                            GuardState::Need(g, false)
                                if c == g || self.guard_implies(c, g, 4) =>
                            {
                                Some(f)
                            }
                            _ => None,
                        };
                        if let Some(picked) = chosen {
                            let picked = self.simplify_under_guard(picked, cur, &repl);
                            repl[i as usize] = Some(picked);
                            changed = true;
                            if let V::Inst(u) = picked
                                && def_block[u as usize] == b
                            {
                                state[u as usize] = self.meet_guard(state[u as usize], cur);
                            }
                            continue;
                        }
                        let t_guard = match cur {
                            GuardState::Need(g, true) if self.guard_implies(g, c, 4) => {
                                GuardState::Need(g, true)
                            }
                            _ => GuardState::Need(c, true),
                        };
                        let f_guard = match cur {
                            GuardState::Need(g, false) if g == c => GuardState::Need(c, false),
                            _ => GuardState::Need(c, false),
                        };
                        // Per-use simplification of `t` (under `t_guard`) and
                        // `f` (under `f_guard`) — even across dominating blocks.
                        let new_c = self.simplify_under_guard(c, cur, &repl);
                        let new_t = self.simplify_under_guard(t, t_guard, &repl);
                        let new_f = self.simplify_under_guard(f, f_guard, &repl);
                        if new_t == new_f {
                            repl[i as usize] = Some(new_t);
                            changed = true;
                            if let V::Inst(u) = new_t
                                && def_block[u as usize] == b
                            {
                                state[u as usize] = self.meet_guard(state[u as usize], cur);
                            }
                            continue;
                        }
                        if new_c != c || new_t != t || new_f != f {
                            self.insts[i as usize].op = Op::Select(new_c, new_t, new_f);
                            changed = true;
                        }
                        // Propagate guards to `new_c`, `new_t`, `new_f`.
                        if let V::Inst(u) = new_c
                            && def_block[u as usize] == b
                        {
                            state[u as usize] = self.meet_guard(state[u as usize], cur);
                        }
                        if let V::Inst(u) = new_t
                            && def_block[u as usize] == b
                        {
                            state[u as usize] = self.meet_guard(state[u as usize], t_guard);
                        }
                        if let V::Inst(u) = new_f
                            && def_block[u as usize] == b
                        {
                            state[u as usize] = self.meet_guard(state[u as usize], f_guard);
                        }
                    }
                    _ if self.is_speculable_pure(i) => {
                        // Per-use operand rewriting under `cur`: breaks chained
                        // `Select` dependencies even when the inner `Select` has
                        // other consumers (e.g. a false fallback arm).
                        if matches!(cur, GuardState::Need(..)) {
                            let mut op = std::mem::replace(
                                &mut self.insts[i as usize].op,
                                Op::Extract(V::Const(0), 0),
                            );
                            map_operands(&mut op, |v| {
                                let nv = self.simplify_under_guard(v, cur, &repl);
                                if nv != v {
                                    changed = true;
                                }
                                nv
                            });
                            self.insts[i as usize].op = op;
                        }
                        // Collect operands (small fixed count) to avoid borrow conflict.
                        let mut ops = [V::Inst(0); 8];
                        let mut len = 0usize;
                        let mut overflow = false;
                        for_each_operand(&self.insts[i as usize].op, |v| {
                            if len < ops.len() {
                                ops[len] = v;
                                len += 1;
                            } else {
                                overflow = true;
                            }
                        });
                        if overflow {
                            for_each_operand(&self.insts[i as usize].op, |v| {
                                if let V::Inst(u) = v
                                    && def_block[u as usize] == b
                                {
                                    state[u as usize] = GuardState::Any;
                                }
                            });
                        } else {
                            for &v in &ops[..len] {
                                if let V::Inst(u) = v
                                    && def_block[u as usize] == b
                                {
                                    state[u as usize] = self.meet_guard(state[u as usize], cur);
                                }
                            }
                        }
                    }
                    _ => {
                        for_each_operand(&self.insts[i as usize].op, |v| {
                            if let V::Inst(u) = v
                                && def_block[u as usize] == b
                            {
                                state[u as usize] = GuardState::Any;
                            }
                        });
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

    /// Finds the existing `Ty` for `i32` and `f32` without mutating the type
    /// table if either is absent.
    fn find_i32_f32_types(&self) -> Option<(Ty, Ty)> {
        let mut i32_ty = None;
        let mut f32_ty = None;
        for (idx, td) in self.types.iter().enumerate() {
            match td {
                TypeDef::Int(32) => i32_ty = Some(Ty(idx as u32)),
                TypeDef::Float => f32_ty = Some(Ty(idx as u32)),
                _ => {}
            }
        }
        Some((i32_ty?, f32_ty?))
    }

    /// If `v` (of type `i32`) can be converted to `f32` with zero new
    /// instructions (it is a `Bitcast` from `f32`, a 32-bit integer constant,
    /// or `Undef`), returns `Some((unpacked_f32, source_bitcast_inst))`.
    fn unpack_i32_to_f32_free(
        &mut self,
        v: V,
        f32_ty: Ty,
        repl_f32: &[Option<V>],
    ) -> Option<(V, Option<u32>)> {
        match v {
            V::Inst(k) => {
                if let Some(already) = repl_f32.get(k as usize).copied().flatten() {
                    return Some((already, None));
                }
                if let Op::Cast(Cast::Bitcast, inner) = self.insts[k as usize].op
                    && self.type_of(inner) == f32_ty
                {
                    return Some((inner, Some(k)));
                }
                None
            }
            V::Const(c) => match self.consts[c as usize].1 {
                Const::Int(bits) if self.int_bits(self.consts[c as usize].0) == Some(32) => {
                    Some((self.f32(bits as u32), None))
                }
                Const::Undef => Some((self.undef(f32_ty), None)),
                _ => None,
            },
            _ => None,
        }
    }

    /// Phase K2 (`BITCAST`): converts `i32` `Select` and `Phi` nodes that
    /// sit inside `f32 -> i32 -> Select/Phi -> f32` round-trips into native
    /// `f32` operations whenever doing so strictly reduces `Bitcast` count.
    pub(super) fn eliminate_select_phi_bitcasts(&mut self) -> bool {
        let Some((i32_ty, f32_ty)) = self.find_i32_f32_types() else {
            return false;
        };
        let reached = self.reached();
        let n_insts = self.insts.len();
        if n_insts == 0 {
            return false;
        }
        // Count total uses and `Bitcast(-> f32)` uses for every instruction.
        let mut total_uses = vec![0u32; n_insts];
        let mut bc_f32_uses = vec![0u32; n_insts];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                let is_bc_to_f32 = self.insts[i as usize].ty == f32_ty
                    && matches!(self.insts[i as usize].op, Op::Cast(Cast::Bitcast, _));
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v {
                        total_uses[u as usize] = total_uses[u as usize].saturating_add(1);
                        if is_bc_to_f32 {
                            bc_f32_uses[u as usize] = bc_f32_uses[u as usize].saturating_add(1);
                        }
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                total_uses[c as usize] = total_uses[c as usize].saturating_add(1);
            }
        }

        // Track converted instructions:
        // - `converted_to_f32[s] = Some(V::Inst(f32_id))` where `f32_id` is the
        //   native `f32` value corresponding to original `i32` instruction `s`.
        //   When `n_other == 0`, `f32_id == s` (mutated in-place).
        //   When `n_other > 0`, `f32_id` is a new `f32` `Select` emitted right
        //   before `s`, and `s` itself becomes `Bitcast(f32_id -> i32)` so all
        //   non-bitcast `i32` users keep reading `s` with zero type mismatch!
        let mut converted_to_f32: Vec<Option<V>> = vec![None; n_insts];
        let mut any_changed = false;

        // Pass A: Convert `i32` `Phi` nodes whose EVERY non-self use is
        // `Bitcast(-> f32)` whenever converting strictly reduces `Bitcast`
        // count (or eliminates all output bitcasts with zero inserted casts).
        for b in 0..self.blocks.len() {
            if !reached[b] || self.blocks[b].phis.is_empty() {
                continue;
            }
            let phis = self.blocks[b].phis.clone();
            for p in phis {
                let inst_ty = self.insts[p as usize].ty;
                if inst_ty != i32_ty || bc_f32_uses[p as usize] == 0 {
                    continue;
                }
                let Op::Phi(inc) = self.insts[p as usize].op.clone() else {
                    continue;
                };
                if inc.is_empty() {
                    continue;
                }
                let self_uses = inc.iter().filter(|&&(v, _)| v == V::Inst(p)).count() as u32;
                let ext_uses = total_uses[p as usize].saturating_sub(self_uses);
                if bc_f32_uses[p as usize] != ext_uses {
                    continue;
                }
                // Cost model: count saved bitcasts (output bitcasts + single-use
                // input bitcasts) vs newly inserted bitcasts on non-free edges.
                let mut saved = bc_f32_uses[p as usize];
                let mut added = 0u32;
                let mut edge_plans: Vec<(Option<V>, V, usize)> = Vec::with_capacity(inc.len());
                for &(v, from) in &inc {
                    if v == V::Inst(p) {
                        edge_plans.push((Some(V::Inst(p)), v, from));
                    } else if let Some((unpacked, src_bc)) =
                        self.unpack_i32_to_f32_free(v, f32_ty, &converted_to_f32)
                    {
                        if let Some(sk) = src_bc
                            && total_uses[sk as usize] == 1
                        {
                            saved += 1;
                        }
                        edge_plans.push((Some(unpacked), v, from));
                    } else {
                        added += 1;
                        edge_plans.push((None, v, from));
                    }
                }
                if saved <= added {
                    continue;
                }
                let mut new_inc = Vec::with_capacity(inc.len());
                for (plan, orig_v, from) in edge_plans {
                    let val = match plan {
                        Some(v) => v,
                        None => {
                            let bc_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: f32_ty,
                                op: Op::Cast(Cast::Bitcast, orig_v),
                            });
                            self.blocks[from].body.push(bc_id);
                            if let V::Inst(u) = orig_v
                                && (u as usize) < n_insts
                            {
                                bc_f32_uses[u as usize] = bc_f32_uses[u as usize].saturating_add(1);
                            }
                            V::Inst(bc_id)
                        }
                    };
                    new_inc.push((val, from));
                }
                self.insts[p as usize].ty = f32_ty;
                self.insts[p as usize].op = Op::Phi(new_inc);
                converted_to_f32[p as usize] = Some(V::Inst(p));
                any_changed = true;
            }
        }

        // Pass B: Walk blocks in postorder (bottom-up) and instructions in
        // reverse within each block so converting a downstream `Select` exposes
        // a fresh `Bitcast(-> f32)` consumer for upstream `Select`s in the same
        // sweep!
        let tree = self.dominator_tree();
        for &b in tree.order.iter().rev() {
            if self.blocks[b].body.is_empty() {
                continue;
            }
            let old_body = std::mem::take(&mut self.blocks[b].body);
            // Build `new_body` in reverse, then reverse at the end.
            let mut rev_body: Vec<u32> = Vec::with_capacity(old_body.len());
            for &s in old_body.iter().rev() {
                let ty = self.insts[s as usize].ty;
                if ty != i32_ty {
                    rev_body.push(s);
                    continue;
                }
                let Op::Select(c, t, f) = self.insts[s as usize].op else {
                    rev_body.push(s);
                    continue;
                };
                let n_bc = bc_f32_uses[s as usize];
                if n_bc == 0 {
                    rev_body.push(s);
                    continue;
                }
                let n_other = total_uses[s as usize].saturating_sub(n_bc);

                let t_free = self.unpack_i32_to_f32_free(t, f32_ty, &converted_to_f32);
                let f_free = self.unpack_i32_to_f32_free(f, f32_ty, &converted_to_f32);

                // Exact cost model: count eliminated bitcasts vs added bitcasts.
                let mut saved = n_bc;
                if let Some((_, Some(tk))) = t_free
                    && total_uses[tk as usize] == 1
                {
                    saved += 1;
                }
                if let Some((_, Some(fk))) = f_free
                    && total_uses[fk as usize] == 1
                    && t_free.and_then(|x| x.1) != Some(fk)
                {
                    saved += 1;
                }
                let mut added = 0u32;
                if t_free.is_none() {
                    added += 1;
                }
                if f_free.is_none() && f != t {
                    added += 1;
                }
                if n_other > 0 {
                    added += 1;
                }

                if saved <= added {
                    rev_body.push(s);
                    continue;
                }

                let mut pre_casts: Vec<u32> = Vec::new();
                let new_t = match t_free {
                    Some((v, _)) => v,
                    None => {
                        let bc_id = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: f32_ty,
                            op: Op::Cast(Cast::Bitcast, t),
                        });
                        pre_casts.push(bc_id);
                        if let V::Inst(tu) = t
                            && (tu as usize) < n_insts
                        {
                            bc_f32_uses[tu as usize] = bc_f32_uses[tu as usize].saturating_add(1);
                        }
                        V::Inst(bc_id)
                    }
                };
                let new_f = if f == t {
                    new_t
                } else {
                    match f_free {
                        Some((v, _)) => v,
                        None => {
                            let bc_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: f32_ty,
                                op: Op::Cast(Cast::Bitcast, f),
                            });
                            pre_casts.push(bc_id);
                            if let V::Inst(fu) = f
                                && (fu as usize) < n_insts
                            {
                                bc_f32_uses[fu as usize] =
                                    bc_f32_uses[fu as usize].saturating_add(1);
                            }
                            V::Inst(bc_id)
                        }
                    }
                };

                if n_other > 0 {
                    // Emit a new native `f32` `Select` right before `s`, and
                    // turn `s` into `Bitcast(f32_id -> i32)` so `s` keeps type
                    // `i32` for all remaining `i32` users!
                    let f32_id = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: f32_ty,
                        op: Op::Select(c, new_t, new_f),
                    });
                    self.insts[s as usize].op = Op::Cast(Cast::Bitcast, V::Inst(f32_id));
                    converted_to_f32[s as usize] = Some(V::Inst(f32_id));
                    // Execution order: pre_casts -> f32_id -> s; reversed: s, f32_id, pre_casts.rev()
                    rev_body.push(s);
                    rev_body.push(f32_id);
                } else {
                    // Every user of `s` is `Bitcast(-> f32)`: mutate `s` in place.
                    self.insts[s as usize].ty = f32_ty;
                    self.insts[s as usize].op = Op::Select(c, new_t, new_f);
                    converted_to_f32[s as usize] = Some(V::Inst(s));
                    rev_body.push(s);
                }
                for bc_id in pre_casts.into_iter().rev() {
                    rev_body.push(bc_id);
                }
                any_changed = true;
            }
            rev_body.reverse();
            self.blocks[b].body = rev_body;
        }

        if !any_changed {
            return false;
        }

        // Replace every `Bitcast(src -> f32)` whose `src` was converted to `f32`
        // directly with `converted_to_f32[src]`.
        let total_now = self.insts.len();
        let mut bc_repl: Vec<Option<V>> = vec![None; total_now];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.insts[i as usize].ty == f32_ty
                    && let Op::Cast(Cast::Bitcast, V::Inst(src)) = self.insts[i as usize].op
                    && (src as usize) < n_insts
                    && let Some(new_f32) = converted_to_f32[src as usize]
                {
                    bc_repl[i as usize] = Some(new_f32);
                }
            }
        }

        let (blocks, insts) = (&mut self.blocks, &mut self.insts);
        for (b, blk) in blocks.iter_mut().enumerate() {
            if !reached[b] {
                continue;
            }
            blk.body.retain(|&i| bc_repl[i as usize].is_none());
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&bc_repl, v));
            }
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&bc_repl, c), t, f));
            }
        }
        true
    }
}
