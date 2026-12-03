//! Clean-up and optimization passes over a finished DXIL [`Module`] before
//! bitcode emission.
//!
//! Every pass here is exact (or guarded by an explicit `VICTORY_SHADER_OPT`
//! flag): the module computes the same results and effects for every input
//! while shrinking CFG/IR complexity for both NVIDIA's DXIL→SASS compiler and
//! SM86 GPU execution.
//!
//! Submodules:
//! - [`simplify`]: GVN / CSE / constant & algebraic folding / branch facts / intra-block load reuse.
//! - [`cfg`]: `SimplifyCFG` (same-target branch collapse, empty trampoline bypass, single-predecessor
//!   block merging, and empty diamond elimination).
//! - [`bitcast_select`]: `BITCAST` (`f32 <-> i32` `Select`/`Phi` round-trip elimination) and
//!   `GUARD_ELIM` (redundant same/stronger-predicate guarded-`Select` elimination).
//! - [`float_opt`]: `FLOAT_SIMPLIFY` post-lowering exact float cleanups (dead `-0.0`
//!   `max_min` elimination and post-`Phi` `legacy_mul` simplification).
//! - [`sink`]: `SINK` (single-use pure instruction and pure-call sinking across branch edges).
//! - [`licm`]: `LICM` (natural-loop invariant code motion into unique preheaders).

mod bitcast_select;
mod cfg;
mod float_opt;
mod licm;
mod simplify;
mod sink;
#[cfg(test)]
mod tests;

use super::{
    Attr, Func, MdDef, Module, Op, Term, Ty, TypeDef, V, for_each_operand, pred, successors,
};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value (dominator-tree CSE/GVN).
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// Not a pass over the module either: the lowering reads the dwords of one
/// console load (`s_buffer_load_dwordx2` to `x16` from an SRV, a
/// `global_load_dwordx2` to `x4`) by one call for every four of them, not
/// by a call each (`lower.rs`, `raw_dwords`). The same bytes are read.
pub const WIDE: u32 = 64;
/// Sinks single-block-use pure instructions across single-predecessor branch
/// edges into their consuming block to shrink VGPR live ranges (SM86
/// register-allocation occupancy optimization).
pub const SINK: u32 = 128;
/// Phase K1: CFG simplification (empty trampoline bypass, single-predecessor
/// block merging, same-target branch collapse, and empty diamond elimination).
pub const CFG: u32 = 256;
/// Phase K2: Typed `Select` / `Phi` `f32 <-> i32` round-trip bitcast elimination.
pub const BITCAST: u32 = 512;
/// Phase K3: Same/stronger-predicate guarded-`Select` elimination.
pub const GUARD_ELIM: u32 = 1024;
/// Phase K4: Algebraic reassociation, self-identities, boolean `Select`
/// reductions, and swapped-operand `FACTS` comparisons.
pub const ALGEBRA: u32 = 2048;
/// Phase K5 (lowering pass, not over the module): hardware-independent float
/// simplifications (`max_min` non-zero constants, `med3` dual-constant clamp,
/// and `legacy_mul` bounded/non-zero fast paths) enabled on non-RDNA hosts too.
pub const FLOAT_SIMPLIFY: u32 = 4096;
/// Phase S3: natural-loop invariant code motion hoisting trap-free pure
/// instructions and pure calls from unconditionally-executed loop blocks into
/// their unique preheader.
pub const LICM: u32 = 8192;

/// The passes over the module.
pub const MODULE: u32 = DEAD
    | FOLD
    | REUSE
    | FACTS
    | LOADS
    | SINK
    | CFG
    | BITCAST
    | GUARD_ELIM
    | ALGEBRA
    | FLOAT_SIMPLIFY
    | LICM;
/// Every pass.
pub const ALL: u32 = MODULE | FIRST | WIDE;
/// Default passes for SM86: every pass enabled (`VICTORY_SHADER_OPT=8191`
/// reverts to pre-Phase-S passes; `VICTORY_SHADER_OPT=255` reverts to
/// pre-Phase-K; `VICTORY_SHADER_OPT=63` reverts to legacy).
pub const DEFAULT: u32 = ALL;

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A rasterizer ordered view.
    pub rovs: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
pub(super) struct Tree {
    pub(super) order: Vec<usize>,
    pub(super) children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    pub(super) preds: Vec<Vec<usize>>,
    /// Immediate dominator per block (`0` for entry, `usize::MAX` if unreachable).
    pub(super) idom: Vec<usize>,
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
pub(super) fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => p ^ 15,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// The comparison with operands swapped (`cmp(swap(p), b, a) == cmp(p, a, b)`).
pub(super) fn swap_pred(p: u8) -> u8 {
    match p {
        // Float predicates: bit 0 = eq, bit 1 = gt, bit 2 = lt, bit 3 = uno.
        // Swapping operands swaps bit 1 and bit 2.
        0..=15 => (p & 0b1001) | ((p & 0b0010) << 1) | ((p & 0b0100) >> 1),
        pred::EQ => pred::EQ,
        pred::NE => pred::NE,
        pred::IUGT => pred::IULT,
        pred::IULT => pred::IUGT,
        pred::IUGE => pred::IULE,
        pred::IULE => pred::IUGE,
        pred::SGT => pred::SLT,
        pred::SLT => pred::SGT,
        pred::SGE => pred::SLE,
        _ => pred::SGE,
    }
}

pub(super) fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
pub(super) fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// What `v` stands for after the replacements so far.
pub(super) fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
pub(super) fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        let has_merge = passes & (FOLD | REUSE | FACTS | LOADS | ALGEBRA) != 0;
        let has_iter =
            has_merge || passes & (CFG | BITCAST | GUARD_ELIM | FLOAT_SIMPLIFY | LICM) != 0;
        if has_iter {
            // Fixed-point loop:
            // 1. SimplifyCFG merges small single-pred blocks & bypasses empty
            //    trampolines first so `merge` sees cleaner blocks for
            //    intra-block `LOADS` CSE and `GUARD_ELIM`.
            // 2. `merge` + `prune` fold constants, CSE, facts, and dead branches.
            // 3. `GUARD_ELIM` strips redundant same/stronger-predicate `Select`
            //    chains and rewrites per-use operands across blocks.
            // 4. `BITCAST` converts `f32 <-> i32` `Select`/`Phi` round-trips.
            // 5. `FLOAT_SIMPLIFY` strips dead `-0.0` `max_min` wrappers and
            //    re-simplifies `legacy_mul` with populated `Phi`/`Select` bounds.
            // 6. `LICM` hoists loop-invariant pure ops and pure calls into
            //    unique preheaders so outer blocks can CSE/reuse them.
            // 7. `drop_dead` removes dead values so the next round's `CFG` can
            //    collapse newly emptied branches/diamonds.
            for _ in 0..4 {
                let mut changed = false;
                if passes & CFG != 0 {
                    changed |= self.simplify_cfg();
                }
                if has_merge {
                    changed |= self.merge(passes);
                }
                if passes & FOLD != 0 {
                    changed |= self.prune();
                }
                if passes & GUARD_ELIM != 0 {
                    changed |= self.eliminate_redundant_guards();
                }
                if passes & BITCAST != 0 {
                    changed |= self.eliminate_select_phi_bitcasts();
                }
                if passes & FLOAT_SIMPLIFY != 0 {
                    changed |= self.optimise_floats();
                }
                if passes & LICM != 0 {
                    changed |= self.hoist_loop_invariants();
                }
                if passes & DEAD != 0 && (changed || passes & CFG != 0) {
                    changed |= self.drop_dead_body();
                }
                if passes & CFG != 0 && changed {
                    changed |= self.simplify_cfg();
                }
                if !changed {
                    break;
                }
            }
        }
        if passes & DEAD != 0 {
            self.drop_dead();
        }
        if passes & SINK != 0 {
            self.sink_single_use();
        }
    }

    /// True if `Op::Call(f, args)` is pure and safe to move across blocks
    /// ([`SINK`] / [`LICM`]). Keeps `dx.op.createHandleFromBinding` anchored
    /// in the entry block for DXIL validation and resource-usage analysis.
    pub(super) fn is_movable_pure_call(&self, effects: &[Effect], f: u32, args: &[V]) -> bool {
        if self.funcs[f as usize].name == "dx.op.createHandleFromBinding" {
            return false;
        }
        match effects[f as usize] {
            Effect::Pure => true,
            Effect::Reads => args.get(1).is_some_and(|&h| self.is_pure_handle(h)),
            _ => false,
        }
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    pub(super) fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            order,
            children,
            preds,
            idom,
        }
    }

    pub(super) fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    pub(crate) fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, super::Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// The bits of a 32-bit float that is a constant, given as one or as a
    /// cast of an integer constant.
    pub(crate) fn float_k(&self, v: V) -> Option<f32> {
        let (v, cast) = match v {
            V::Inst(i) => match self.insts[i as usize].op {
                Op::Cast(super::Cast::Bitcast, x) => (x, true),
                _ => return None,
            },
            _ => (v, false),
        };
        let V::Const(i) = v else { return None };
        match &self.consts[i as usize].1 {
            super::Const::Float(bits) if !cast => Some(f32::from_bits(*bits)),
            super::Const::Int(_) if cast => {
                let (bits, x) = self.int_k(v)?;
                (bits == 32).then_some(f32::from_bits(x as u32))
            }
            _ => None,
        }
    }

    /// For a float that is a number and not an infinity whatever the program
    /// reads: a power of two its magnitude does not pass.
    pub(crate) fn bounded(&self, v: V, depth: u32) -> Option<f32> {
        if let Some(k) = self.float_k(v) {
            return k.is_finite().then(|| k.abs().max(1e-30).log2().ceil());
        }
        let V::Inst(i) = v else { return None };
        let depth = depth.checked_sub(1)?;
        let of = |v: V| self.bounded(v, depth);
        // (A power that overflows, or might with rounding, is no bound.)
        let held = |b: f32| (b < 126.0).then_some(b);
        // Helper for an `i32` value holding IEEE-754 float bits (e.g. inside
        // an `i32` `Select`/`Phi` before `BITCAST` retypes it to `f32`).
        let of_bits = |x: V| -> Option<f32> {
            if let Some((32, bits)) = self.int_k(x) {
                let f = f32::from_bits(bits as u32);
                return f.is_finite().then(|| f.abs().max(1e-30).log2().ceil());
            }
            let V::Inst(j) = x else { return None };
            match &self.insts[j as usize].op {
                Op::Cast(super::Cast::Bitcast, y)
                    if matches!(self.types[self.type_of(*y).0 as usize], TypeDef::Float) =>
                {
                    self.bounded(*y, depth)
                }
                // Masking any subset of bits of a finite f32 (e.g. `& 0xFFFF_E000`
                // RTZ mantissa truncation or `& 0x7FFF_FFFF` sign clear) cannot raise
                // its exponent or create Inf/NaN.
                Op::Bin(super::Bin::And, a, b) => {
                    let other = if self.int_k(*b).is_some_and(|(w, _)| w == 32) {
                        *a
                    } else if self.int_k(*a).is_some_and(|(w, _)| w == 32) {
                        *b
                    } else {
                        return None;
                    };
                    let V::Inst(k) = other else { return None };
                    match &self.insts[k as usize].op {
                        Op::Cast(super::Cast::Bitcast, y)
                            if matches!(self.types[self.type_of(*y).0 as usize], TypeDef::Float) =>
                        {
                            self.bounded(*y, depth)
                        }
                        _ => None,
                    }
                }
                _ => None,
            }
        };
        match &self.insts[i as usize].op {
            Op::Cast(super::Cast::UiToFp | super::Cast::SiToFp, _) => Some(32.0),
            Op::Cast(super::Cast::Bitcast, x) => match *x {
                V::Inst(j) => match &self.insts[j as usize].op {
                    Op::Cast(super::Cast::Bitcast, y) if self.type_of(*y) == self.type_of(v) => {
                        of(*y)
                    }
                    Op::Bin(super::Bin::And, _, _) => of_bits(*x),
                    Op::Select(_, a, b) => Some(of_bits(*a)?.max(of_bits(*b)?)),
                    Op::Phi(inc) if !inc.is_empty() && inc.len() <= 8 => {
                        let mut hi = f32::NEG_INFINITY;
                        for &(val, _) in inc {
                            if val == *x {
                                return None;
                            }
                            hi = hi.max(of_bits(val)?);
                        }
                        Some(hi)
                    }
                    _ => None,
                },
                _ => None,
            },
            Op::Bin(super::Bin::Mul, a, b) => held(of(*a)? + of(*b)?),
            Op::Bin(super::Bin::Add | super::Bin::Sub, a, b) => held(of(*a)?.max(of(*b)?) + 1.0),
            Op::Select(_, a, b) => {
                // Unwrap `max_min`'s `-0.0/+0.0` Select wrapper: when `zeros`
                // holds, the result is `±0.0`, which never exceeds `r`'s bound.
                if let Some(r) = self.unwrap_max_min_select(v) {
                    return of(r);
                }
                Some(of(*a)?.max(of(*b)?))
            }
            Op::Phi(inc) if !inc.is_empty() && inc.len() <= 8 => {
                // Non-cyclic `Phi` (any cycle hits `depth == 0` and returns `None`).
                let mut hi = f32::NEG_INFINITY;
                for &(val, _) in inc {
                    if val == v {
                        return None;
                    }
                    hi = hi.max(of(val)?);
                }
                Some(hi)
            }
            Op::Call(_, args) => {
                let (_, code) = self.int_k(*args.first()?)?;
                match (code, &args[1..]) {
                    // Saturated, a fraction, a cosine or sine (of a number).
                    (7, [_]) => Some(0.0),
                    (6, [x]) => of(*x),
                    (22 | 12 | 13, [x]) => of(*x).map(|_| 0.0),
                    // `exp2(x)` of a finite value: <= 1.0 for `-nonneg` (e.g. Beer-Lambert
                    // transmittance `exp2(-k*d)`), and <= 2^(2^b) when `|x| <= 2^b <= 64`.
                    (21, [x]) => {
                        let b = of(*x)?;
                        if let V::Inst(j) = *x
                            && let Op::Bin(super::Bin::Sub, z, y) = &self.insts[j as usize].op
                            && self.float_k(*z) == Some(0.0)
                            && self.is_nonneg(*y, depth)
                        {
                            return Some(0.0);
                        }
                        (b <= 6.0).then(|| 2.0f32.powf(b).ceil())
                    }
                    // `sqrt(x)` of a provably finite non-negative value stays finite and <= 2^(b/2).
                    (24, [x]) => {
                        let b = of(*x)?;
                        self.is_nonneg(*x, depth).then(|| (b * 0.5).ceil())
                    }
                    (26..=29, [x]) => held(of(*x)? + 1.0),
                    // Of two numbers; or one of them the other way round: the
                    // minimum (36) of a constant and a maximum of another.
                    (35 | 36, [a, b]) => match (of(*a), of(*b)) {
                        (Some(x), Some(y)) => Some(x.max(y)),
                        _ => {
                            let other = if code == 35 { 36 } else { 35 };
                            let (mut inner, k) = if self.float_k(*b).is_some() {
                                (*a, *b)
                            } else {
                                (*b, *a)
                            };
                            let k = self.float_k(k).and_then(|_| of(k))?;
                            // Look through a `max_min` `-0.0/+0.0` Select wrapper
                            // so `min(max_min(x, 0.0), 1.0)` is recognized as clamped!
                            if let Some(unwrapped) = self.unwrap_max_min_select(inner) {
                                inner = unwrapped;
                            }
                            let V::Inst(j) = inner else { return None };
                            let Op::Call(_, inner) = &self.insts[j as usize].op else {
                                return None;
                            };
                            let (_, code) = self.int_k(*inner.first()?)?;
                            let low = inner[1..].iter().find(|x| self.float_k(**x).is_some())?;
                            (code == other).then_some(())?;
                            Some(k.max(of(*low)?))
                        }
                    },
                    (46, [a, b, c]) => held((of(*a)? + of(*b)?).max(of(*c)?) + 1.0),
                    // `legacyF16ToF32(legacyF32ToF16(x))` of a float bounded <= 2^15
                    // (strictly below f16 overflow 65520.0) stays finite and bounded.
                    (131, [h]) => {
                        let V::Inst(j) = *h else { return None };
                        let Op::Call(_, inner) = &self.insts[j as usize].op else {
                            return None;
                        };
                        let (_, 130) = self.int_k(*inner.first()?)? else {
                            return None;
                        };
                        let src = *inner.get(1)?;
                        let b = of(src)?;
                        (b <= 15.0).then_some(b)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Whether `v` is a finite non-zero exact power of two `±2^n` (`-24 <= n <= 24`).
    /// Multiplying any normal `f32` by such a constant only adjusts the exponent
    /// with zero significand rounding, so `FMad(a, k, c)` is bit-identical to
    /// unfused `round(a * k) + c` whenever `c` is bounded.
    pub(crate) fn is_exact_pow2(&self, v: V) -> bool {
        let Some(k) = self.float_k(v) else {
            return false;
        };
        if !k.is_finite() || k == 0.0 {
            return false;
        }
        let bits = k.to_bits();
        let exp = (bits >> 23) & 0xFF;
        let frac = bits & 0x007F_FFFF;
        frac == 0 && (103..=151).contains(&exp)
    }

    /// Whether `a` and `b` denote the exact same SSA float value, looking
    /// through duplicate `Bitcast(x)` instructions emitted when two operands
    /// read the same integer-typed VGPR (never looks through `Sub`/`FAbs`).
    pub(crate) fn same_float_val(&self, a: V, b: V) -> bool {
        if a == b {
            return true;
        }
        let unwrap = |v: V| -> V {
            if let V::Inst(i) = v
                && let Op::Cast(super::Cast::Bitcast, x) = self.insts[i as usize].op
            {
                return x;
            }
            v
        };
        unwrap(a) == unwrap(b)
    }

    /// Whether `v` is provably non-negative (`>= 0.0` or `NaN`, never strictly
    /// `< 0.0`), so adding another non-negative term cannot cancel across zero.
    pub(crate) fn is_nonneg(&self, v: V, depth: u32) -> bool {
        if let Some(k) = self.float_k(v) {
            return k >= 0.0;
        }
        let V::Inst(i) = v else { return false };
        let Some(depth) = depth.checked_sub(1) else {
            return false;
        };
        let nn = |x: V| self.is_nonneg(x, depth);
        match &self.insts[i as usize].op {
            Op::Cast(super::Cast::UiToFp, _) => true,
            Op::Cast(super::Cast::Bitcast, x) => match *x {
                V::Inst(j) => match &self.insts[j as usize].op {
                    Op::Cast(super::Cast::Bitcast, y) if self.type_of(*y) == self.type_of(v) => {
                        nn(*y)
                    }
                    Op::Bin(super::Bin::And, a, b) => {
                        self.int_k(*a)
                            .is_some_and(|(w, k)| w == 32 && (k as u32) & 0x8000_0000 == 0)
                            || self
                                .int_k(*b)
                                .is_some_and(|(w, k)| w == 32 && (k as u32) & 0x8000_0000 == 0)
                    }
                    _ => false,
                },
                _ => false,
            },
            Op::Bin(super::Bin::Mul, a, b) => self.same_float_val(*a, *b) || (nn(*a) && nn(*b)),
            Op::Bin(super::Bin::Add, a, b) => nn(*a) && nn(*b),
            Op::Select(_, a, b) => nn(*a) && nn(*b),
            Op::Call(_, args) => {
                let Some((_, code)) = args.first().and_then(|&x| self.int_k(x)) else {
                    return false;
                };
                match (code, &args[1..]) {
                    // FAbs(6), Saturate(7), Exp(21), Frc(22), Sqrt(24), Rsqrt(25).
                    (6 | 7 | 21 | 22 | 24 | 25, [_]) => true,
                    // FMax(35): non-negative if either side is a non-negative constant
                    // (never NaN) or both sides are provably non-negative/NaN.
                    (35, [a, b]) => {
                        self.float_k(*a).is_some_and(|k| k >= 0.0)
                            || self.float_k(*b).is_some_and(|k| k >= 0.0)
                            || (nn(*a) && nn(*b))
                    }
                    // FMin(36): both sides non-negative/NaN.
                    (36, [a, b]) => nn(*a) && nn(*b),
                    // FMad(46): non-negative product + non-negative addend.
                    (46, [a, b, c]) => (self.same_float_val(*a, *b) || (nn(*a) && nn(*b))) && nn(*c),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Whether lowering an unfused RDNA2 `v_mad_*` / `v_mac_*` (`round(a*b) + c`)
    /// to SM86 fused `FMad` (`FFMA`) is provably free of cancellation-to-negative-
    /// epsilon (`a*b - round(a*b) = -1e-8 -> sqrt/rsq/log2 = NaN`) and exact-zero
    /// bypass (`1.0 - a*b = +2e-8 -> rcp = 5e7` instead of `+Inf`):
    /// 1. Exact power-of-two factor `±2^n` (`-24 <= n <= 24`) with bounded addend
    ///    `c`: zero intermediate significand rounding, bit-identical to unfused.
    /// 2. Same-sign non-negative sum (`a*b >= 0` and `c >= 0`, e.g. `x*x + y*y`
    ///    vector length-squared chains): monotonic, cannot cancel across zero.
    pub(crate) fn fmad_safe_unfused(&self, a: V, b: V, c: V) -> bool {
        if (self.is_exact_pow2(a) || self.is_exact_pow2(b)) && self.bounded(c, 12).is_some() {
            return true;
        }
        (self.same_float_val(a, b) || (self.is_nonneg(a, 8) && self.is_nonneg(b, 8)))
            && self.is_nonneg(c, 8)
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    pub(super) fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// Removes dead instructions and phis from blocks without renumbering
    /// functions/tables (fast inner-loop step); returns whether anything dropped.
    fn drop_dead_body(&mut self) -> bool {
        let effects = self.effects();
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        let mut dropped = false;
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                let before = blk.body.len() + blk.phis.len();
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
                dropped |= blk.body.len() + blk.phis.len() < before;
            } else if !blk.body.is_empty() || !blk.phis.is_empty() {
                blk.body.clear();
                blk.phis.clear();
                dropped = true;
            }
        }
        dropped
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    fn drop_dead(&mut self) {
        self.drop_dead_body();
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if self.funcs[*f as usize].name != "dx.op.annotateHandle" {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let super::Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (super::Const::Int(kind), super::Const::Int(components)) => {
                    Some((*kind, *components))
                }
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                for_each_operand(&inst.op, |v| u.int64 |= wide(self.type_of(v)));
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if name.starts_with("wave") || name.starts_with("quad") {
                    u.wave_ops = true;
                } else if name == "createHandleFromHeap" {
                    match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    }
                } else if name == "annotateHandle" {
                    u.rovs |= annotation(V::Inst(i)).is_some_and(|(kind, _)| kind & 0x2000 != 0);
                } else if name.starts_with("atomic") && name.ends_with(".i64") {
                    u.atomic64 = true;
                } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                    u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                        |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                    );
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }
}
