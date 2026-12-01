use super::super::{Attr, Bin, Cast, Const, Module, Op, Term, V, pred};
use super::{
    ALGEBRA, ALL, BITCAST, CFG, DEAD, FACTS, FLOAT_SIMPLIFY, FOLD, GUARD_ELIM, LICM, LOADS, REUSE,
    SINK, mask, signed,
};


/// `main` with one block and a function of each kind of effect.
struct Kit {
    m: Module,
    b: usize,
    pure: V,
    reads: V,
    writes: V,
}

fn kit() -> Kit {
    let mut m = Module::default();
    let i32t = m.int(32);
    let void = m.void();
    let fty = m.func_ty(i32t, vec![i32t, i32t]);
    m.ptr(fty);
    let pure = m.function("dx.op.binary.i32", fty, Some(Attr::ReadNone), false);
    let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
    let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
    let main_ty = m.func_ty(void, vec![]);
    m.ptr(main_ty);
    m.function("main", main_ty, None, true);
    let b = m.new_block();
    Kit {
        m,
        b,
        pure,
        reads,
        writes,
    }
}

fn body(m: &Module, b: usize) -> usize {
    m.blocks[b].body.len()
}

#[test]
fn unread_results_without_effect_are_dropped() {
    let Kit {
        mut m,
        b,
        pure,
        reads,
        writes,
    } = kit();
    let (one, two) = (m.i32(1), m.i32(2));
    let used = m.call(b, reads, vec![one, two]);
    let dead = m.call(b, reads, vec![two, one]);
    let chain = m.bin(b, Bin::Add, dead, one);
    let _unread = m.call(b, pure, vec![chain, two]);
    // A store's result is unread and stays, with what it reads.
    let kept = m.bin(b, Bin::Add, used, two);
    m.call(b, writes, vec![kept, one]);
    m.terminate(b, Term::Ret);
    m.optimise(DEAD);
    assert_eq!(body(&m, b), 3, "the load, the add and the store");
    m.write();
}

#[test]
fn branch_conditions_and_phi_cycles() {
    let Kit {
        mut m,
        b,
        reads,
        writes,
        ..
    } = kit();
    let i32t = m.int(32);
    let (zero, one) = (m.i32(0), m.i32(1));
    let (head, exit) = (m.new_block(), m.new_block());
    m.terminate(b, Term::Br(head));
    // A counter that decides the branch, and a register that only
    // feeds itself round the loop.
    let count = m.phi(head, i32t);
    let idle = m.phi(head, i32t);
    let next = m.bin(head, Bin::Add, count, one);
    let idle_next = m.call(head, reads, vec![idle, one]);
    let more = m.cmp(head, pred::IULT, next, one);
    m.terminate(head, Term::CondBr(more, head, exit));
    m.set_phi(count, vec![(zero, b), (next, head)]);
    m.set_phi(idle, vec![(zero, b), (idle_next, head)]);
    m.call(exit, writes, vec![zero, one]);
    m.terminate(exit, Term::Ret);
    m.optimise(DEAD);
    assert_eq!(m.blocks[head].phis.len(), 1, "the counter");
    assert_eq!(body(&m, head), 2, "the step and the test");
    assert_eq!(body(&m, exit), 1);
    m.write();
}

#[test]
fn wave_operations_have_no_effect_of_their_own() {
    let mut k = kit();
    let i32t = k.m.int(32);
    let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
    let first = k.m.function(
        "dx.op.waveReadLaneFirst.i32",
        fty,
        Some(Attr::NoUnwind),
        false,
    );
    let barrier =
        k.m.function("dx.op.barrier", fty, Some(Attr::NoDuplicate), false);
    let one = k.m.i32(1);
    k.m.call(k.b, first, vec![one, one]);
    k.m.call(k.b, barrier, vec![one, one]);
    k.m.terminate(k.b, Term::Ret);
    k.m.optimise(DEAD);
    assert_eq!(body(&k.m, k.b), 1, "the barrier");
    // The declarations nothing calls any more are gone, and the call
    // that stayed names its function by the new number.
    let names: Vec<&str> = k.m.funcs.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names, ["main", "dx.op.barrier"]);
    let Op::Call(f, _) = k.m.insts[k.m.blocks[k.b].body[0] as usize].op else {
        panic!("a call");
    };
    assert_eq!(k.m.funcs[f as usize].name, "dx.op.barrier");
    k.m.write();
}

/// The operands of each store left in block `b`.
fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
    m.blocks[b]
        .body
        .iter()
        .filter_map(|&i| match &m.insts[i as usize].op {
            Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                Some(args.clone())
            }
            _ => None,
        })
        .collect()
}

#[test]
fn constants_and_identities_fold() {
    let Kit {
        mut m,
        b,
        reads,
        writes,
        ..
    } = kit();
    let (i32t, f32t) = (m.int(32), m.float());
    let (zero, one, all) = (m.i32(0), m.i32(1), m.i32(u32::MAX));
    let x = m.call(b, reads, vec![one, one]);
    // x + 0, -1 & x, x >> 0, x * 1, x | x: all x.
    let a = m.bin(b, Bin::Add, x, zero);
    let a = m.bin(b, Bin::And, all, a);
    let a = m.bin(b, Bin::LShr, a, zero);
    let a = m.bin(b, Bin::Mul, a, one);
    let a = m.bin(b, Bin::Or, a, a);
    // There and back.
    let f = m.cast(b, Cast::Bitcast, a, f32t);
    let a = m.cast(b, Cast::Bitcast, f, i32t);
    // Constants: (262168 >> 16) & 127 = 4, 7 & 31 = 7, -8 >>s 1 = -4.
    let k = m.i32(262168);
    let sixteen = m.i32(16);
    let k = m.bin(b, Bin::LShr, k, sixteen);
    let k127 = m.i32(127);
    let k = m.bin(b, Bin::And, k, k127);
    let minus8 = m.i32(-8i32 as u32);
    let s = m.bin(b, Bin::AShr, minus8, one);
    // A shift by the width is left alone.
    let k32 = m.i32(32);
    let wide = m.bin(b, Bin::Shl, one, k32);
    // A select between a value and itself, and on a constant.
    let c = m.cmp(b, pred::IULT, zero, one);
    let sel = m.select(b, c, a, wide);
    let same = m.select(b, c, sel, sel);
    m.call(b, writes, vec![same, k]);
    m.call(b, writes, vec![s, wide]);
    m.terminate(b, Term::Ret);
    m.optimise(FOLD | DEAD);
    assert_eq!(body(&m, b), 4, "the read, the wide shift and two stores");
    let four = m.i32(4);
    let minus4 = m.i32(-4i32 as u32);
    let stores = stores(&m, b);
    assert_eq!(stores, [vec![x, four], vec![minus4, wide]]);
    m.write();
}

#[test]
fn float_arithmetic_is_not_folded() {
    let Kit {
        mut m, b, writes, ..
    } = kit();
    let f32t = m.float();
    let fty = m.func_ty(f32t, vec![f32t, f32t]);
    let input = m.function("dx.op.loadInput.f32", fty, Some(Attr::ReadNone), false);
    let (zero, one, two) = (m.f32(0), m.f32(1.0f32.to_bits()), m.f32(2.0f32.to_bits()));
    let x = m.call(b, input, vec![zero, zero]);
    let y = m.call(b, input, vec![one, one]);
    let a = m.bin(b, Bin::Add, x, zero);
    let p = m.bin(b, Bin::Mul, a, one);
    // The same sum the other way round is another instruction.
    let xy = m.bin(b, Bin::Add, x, y);
    let yx = m.bin(b, Bin::Add, y, x);
    // Constants compare here: 1 < 2, and nothing equals a NaN.
    let nan = m.f32(f32::NAN.to_bits());
    let lt = m.cmp(b, pred::OLT, one, two);
    let eq = m.cmp(b, pred::OEQ, nan, nan);
    let une = m.cmp(b, pred::UNE, nan, one);
    let sel = m.select(b, lt, xy, yx);
    let sel = m.select(b, eq, p, sel);
    let sel = m.select(b, une, sel, p);
    m.call(b, writes, vec![sel, p]);
    m.terminate(b, Term::Ret);
    m.optimise(ALL);
    // Two inputs, x + 0.0, * 1.0, x + y and the store: y + x and the
    // selects are gone.
    assert_eq!(body(&m, b), 6);
    assert_eq!(stores(&m, b), [[xy, p]]);
    m.write();
}

/// entry: `c = x < y`, branch to `then` or `other`, which join.
struct Diamond {
    k: Kit,
    x: V,
    y: V,
    c: V,
    then: usize,
    other: usize,
    join: usize,
}

fn diamond() -> Diamond {
    let mut k = kit();
    let (one, two) = (k.m.i32(1), k.m.i32(2));
    let x = k.m.call(k.b, k.reads, vec![one, one]);
    let y = k.m.call(k.b, k.reads, vec![two, two]);
    let c = k.m.cmp(k.b, pred::IULT, x, y);
    let (then, other, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
    k.m.terminate(k.b, Term::CondBr(c, then, other));
    k.m.terminate(then, Term::Br(join));
    k.m.terminate(other, Term::Br(join));
    k.m.terminate(join, Term::Ret);
    Diamond {
        k,
        x,
        y,
        c,
        then,
        other,
        join,
    }
}

#[test]
fn a_value_is_reused_below_its_block_and_not_beside_it() {
    let Diamond {
        k:
            Kit {
                mut m,
                b,
                pure,
                writes,
                ..
            },
        x,
        y,
        then,
        other,
        join,
        ..
    } = diamond();
    // The entry's value again in a branch; a branch's value again in
    // the other branch and in the join (neither is on every path).
    let top = m.call(b, pure, vec![x, y]);
    m.call(b, writes, vec![top, top]);
    let again = m.call(then, pure, vec![x, y]);
    let side = m.bin(then, Bin::Add, y, x);
    m.call(then, writes, vec![again, side]);
    let beside = m.bin(other, Bin::Add, x, y);
    m.call(other, writes, vec![beside, beside]);
    let after = m.bin(join, Bin::Add, x, y);
    m.call(join, writes, vec![after, after]);
    m.optimise(REUSE);
    assert_eq!(stores(&m, then), [[top, side]]);
    assert_eq!(body(&m, then), 2);
    assert_eq!(body(&m, other), 2);
    assert_eq!(body(&m, join), 2);
    m.write();
}

#[test]
fn a_branch_taken_says_what_its_condition_is() {
    let Diamond {
        k:
            Kit {
                mut m,
                b,
                reads,
                writes,
                ..
            },
        x,
        y,
        c,
        then,
        other,
        join,
    } = diamond();
    let three = m.i32(3);
    let d = m.call(b, reads, vec![three, three]);
    let d = m.cmp(b, pred::NE, d, three);
    let both = m.bin(b, Bin::And, c, d);
    // Behind the branch: the condition again (a guard), its opposite
    // comparison, and a guarded write.
    let guard = m.bin(then, Bin::And, c, d);
    let old = m.select(then, guard, x, y);
    let not = m.cmp(then, pred::IUGE, x, y);
    let new = m.select(then, not, y, old);
    m.call(then, writes, vec![new, new]);
    let kept = m.select(other, c, x, y);
    m.call(other, writes, vec![kept, kept]);
    // After the join nothing is known.
    let open = m.select(join, c, x, y);
    m.call(join, writes, vec![open, open]);
    m.optimise(FOLD | FACTS);
    // then: select(d, x, y) and the store; other: y is stored.
    assert_eq!(body(&m, then), 2);
    let V::Inst(sel) = stores(&m, then)[0][0] else {
        panic!()
    };
    assert!(matches!(m.insts[sel as usize].op, Op::Select(g, a, z) if (g, a, z) == (d, x, y)));
    assert_eq!(stores(&m, other), [[y, y]]);
    assert_eq!(body(&m, join), 2);
    let _ = both;
    m.write();

    // Both terms of an `and` that held hold behind it.
    let Diamond {
        k:
            Kit {
                mut m,
                b,
                reads,
                writes,
                ..
            },
        x,
        y,
        c,
        ..
    } = diamond();
    let three = m.i32(3);
    let d = m.call(b, reads, vec![three, three]);
    let d = m.cmp(b, pred::NE, d, three);
    let both = m.bin(b, Bin::And, c, d);
    let (inner, out) = (m.new_block(), m.new_block());
    m.terminate(b, Term::CondBr(both, inner, out));
    let a = m.select(inner, c, x, y);
    let z = m.select(inner, d, a, y);
    m.call(inner, writes, vec![z, z]);
    m.terminate(inner, Term::Br(out));
    // Where the `and` did not hold either term may.
    let w = m.select(out, d, x, y);
    m.call(out, writes, vec![w, w]);
    m.terminate(out, Term::Ret);
    m.optimise(FOLD | FACTS);
    assert_eq!(stores(&m, inner), [[x, x]]);
    assert_eq!(body(&m, out), 2);
    m.write();
}

#[test]
fn a_branch_on_a_constant_goes_one_way() {
    let Diamond {
        k: Kit {
            mut m, b, writes, ..
        },
        x,
        y,
        c,
        then,
        other,
        join,
    } = diamond();
    let i32t = m.int(32);
    // Behind the branch the same test again: its other side is never
    // run, and the join behind it has one value.
    let (deep, never, meet) = (m.new_block(), m.new_block(), m.new_block());
    m.terminate(then, Term::CondBr(c, deep, never));
    m.terminate(deep, Term::Br(meet));
    m.call(never, writes, vec![y, y]);
    m.terminate(never, Term::Br(meet));
    let p = m.phi(meet, i32t);
    m.set_phi(p, vec![(x, deep), (y, never)]);
    m.call(meet, writes, vec![p, p]);
    m.terminate(meet, Term::Br(join));
    let q = m.phi(join, i32t);
    m.set_phi(q, vec![(p, meet), (y, other)]);
    m.call(join, writes, vec![q, q]);
    m.optimise(FOLD | FACTS | DEAD);
    assert!(matches!(m.blocks[then].term, Some(Term::Br(t)) if t == deep));
    assert_eq!(stores(&m, meet), [[x, x]]);
    assert!(m.blocks[meet].phis.is_empty());
    assert_eq!(body(&m, never), 0, "emptied: nothing reaches it");
    let Op::Phi(incoming) = &m.insts[m.blocks[join].phis[0] as usize].op else {
        panic!()
    };
    assert_eq!(incoming, &vec![(x, meet), (y, other)]);
    // With Phase K1 CFG enabled, the empty trampolines and single-pred chain
    // collapse so only 3 blocks remain reachable (`b`, one `then`-branch block,
    // and `join`), with `join`'s Phi intact.
    m.optimise(CFG);
    let reached = m.reached();
    assert_eq!(reached.iter().filter(|&&r| r).count(), 3);
    let Some(Term::CondBr(_, t_branch, f_branch)) = m.blocks[b].term else {
        panic!("expected CondBr on entry block, got {:?}", m.blocks[b].term);
    };
    assert_eq!(f_branch, join);
    assert_eq!(stores(&m, t_branch), [[x, x]]);
    let Op::Phi(incoming_after) = &m.insts[m.blocks[join].phis[0] as usize].op else {
        panic!()
    };
    assert_eq!(incoming_after, &vec![(x, t_branch), (y, b)]);
    m.write();
}

#[test]
fn a_read_is_reused_within_its_block_until_a_store() {
    let Diamond {
        k:
            Kit {
                mut m,
                b,
                reads,
                writes,
                ..
            },
        x,
        y,
        then,
        ..
    } = diamond();
    let i32t = m.int(32);
    // The entry reads (1, 1) for x: again in the entry it is x; in the
    // next block it is read again.
    let one = m.i32(1);
    let again = m.call(b, reads, vec![one, one]);
    m.call(b, writes, vec![again, y]);
    let after = m.call(b, reads, vec![one, one]);
    let twice = m.call(b, reads, vec![one, one]);
    let sum = m.bin(b, Bin::Add, after, twice);
    m.call(b, writes, vec![sum, sum]);
    let below = m.call(then, reads, vec![one, one]);
    m.call(then, writes, vec![below, below]);
    // A constant buffer cannot change: one load for the function.
    let cfty = m.func_ty(i32t, vec![i32t, i32t]);
    let cb = m.function(
        "dx.op.cbufferLoadLegacy.i32",
        cfty,
        Some(Attr::ReadOnly),
        false,
    );
    let top = m.call(b, cb, vec![one, one]);
    m.call(b, writes, vec![top, top]);
    let under = m.call(then, cb, vec![one, one]);
    m.call(then, writes, vec![under, under]);
    m.optimise(REUSE | LOADS);
    let b_stores = stores(&m, b);
    assert_eq!(b_stores[0], [x, y], "the second read is the first");
    let V::Inst(sum) = b_stores[1][0] else { panic!() };
    assert!(
        matches!(m.insts[sum as usize].op, Op::Bin(Bin::Add, a, z) if a == after && z == after),
        "read again after the store, once"
    );
    assert_eq!(b_stores[2], [top, top]);
    assert_eq!(
        stores(&m, then),
        [vec![below, below], vec![top, top]]
    );
    m.write();
}

#[test]
fn a_join_of_one_value_and_two_equal_joins() {
    let Diamond {
        k: Kit { mut m, writes, .. },
        x,
        y,
        then,
        other,
        join,
        ..
    } = diamond();
    let i32t = m.int(32);
    let one = m.phi(join, i32t);
    m.set_phi(one, vec![(x, then), (x, other)]);
    let p = m.phi(join, i32t);
    m.set_phi(p, vec![(x, then), (y, other)]);
    let q = m.phi(join, i32t);
    m.set_phi(q, vec![(y, other), (x, then)]);
    m.call(join, writes, vec![one, p]);
    let sum = m.bin(join, Bin::Add, p, q);
    m.call(join, writes, vec![sum, q]);
    m.optimise(FOLD | REUSE);
    assert_eq!(
        m.blocks[join].phis,
        [match p {
            V::Inst(i) => i,
            _ => unreachable!(),
        }]
    );
    let stores = stores(&m, join);
    assert_eq!(stores[0], [x, p]);
    assert_eq!(stores[1][1], p);
    m.write();
}

// ---- the passes against an interpreter, on random programs ----

/// Runs `m` on `inputs`: the stores it makes, in order (and how it
/// ended). Reads a value before its definition ran: a panic.
fn run(m: &Module, inputs: &[u32]) -> Vec<(String, Vec<u64>)> {
    let mut vals: Vec<Option<u64>> = vec![None; m.insts.len()];
    let mut memory = [0u64; 16];
    let mut trace = Vec::new();
    let eval = |vals: &[Option<u64>], v: V| -> u64 {
        match v {
            V::Inst(i) => vals[i as usize].expect("a value defined before its use"),
            V::Const(c) => {
                match (&m.consts[c as usize].1, m.int_bits(m.consts[c as usize].0)) {
                    (Const::Int(x), Some(bits)) => *x as u64 & mask(bits),
                    (Const::Float(bits), _) => u64::from(*bits),
                    _ => 0,
                }
            }
            _ => panic!("a global or function as a value"),
        }
    };
    let (mut b, mut from) = (0usize, usize::MAX);
    for _ in 0..4000 {
        let blk = &m.blocks[b];
        // Joins take their values together, before any is assigned.
        let joined: Vec<(u32, u64)> = blk
            .phis
            .iter()
            .map(|&p| {
                let Op::Phi(incoming) = &m.insts[p as usize].op else {
                    panic!("a join")
                };
                let v = incoming
                    .iter()
                    .find(|x| x.1 == from)
                    .expect("a value for the edge taken");
                (p, eval(&vals, v.0))
            })
            .collect();
        for (p, x) in joined {
            vals[p as usize] = Some(x);
        }
        for &i in &blk.body {
            let inst = &m.insts[i as usize];
            let bits = m.int_bits(inst.ty);
            let float = |x: u64| f32::from_bits(x as u32);
            let r = match &inst.op {
                Op::Bin(op, x, y) => {
                    let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                    match bits {
                        Some(bits) => {
                            let r = match op {
                                Bin::Add => x.wrapping_add(y),
                                Bin::Sub => x.wrapping_sub(y),
                                Bin::Mul => x.wrapping_mul(y),
                                Bin::And => x & y,
                                Bin::Or => x | y,
                                Bin::Xor => x ^ y,
                                Bin::Shl => x << y,
                                Bin::LShr => x >> y,
                                Bin::AShr => (signed(bits, x) >> y) as u64,
                                _ => panic!("no divisions here"),
                            };
                            r & mask(bits)
                        }
                        None => {
                            let (x, y) = (float(x), float(y));
                            let r = match op {
                                Bin::Add => x + y,
                                Bin::Sub => x - y,
                                _ => x * y,
                            };
                            u64::from(r.to_bits())
                        }
                    }
                }
                Op::Cmp(p, x, y) => {
                    let wide = m.int_bits(m.type_of(*x));
                    let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                    let holds = match wide {
                        Some(bits) => {
                            let (sx, sy) = (signed(bits, x), signed(bits, y));
                            match *p {
                                pred::EQ => x == y,
                                pred::NE => x != y,
                                pred::IUGT => x > y,
                                pred::IUGE => x >= y,
                                pred::IULT => x < y,
                                pred::IULE => x <= y,
                                pred::SGT => sx > sy,
                                pred::SGE => sx >= sy,
                                pred::SLT => sx < sy,
                                _ => sx <= sy,
                            }
                        }
                        None => {
                            let (x, y) = (float(x), float(y));
                            if x.is_nan() || y.is_nan() {
                                p & 8 != 0
                            } else {
                                (p & 1 != 0 && x == y)
                                    || (p & 2 != 0 && x > y)
                                    || (p & 4 != 0 && x < y)
                            }
                        }
                    };
                    u64::from(holds)
                }
                Op::Select(c, t, f) => {
                    if eval(&vals, *c) != 0 {
                        eval(&vals, *t)
                    } else {
                        eval(&vals, *f)
                    }
                }
                Op::Cast(op, x) => {
                    let from_bits = m.int_bits(m.type_of(*x));
                    let x = eval(&vals, *x);
                    match (op, from_bits, bits) {
                        (Cast::Bitcast, _, _) => x,
                        (Cast::ZExt, _, _) => x,
                        (Cast::SExt, Some(f), Some(t)) => signed(f, x) as u64 & mask(t),
                        (Cast::Trunc, _, Some(t)) => x & mask(t),
                        _ => panic!("a cast the generator does not make"),
                    }
                }
                Op::Call(f, args) => {
                    let a: Vec<u64> = args.iter().map(|&v| eval(&vals, v)).collect();
                    let name = m.funcs[*f as usize].name.as_str();
                    match name {
                        "dx.op.loadInput.i32" => {
                            u64::from(inputs[(a[0] ^ a[1]) as usize % inputs.len()])
                        }
                        "dx.op.binary.i32" => a[0].min(a[1]),
                        "dx.op.cbufferLoadLegacy.i32" => u64::from(
                            inputs[a[0] as usize % inputs.len()].rotate_left(a[1] as u32 & 31),
                        ),
                        "dx.op.bufferLoad.i32" => memory[(a[0] ^ a[1]) as usize % 16],
                        "dx.op.waveReadLaneFirst.i32" => a[0] ^ a[1],
                        _ => {
                            memory[a[0] as usize % 16] = a[1];
                            trace.push((name.to_owned(), a));
                            0
                        }
                    }
                }
                _ => panic!("an instruction the generator does not make"),
            };
            vals[i as usize] = Some(r);
        }
        from = b;
        b = match blk.term.expect("a terminator") {
            Term::Ret => {
                trace.push(("ret".into(), Vec::new()));
                return trace;
            }
            Term::Br(t) => t,
            Term::CondBr(c, t, f) => {
                if eval(&vals, c) != 0 {
                    t
                } else {
                    f
                }
            }
        };
    }
    trace.push(("still running".into(), Vec::new()));
    trace
}

/// A random structured program over a few registers, as the lowering
/// makes them: every register joined at every join, conditions tested
/// again behind their branch, values computed again.
struct Gen {
    k: Kit,
    rng: u64,
    regs: Vec<V>,
    conds: Vec<V>,
    cur: usize,
    input: V,
    table: V,
    wave: V,
    /// The operands of the block's last read (to read the place again,
    /// and to store to it).
    last: Option<(V, V)>,
}

impl Gen {
    fn next(&mut self, n: u64) -> u64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng >> 11) % n
    }

    fn reg(&mut self) -> V {
        let n = self.next(self.regs.len() as u64) as usize;
        self.regs[n]
    }

    /// A register or a small constant.
    fn value(&mut self) -> V {
        match self.next(4) {
            0 => {
                let k = [0u32, 1, 2, 31, u32::MAX, 0x8000_0000, 7][self.next(7) as usize];
                self.k.m.i32(k)
            }
            _ => self.reg(),
        }
    }

    fn cond(&mut self) -> V {
        let c = self.cur;
        let made = match self.next(6) {
            0 if !self.conds.is_empty() => {
                let n = self.next(self.conds.len() as u64) as usize;
                return self.conds[n];
            }
            1 if self.conds.len() > 1 => {
                let (a, b) = (
                    self.next(self.conds.len() as u64),
                    self.next(self.conds.len() as u64),
                );
                let op = [Bin::And, Bin::Or, Bin::Xor][self.next(3) as usize];
                self.k
                    .m
                    .bin(c, op, self.conds[a as usize], self.conds[b as usize])
            }
            2 if !self.conds.is_empty() => {
                let n = self.next(self.conds.len() as u64) as usize;
                let t = self.k.m.bool(true);
                self.k.m.bin(c, Bin::Xor, self.conds[n], t)
            }
            _ => {
                let p = pred::EQ + self.next(10) as u8;
                let (x, y) = (self.reg(), self.value());
                self.k.m.cmp(c, p, x, y)
            }
        };
        self.conds.push(made);
        made
    }

    fn statement(&mut self) {
        let c = self.cur;
        let d = self.next(self.regs.len() as u64) as usize;
        let i32t = self.k.m.int(32);
        let f32t = self.k.m.float();
        let r = match self.next(14) {
            0..=3 => {
                let op = [Bin::Add, Bin::Sub, Bin::Mul, Bin::And, Bin::Or, Bin::Xor]
                    [self.next(6) as usize];
                let (x, y) = (self.value(), self.value());
                self.k.m.bin(c, op, x, y)
            }
            4 => {
                let op = [Bin::Shl, Bin::LShr, Bin::AShr][self.next(3) as usize];
                let x = self.value();
                let by = self.next(32) as u32;
                let by = self.k.m.i32(by);
                self.k.m.bin(c, op, x, by)
            }
            5 | 6 => {
                // A guarded write: the old value where the guard fails.
                let g = self.cond();
                let x = self.value();
                self.k.m.select(self.cur, g, x, self.regs[d])
            }
            7 => {
                let (x, y) = (self.value(), self.value());
                let f = [self.k.pure, self.input, self.table, self.wave][self.next(4) as usize];
                self.k.m.call(c, f, vec![x, y])
            }
            8 | 9 => {
                let again = self.next(2) == 0;
                let (x, y) = match self.last {
                    Some(last) if again => last,
                    _ => (self.value(), self.value()),
                };
                self.last = Some((x, y));
                self.k.m.call(c, self.k.reads, vec![x, y])
            }
            10 => {
                // A store, half the time to the place read last.
                let (mut x, y) = (self.value(), self.value());
                let there = self.next(2) == 0;
                if let Some((a, b)) = self.last
                    && there
                {
                    x = self.k.m.bin(c, Bin::Xor, a, b);
                }
                self.k.m.call(c, self.k.writes, vec![x, y]);
                return;
            }
            11 => {
                // Float arithmetic, read back as bits.
                let (x, y) = (self.value(), self.value());
                let (x, y) = (
                    self.k.m.cast(c, Cast::Bitcast, x, f32t),
                    self.k.m.cast(c, Cast::Bitcast, y, f32t),
                );
                let op = [Bin::Add, Bin::Sub, Bin::Mul][self.next(3) as usize];
                let f = self.k.m.bin(c, op, x, y);
                if self.next(2) == 0 {
                    let p = self.next(16) as u8;
                    let t = self.k.m.cmp(c, p, f, y);
                    self.conds.push(t);
                }
                self.k.m.cast(c, Cast::Bitcast, f, i32t)
            }
            12 => {
                let g = self.cond();
                self.k.m.cast(self.cur, Cast::ZExt, g, i32t)
            }
            _ => {
                let x = self.value();
                let f = self.k.m.cast(c, Cast::Bitcast, x, f32t);
                self.k.m.cast(c, Cast::Bitcast, f, i32t)
            }
        };
        self.regs[d] = r;
    }

    fn code(&mut self, depth: u32) {
        for _ in 0..1 + self.next(6) {
            match self.next(8) {
                0 | 1 if depth > 0 => self.branch(depth - 1),
                2 if depth > 0 => self.repeat(depth - 1),
                _ => self.statement(),
            }
        }
    }

    /// if / else, every register joined.
    fn branch(&mut self, depth: u32) {
        let c = self.cond();
        let i32t = self.k.m.int(32);
        let (then, other, join) = (
            self.k.m.new_block(),
            self.k.m.new_block(),
            self.k.m.new_block(),
        );
        self.k.m.terminate(self.cur, Term::CondBr(c, then, other));
        let (before, known) = (self.regs.clone(), self.conds.len());
        self.cur = then;
        self.last = None;
        self.code(depth);
        let (then_regs, then_end) = (std::mem::replace(&mut self.regs, before), self.cur);
        self.k.m.terminate(then_end, Term::Br(join));
        self.conds.truncate(known);
        self.cur = other;
        self.last = None;
        if self.next(3) != 0 {
            self.code(depth);
        }
        let other_end = self.cur;
        self.k.m.terminate(other_end, Term::Br(join));
        self.conds.truncate(known);
        for (r, &t) in then_regs.iter().enumerate() {
            let p = self.k.m.phi(join, i32t);
            self.k
                .m
                .set_phi(p, vec![(t, then_end), (self.regs[r], other_end)]);
            self.regs[r] = p;
        }
        self.cur = join;
        self.last = None;
    }

    /// A loop that runs at most a few times, every register joined at
    /// its head.
    fn repeat(&mut self, depth: u32) {
        let i32t = self.k.m.int(32);
        let (head, exit) = (self.k.m.new_block(), self.k.m.new_block());
        let before = self.cur;
        self.k.m.terminate(before, Term::Br(head));
        let entering = self.regs.clone();
        let joins: Vec<V> = (0..self.regs.len())
            .map(|_| self.k.m.phi(head, i32t))
            .collect();
        let count = self.k.m.phi(head, i32t);
        self.regs = joins.clone();
        let known = self.conds.len();
        self.cur = head;
        self.last = None;
        self.code(depth);
        let one = self.k.m.i32(1);
        let next = self.k.m.bin(self.cur, Bin::Add, count, one);
        let limit = 1 + self.next(3) as u32;
        let limit = self.k.m.i32(limit);
        let mut more = self.k.m.cmp(self.cur, pred::IULT, next, limit);
        if self.next(2) == 0 {
            let c = self.cond();
            more = self.k.m.bin(self.cur, Bin::And, more, c);
        }
        let latch = self.cur;
        self.k.m.terminate(latch, Term::CondBr(more, head, exit));
        for (r, &p) in joins.iter().enumerate() {
            self.k
                .m
                .set_phi(p, vec![(entering[r], before), (self.regs[r], latch)]);
        }
        let zero = self.k.m.i32(0);
        self.k.m.set_phi(count, vec![(zero, before), (next, latch)]);
        self.conds.truncate(known);
        self.cur = exit;
        self.last = None;
    }
}

fn random_program(seed: u64) -> Module {
    let mut k = kit();
    let i32t = k.m.int(32);
    let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
    let input =
        k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
    let table = k.m.function(
        "dx.op.cbufferLoadLegacy.i32",
        fty,
        Some(Attr::ReadOnly),
        false,
    );
    let wave = k.m.function(
        "dx.op.waveReadLaneFirst.i32",
        fty,
        Some(Attr::NoUnwind),
        false,
    );
    let b = k.b;
    let mut g = Gen {
        k,
        rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
        regs: Vec::new(),
        conds: Vec::new(),
        cur: b,
        input,
        table,
        wave,
        last: None,
    };
    for r in 0..5 {
        let (x, y) = (g.k.m.i32(r), g.k.m.i32(r * 3));
        let v = g.k.m.call(b, input, vec![x, y]);
        g.regs.push(v);
    }
    g.code(3);
    g.code(2);
    // Every register is read at the end.
    for r in 0..g.regs.len() {
        let at = g.k.m.i32(r as u32);
        g.k.m.call(g.cur, g.k.writes, vec![at, g.regs[r]]);
    }
    g.k.m.terminate(g.cur, Term::Ret);
    g.k.m
}

#[test]
fn every_pass_leaves_what_random_programs_store() {
    let mut removed = 0;
    for seed in 1..=400u64 {
        let plain = random_program(seed);
        let inputs: Vec<Vec<u32>> = (0..6u32)
            .map(|n| {
                (0..7u32)
                    .map(|i| match n {
                        0 => 0,
                        1 => i,
                        2 => u32::MAX - i,
                        _ => {
                            (seed as u32 ^ n)
                                .wrapping_mul(0x9E37_79B9)
                                .rotate_left(i * 5)
                                ^ (i << 28)
                        }
                    })
                    .collect()
            })
            .collect();
        let expected: Vec<_> = inputs.iter().map(|i| run(&plain, i)).collect();
        let written: usize = plain
            .blocks
            .iter()
            .map(|b| b.body.len() + b.phis.len())
            .sum();
        for passes in [
            DEAD,
            FOLD,
            REUSE,
            FACTS,
            LOADS,
            CFG,
            BITCAST,
            GUARD_ELIM,
            ALGEBRA,
            FOLD | FACTS,
            FOLD | REUSE | DEAD,
            FOLD | REUSE | FACTS | LOADS | DEAD | CFG | BITCAST | GUARD_ELIM | ALGEBRA,
            ALL,
        ] {
            let mut m = random_program(seed);
            m.optimise(passes);
            for (i, want) in inputs.iter().zip(&expected) {
                let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&m, i)))
                    .unwrap_or_else(|e| panic!("run panicked on seed {seed}, passes {passes}: {e:?}"));
                assert_eq!(&got, want, "seed {seed}, passes {passes}");
            }
            if passes == ALL {
                let left: usize = m.blocks.iter().map(|b| b.body.len() + b.phis.len()).sum();
                removed += written - left;
            }
            m.write();
        }
    }
    // The programs are of the wasteful kind: the passes find work.
    assert!(removed > 4000, "{removed} instructions removed");
}

#[test]
fn pure_handle_loads_cse_across_stores_and_blocks() {
    let mut m = Module::default();
    let i32t = m.int(32);
    let voidt = m.void();
    let entry = m.new_block();
    let child = m.new_block();
    let make_h_ty = m.func_ty(i32t, vec![i32t]);
    let make_h = m.function("dx.op.createHandleFromBinding", make_h_ty, Some(Attr::ReadNone), false);
    let load_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
    let load_fn = m.function("dx.op.rawBufferLoad.i32", load_ty, Some(Attr::ReadOnly), false);
    let store_ty = m.func_ty(voidt, vec![i32t, i32t, i32t]);
    let store_fn = m.function("dx.op.rawBufferStore.i32", store_ty, Some(Attr::NoUnwind), false);

    let k0 = m.i32(0);
    let k139 = m.i32(139);
    let k140 = m.i32(140);
    let k8 = m.i32(8);
    let h = m.call(entry, make_h, vec![k0]);
    m.mark_pure_handle(h);
    let first = m.call(entry, load_fn, vec![k139, h, k8]);
    // Intervening store would invalidate normal Effect::Reads, but NOT a pure metadata handle.
    m.call(entry, store_fn, vec![k140, k0, first]);
    m.terminate(entry, Term::Br(child));
    let second = m.call(child, load_fn, vec![k139, h, k8]);
    let sum = m.bin(child, Bin::Add, first, second);
    m.call(child, store_fn, vec![k140, k8, sum]);
    m.terminate(child, Term::Ret);

    m.optimise(REUSE | DEAD);
    let V::Func(load_id) = load_fn else { unreachable!() };
    let loads: usize = m
        .blocks
        .iter()
        .flat_map(|b| &b.body)
        .filter(|&&i| matches!(m.insts[i as usize].op, Op::Call(f, _) if f == load_id))
        .count();
    assert_eq!(loads, 1, "pure metadata handle load should CSE across store and dominated child");
}

#[test]
fn sink_single_use_moves_chain_into_branch_and_respects_phis() {
    let mut m = Module::default();
    let i32t = m.int(32);
    let i1t = m.int(1);
    let voidt = m.void();
    let entry = m.new_block();
    let then_b = m.new_block();
    let merge_b = m.new_block();
    let get_ty = m.func_ty(i32t, vec![i32t]);
    let get_fn = m.function("dx.op.threadId.i32", get_ty, Some(Attr::ReadNone), false);
    let out_ty = m.func_ty(voidt, vec![i32t]);
    let out_fn = m.function("dx.op.storeOutput.i32", out_ty, Some(Attr::NoUnwind), false);

    let k0 = m.i32(0);
    let k1 = m.i32(1);
    let k2 = m.i32(2);
    let k7 = m.i32(7);
    let tid = m.call(entry, get_fn, vec![k0]);
    let cond = m.cmp(entry, pred::NE, tid, k0);
    // 2-step chain only used inside `then_b` -> both instructions should sink into `then_b`.
    let step1 = m.bin(entry, Bin::Add, tid, k1);
    let step2 = m.bin(entry, Bin::Shl, step1, k2);
    // Value used by a Phi in `merge_b` -> must stay in `entry`.
    let pinned = m.bin(entry, Bin::Xor, tid, k7);
    m.terminate(entry, Term::CondBr(cond, then_b, merge_b));

    let V::Inst(s1_id) = step1 else { unreachable!() };
    let V::Inst(s2_id) = step2 else { unreachable!() };
    let V::Inst(pin_id) = pinned else { unreachable!() };

    m.call(then_b, out_fn, vec![step2]);
    m.terminate(then_b, Term::Br(merge_b));

    let phi = m.phi(merge_b, i32t);
    m.set_phi(phi, vec![(pinned, entry), (k0, then_b)]);
    m.call(merge_b, out_fn, vec![phi]);
    m.terminate(merge_b, Term::Ret);
    let _ = i1t;

    m.optimise(SINK);
    assert!(!m.blocks[entry].body.contains(&s1_id), "step1 should sink out of entry");
    assert!(!m.blocks[entry].body.contains(&s2_id), "step2 should sink out of entry");
    assert!(m.blocks[entry].body.contains(&pin_id), "Phi operand must stay pinned in entry");
    let pos1 = m.blocks[then_b].body.iter().position(|&x| x == s1_id).expect("step1 in then_b");
    let pos2 = m.blocks[then_b].body.iter().position(|&x| x == s2_id).expect("step2 in then_b");
    assert!(pos1 < pos2, "topological order must be preserved after sinking");
}

#[test]
fn decompose_tag_offset_canonicalizes_raw_and_structured_offsets() {
    use crate::emit::bitcode::TagBase;
    let mut m = Module::default();
    let i32t = m.int(32);
    let b = m.new_block();
    let get_ty = m.func_ty(i32t, vec![i32t]);
    let get_fn = m.function("dx.op.threadId.i32", get_ty, Some(Attr::ReadNone), false);
    let k0 = m.i32(0);
    let k16 = m.i32(16);
    let k64 = m.i32(64);
    let k4 = m.i32(4);
    let idx = m.call(b, get_fn, vec![k0]);

    assert_eq!(m.decompose_tag_offset(k16), (TagBase::Const, 16));
    let raw = m.bin(b, Bin::Add, idx, k16);
    assert_eq!(m.decompose_tag_offset(raw), (TagBase::Val(idx), 16));
    let mul = m.bin(b, Bin::Mul, idx, k64);
    let stru = m.bin(b, Bin::Add, mul, k16);
    assert_eq!(m.decompose_tag_offset(stru), (TagBase::Scaled(idx, 64), 16));
    let shl = m.bin(b, Bin::Shl, idx, k4);
    let shl_off = m.bin(b, Bin::Add, shl, k16);
    assert_eq!(m.decompose_tag_offset(shl_off), (TagBase::Scaled(idx, 16), 16));
}

#[test]
fn phase_k_simplify_cfg_merges_chains_bypasses_trampolines_and_collapses_empty_diamonds() {
    let Kit {
        mut m,
        b,
        reads,
        writes,
        ..
    } = kit();
    let i32t = m.int(32);
    let k0 = m.i32(0);
    let k1 = m.i32(1);
    let x = m.call(b, reads, vec![k0, k0]);
    let cond = m.cmp(b, pred::NE, x, k0);
    // Empty symmetric diamond `b -> (d1 -> m1, d2 -> m1)` with identical Phi
    // value `x`, followed by trampoline `t1 -> t2 -> tail`.
    let (d1, d2, m1, t1, t2, tail) = (
        m.new_block(),
        m.new_block(),
        m.new_block(),
        m.new_block(),
        m.new_block(),
        m.new_block(),
    );
    m.terminate(b, Term::CondBr(cond, d1, d2));
    m.terminate(d1, Term::Br(m1));
    m.terminate(d2, Term::Br(m1));
    let p = m.phi(m1, i32t);
    m.set_phi(p, vec![(x, d1), (x, d2)]);
    m.terminate(m1, Term::Br(t1));
    m.terminate(t1, Term::Br(t2));
    m.terminate(t2, Term::Br(tail));
    let sum = m.bin(tail, Bin::Add, p, k1);
    m.call(tail, writes, vec![sum, x]);
    m.terminate(tail, Term::Ret);

    let before_trace = run(&m, &[5, 9]);
    m.optimise(CFG | FOLD | DEAD);
    assert_eq!(run(&m, &[5, 9]), before_trace);
    let reached = m.reached();
    assert_eq!(
        reached.iter().filter(|&&r| r).count(),
        1,
        "entire empty diamond + trampoline chain collapses into entry block"
    );
    assert!(matches!(m.blocks[b].term, Some(Term::Ret)));
    m.write();
}

#[test]
fn phase_k_bitcast_eliminates_f32_i32_select_and_phi_roundtrips() {
    let Diamond {
        k: Kit { mut m, b, writes, .. },
        x,
        y,
        c,
        then,
        other,
        join,
    } = diamond();
    let i32t = m.int(32);
    let f32t = m.float();
    let fx = m.cast(b, Cast::Bitcast, x, f32t);
    let fy = m.cast(b, Cast::Bitcast, y, f32t);
    // Pure f32 round-trip through i32 Select (`n_other == 0`).
    let fa = m.bin(then, Bin::Add, fx, fy);
    let ia = m.cast(then, Cast::Bitcast, fa, i32t);
    let sel1 = m.select(then, c, ia, x);
    let f_sel1 = m.cast(then, Cast::Bitcast, sel1, f32t);
    // Mixed-use i32 Select (`n_other > 0`): consumed both as f32 and as i32!
    let fb = m.bin(then, Bin::Mul, f_sel1, fy);
    let ib = m.cast(then, Cast::Bitcast, fb, i32t);
    let sel2 = m.select(then, c, ib, y);
    let f_sel2 = m.cast(then, Cast::Bitcast, sel2, f32t);
    let f_sum = m.bin(then, Bin::Add, f_sel2, fx);
    let i_sum = m.cast(then, Cast::Bitcast, f_sum, i32t);
    m.call(then, writes, vec![sel2, i_sum]);
    // Pure f32 round-trip through i32 Phi (`then -> join`, `other -> join`).
    let f_other = m.bin(other, Bin::Sub, fx, fy);
    let i_other = m.cast(other, Cast::Bitcast, f_other, i32t);
    let phi = m.phi(join, i32t);
    m.set_phi(phi, vec![(ia, then), (i_other, other)]);
    let f_phi = m.cast(join, Cast::Bitcast, phi, f32t);
    let f_out = m.bin(join, Bin::Mul, f_phi, fy);
    let i_out = m.cast(join, Cast::Bitcast, f_out, i32t);
    m.call(join, writes, vec![i_out, x]);

    let inputs = [0x3F80_0000u32, 0x4000_0000, 0xBF80_0000];
    let want = run(&m, &inputs);
    let bitcasts_before = m
        .blocks
        .iter()
        .flat_map(|blk| &blk.body)
        .filter(|&&i| matches!(m.insts[i as usize].op, Op::Cast(Cast::Bitcast, _)))
        .count();

    m.optimise(BITCAST | FOLD | DEAD);
    assert_eq!(run(&m, &inputs), want);
    let bitcasts_after = m
        .blocks
        .iter()
        .flat_map(|blk| &blk.body)
        .filter(|&&i| matches!(m.insts[i as usize].op, Op::Cast(Cast::Bitcast, _)))
        .count();
    assert!(
        bitcasts_after < bitcasts_before,
        "BITCAST must shrink bitcasts ({bitcasts_before} -> {bitcasts_after})"
    );
    // `phi` at `join` should now be typed `f32`.
    assert_eq!(m.insts[m.blocks[join].phis[0] as usize].ty, f32t);
    m.write();
}

#[test]
fn phase_k_guard_elim_strips_redundant_same_and_stronger_predicate_selects() {
    let Kit {
        mut m,
        b,
        reads,
        writes,
        ..
    } = kit();
    let k0 = m.i32(0);
    let k1 = m.i32(1);
    let k2 = m.i32(2);
    let x = m.call(b, reads, vec![k0, k0]);
    let y = m.call(b, reads, vec![k1, k1]);
    let old = m.call(b, reads, vec![k2, k2]);
    let g = m.cmp(b, pred::NE, x, k0);
    let h = m.cmp(b, pred::IUGT, y, k1);
    let gh = m.bin(b, Bin::And, g, h);
    // Redundant same-guard select fed into pure add, then gated by `g & h`!
    let s1 = m.select(b, g, x, old);
    let added = m.bin(b, Bin::Add, s1, k1);
    let s2 = m.select(b, gh, added, y);
    // Independent select gated by `h` (NOT implied by `g`) must NOT be stripped.
    let kept = m.select(b, h, x, old);
    let s3 = m.select(b, g, kept, y);
    m.call(b, writes, vec![s2, s3]);
    m.terminate(b, Term::Ret);

    let cases: [&[u32]; 4] = [&[0, 0, 7], &[1, 0, 7], &[1, 5, 7], &[0, 5, 7]];
    let wants: Vec<_> = cases.iter().map(|i| run(&m, i)).collect();
    let V::Inst(s1_id) = s1 else { unreachable!() };
    let V::Inst(kept_id) = kept else { unreachable!() };

    m.optimise(GUARD_ELIM | DEAD);
    for (inp, want) in cases.iter().zip(&wants) {
        assert_eq!(&run(&m, inp), want);
    }
    assert!(
        !m.blocks[b].body.contains(&s1_id),
        "redundant guarded select s1 under stronger outer guard g&h must be eliminated"
    );
    assert!(
        m.blocks[b].body.contains(&kept_id),
        "select under unrelated guard h must remain intact"
    );
    m.write();
}

#[test]
fn phase_k_algebra_reassociation_self_cancel_bool_select_and_swapped_facts() {
    let Kit {
        mut m,
        b,
        reads,
        writes,
        ..
    } = kit();
    let k0 = m.i32(0);
    let k1 = m.i32(1);
    let k3 = m.i32(3);
    let k5 = m.i32(5);
    let x = m.call(b, reads, vec![k0, k0]);
    let y = m.call(b, reads, vec![k1, k1]);
    // 1. Self-cancelling identities `x - x = 0`, `y ^ y = 0`.
    let z1 = m.bin(b, Bin::Sub, x, x);
    let z2 = m.bin(b, Bin::Xor, y, y);
    // 2. Reassociation `(x + 3) + 5 -> x + 8` and `(x << 1) << 3 -> x << 4`.
    let a1 = m.bin(b, Bin::Add, x, k3);
    let a2 = m.bin(b, Bin::Add, a1, k5);
    let sh1 = m.bin(b, Bin::Shl, x, k1);
    let sh2 = m.bin(b, Bin::Shl, sh1, k3);
    // 3. Boolean select reductions + inverted condition swap.
    let i32t = m.int(32);
    let b_true = m.bool(true);
    let b_false = m.bool(false);
    let c1 = m.cmp(b, pred::IUGT, x, y);
    let not_c1 = m.bin(b, Bin::Xor, c1, b_true);
    let inv_sel = m.select(b, not_c1, x, y);
    let y_nz = m.cmp(b, pred::NE, y, k0);
    let b_and = m.select(b, c1, y_nz, b_false);
    let b_ext = m.cast(b, Cast::ZExt, b_and, i32t);
    // 4. Swapped-operand FACTS: under `x > y`, `y < x` is known true!
    let (then_b, else_b) = (m.new_block(), m.new_block());
    m.call(b, writes, vec![z1, z2]);
    m.call(b, writes, vec![a2, sh2]);
    m.call(b, writes, vec![inv_sel, b_ext]);
    m.terminate(b, Term::CondBr(c1, then_b, else_b));
    let swapped = m.cmp(then_b, pred::IULT, y, x);
    let swapped_z = m.cast(then_b, Cast::ZExt, swapped, i32t);
    m.call(then_b, writes, vec![swapped_z, k0]);
    m.terminate(then_b, Term::Ret);
    m.terminate(else_b, Term::Ret);

    let want = run(&m, &[9, 2]);
    m.optimise(ALGEBRA | FOLD | FACTS | DEAD);
    assert_eq!(run(&m, &[9, 2]), want);
    // Both `z1` and `z2` fold to `0`, and `swapped_z` in `then_b` folds to `1`.
    let entry_stores = stores(&m, b);
    assert_eq!(entry_stores[0], [k0, k0]);
    assert_eq!(stores(&m, then_b), [[k1, k0]]);
    // `a2` reassociated directly onto `x` with constant `8` (`a1` eliminated).
    let V::Inst(a2_id) = entry_stores[1][0] else { panic!() };
    assert!(matches!(
        m.insts[a2_id as usize].op,
        Op::Bin(Bin::Add, base, k) if base == x && m.int_k(k) == Some((32, 8))
    ));
    m.write();
}

#[test]
fn phase_k2_per_use_guard_elim_and_cross_block_facts_fold_shared_selects() {
    let Kit {
        mut m,
        b,
        reads,
        writes,
        ..
    } = kit();
    let k0 = m.i32(0);
    let k1 = m.i32(1);
    let k2 = m.i32(2);
    let x = m.call(b, reads, vec![k0, k0]);
    let y = m.call(b, reads, vec![k1, k1]);
    let old = m.call(b, reads, vec![k2, k2]);
    let g1 = m.cmp(b, pred::NE, x, k0);
    let c2 = m.cmp(b, pred::IUGT, y, k1);
    let g2 = m.bin(b, Bin::And, g1, c2);
    // `v1` is used BOTH in `u` (under `g2 => g1`) AND in `v2`'s false arm!
    // Per-use GUARD_ELIM must rewrite `u = add(v1, 1)` -> `add(x, 1)` while
    // keeping `v1` intact for `v2`'s false arm.
    let v1 = m.select(b, g1, x, old);
    let u = m.bin(b, Bin::Add, v1, k1);
    let v2 = m.select(b, g2, u, v1);
    let (then_b, else_b) = (m.new_block(), m.new_block());
    m.call(b, writes, vec![v2, k0]);
    m.terminate(b, Term::CondBr(g1, then_b, else_b));
    // Inside `then_b`, `FACTS` knows `g1 == true`, so cross-block use of `v1`
    // folds directly to `x`!
    m.call(then_b, writes, vec![v1, k1]);
    m.terminate(then_b, Term::Ret);
    m.call(else_b, writes, vec![v1, k2]);
    m.terminate(else_b, Term::Ret);

    let cases: [&[u32]; 4] = [&[0, 0, 7], &[1, 0, 7], &[1, 5, 7], &[0, 5, 7]];
    let wants: Vec<_> = cases.iter().map(|i| run(&m, i)).collect();
    let V::Inst(u_id) = u else { unreachable!() };

    m.optimise(GUARD_ELIM | FACTS | FOLD | DEAD);
    for (inp, want) in cases.iter().zip(&wants) {
        assert_eq!(&run(&m, inp), want);
    }
    assert!(
        matches!(m.insts[u_id as usize].op, Op::Bin(Bin::Add, a, _) if a == x),
        "per-use GUARD_ELIM must rewrite u's operand from v1 to x"
    );
    assert_eq!(stores(&m, then_b), [[x, k1]], "cross-block FACTS folds v1 -> x");
    assert_eq!(stores(&m, else_b), [[old, k2]], "cross-block FACTS folds v1 -> old");
    m.write();
}

#[test]
fn phase_k2_float_opt_strips_dead_signed_zero_max_min_and_post_legacy_mul() {
    let mut m = Module::default();
    let i32t = m.int(32);
    let f32t = m.float();
    let voidt = m.void();
    let b = m.new_block();
    let in_ty = m.func_ty(f32t, vec![i32t]);
    let load_f = m.function("dx.op.loadInput.f32", in_ty, Some(Attr::ReadNone), false);
    let bin_ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
    let bin_f = m.function("dx.op.binary.f32", bin_ty, Some(Attr::ReadNone), false);
    let out_ty = m.func_ty(voidt, vec![i32t, f32t]);
    let store_f = m.function("dx.op.storeOutput.f32", out_ty, None, false);
    let out_i_ty = m.func_ty(voidt, vec![i32t, i32t]);
    let store_i = m.function("dx.op.storeOutput.i32", out_i_ty, None, false);

    let k0 = m.i32(0);
    let k1 = m.i32(1);
    let f0 = m.f32(0);
    let f1 = m.f32(1.0f32.to_bits());
    let fmax_code = m.i32(35);
    let fmin_code = m.i32(36);
    let mag = m.i32(0x7FFF_FFFF);

    let x = m.call(b, load_f, vec![k0]);
    // Build `max_min(true, x, 0.0)` wrapper followed by `FMin(_, 1.0)` (clamp to [0, 1]).
    let r1 = m.call(b, bin_f, vec![fmax_code, x, f0]);
    let ix = m.cast(b, Cast::Bitcast, x, i32t);
    let i0 = m.cast(b, Cast::Bitcast, f0, i32t);
    let either = m.bin(b, Bin::Or, ix, i0);
    let masked = m.bin(b, Bin::And, either, mag);
    let zeros = m.cmp(b, pred::EQ, masked, k0);
    let sign = m.bin(b, Bin::And, ix, i0);
    let signed = m.cast(b, Cast::Bitcast, sign, f32t);
    let wrapped = m.select(b, zeros, signed, r1);
    let clamped = m.call(b, bin_f, vec![fmin_code, wrapped, f1]);

    // Case 1: `wrapped` fed into `Add(_, 1.0)` -> sign of ±0.0 is dead!
    // And `legacy_mul(clamped, clamped_plus_1)` has BOTH operands bounded -> collapses to `Mul`!
    let plus1 = m.bin(b, Bin::Add, clamped, f1);
    let mul = m.bin(b, Bin::Mul, clamped, plus1);
    let az = m.cmp(b, pred::OEQ, clamped, f0);
    let bz = m.cmp(b, pred::OEQ, plus1, f0);
    let z = m.bin(b, Bin::Or, az, bz);
    let leg = m.select(b, z, f0, mul);
    // Feed `leg` to `FpToSi` (destroys sign of ±0.0) so `wrapped` is NOT sign-sensitive!
    let as_int = m.cast(b, Cast::FpToSi, leg, i32t);
    m.call(b, store_i, vec![k0, as_int]);

    // Case 2: Second `max_min` whose result IS bitcast to `i32` (sign-sensitive -> MUST STAY!).
    let y = m.call(b, load_f, vec![k1]);
    let r2 = m.call(b, bin_f, vec![fmax_code, y, f0]);
    let iy = m.cast(b, Cast::Bitcast, y, i32t);
    let e2 = m.bin(b, Bin::Or, iy, i0);
    let m2 = m.bin(b, Bin::And, e2, mag);
    let z2 = m.cmp(b, pred::EQ, m2, k0);
    let s2 = m.bin(b, Bin::And, iy, i0);
    let sg2 = m.cast(b, Cast::Bitcast, s2, f32t);
    let wrapped_kept = m.select(b, z2, sg2, r2);
    let raw_bits = m.cast(b, Cast::Bitcast, wrapped_kept, i32t);
    m.call(b, store_i, vec![k1, raw_bits]);
    let _ = store_f;
    m.terminate(b, Term::Ret);

    let V::Inst(wrapped_id) = wrapped else { unreachable!() };
    let V::Inst(leg_id) = leg else { unreachable!() };
    let V::Inst(kept_id) = wrapped_kept else { unreachable!() };

    m.optimise(FLOAT_SIMPLIFY | FOLD | DEAD);
    assert!(
        !m.blocks[b].body.contains(&wrapped_id),
        "dead signed-zero max_min wrapper must be stripped"
    );
    assert!(
        !m.blocks[b].body.contains(&leg_id),
        "bounded clamp legacy_mul must collapse to plain Mul"
    );
    assert!(
        m.blocks[b].body.contains(&kept_id),
        "bitcast-observed max_min wrapper must be preserved"
    );
    m.write();
}

#[test]
fn phase_s3_sink_moves_pure_calls_and_pins_binding_handles() {
    let mut m = Module::default();
    let i32t = m.int(32);
    let i1t = m.int(1);
    let voidt = m.void();
    let entry = m.new_block();
    let taken = m.new_block();
    let skip = m.new_block();

    let h_ty = m.func_ty(i32t, vec![i32t]);
    let bind_fn = m.function("dx.op.createHandleFromBinding", h_ty, Some(Attr::ReadNone), false);
    let cbuf_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
    let cbuf_fn = m.function("dx.op.cbufferLoadLegacy.i32", cbuf_ty, Some(Attr::ReadOnly), false);
    let math_fn = m.function("dx.op.binary.i32", cbuf_ty, Some(Attr::ReadNone), false);
    let raw_fn = m.function("dx.op.rawBufferLoad.f32", cbuf_ty, Some(Attr::ReadOnly), false);
    let cond_ty = m.func_ty(i1t, vec![i32t]);
    let cond_fn = m.function("dx.op.loadInput.i1", cond_ty, Some(Attr::ReadNone), false);
    let st_ty = m.func_ty(voidt, vec![i32t, i32t]);
    let store_fn = m.function("dx.op.storeOutput.i32", st_ty, None, false);

    let k0 = m.i32(0);
    let k1 = m.i32(1);
    let k59 = m.i32(59);
    let k37 = m.i32(37);
    let k139 = m.i32(139);

    let cond = m.call(entry, cond_fn, vec![k0]);
    let h_bind = m.call(entry, bind_fn, vec![k0]);
    m.mark_pure_handle(h_bind);
    let cb = m.call(entry, cbuf_fn, vec![k59, h_bind, k1]);
    let meta = m.call(entry, raw_fn, vec![k139, h_bind, k1]);
    let mx = m.call(entry, math_fn, vec![k37, cb, meta]);
    m.terminate(entry, Term::CondBr(cond, taken, skip));

    m.call(taken, store_fn, vec![k0, mx]);
    m.terminate(taken, Term::Ret);
    m.terminate(skip, Term::Ret);

    let (V::Inst(h_id), V::Inst(cb_id), V::Inst(meta_id), V::Inst(mx_id)) =
        (h_bind, cb, meta, mx)
    else {
        unreachable!()
    };

    m.optimise(SINK);

    // `createHandleFromBinding` stays anchored in entry block 0.
    assert!(m.blocks[entry].body.contains(&h_id));
    // Pure calls (`cbufferLoadLegacy`, pure-handle `rawBufferLoad`, pure math)
    // sink into `taken` so `skip` never executes them.
    assert!(!m.blocks[entry].body.contains(&cb_id));
    assert!(!m.blocks[entry].body.contains(&meta_id));
    assert!(!m.blocks[entry].body.contains(&mx_id));
    assert!(m.blocks[taken].body.contains(&cb_id));
    assert!(m.blocks[taken].body.contains(&meta_id));
    assert!(m.blocks[taken].body.contains(&mx_id));
    m.write();
}

#[test]
fn phase_s3_licm_hoists_loop_invariants_and_respects_conditionals() {
    let mut m = Module::default();
    let i32t = m.int(32);
    let voidt = m.void();
    let pre = m.new_block();
    let header = m.new_block();
    let cond_b = m.new_block();
    let latch = m.new_block();
    let exit = m.new_block();

    let in_ty = m.func_ty(i32t, vec![i32t]);
    let load_in = m.function("dx.op.loadInput.i32", in_ty, Some(Attr::ReadNone), false);
    let bind_fn = m.function("dx.op.createHandleFromBinding", in_ty, Some(Attr::ReadNone), false);
    let cbuf_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
    let cbuf_fn = m.function("dx.op.cbufferLoadLegacy.i32", cbuf_ty, Some(Attr::ReadOnly), false);
    let raw_fn = m.function("dx.op.rawBufferLoad.f32", cbuf_ty, Some(Attr::ReadOnly), false);
    let st_ty = m.func_ty(voidt, vec![i32t, i32t]);
    let store_fn = m.function("dx.op.storeOutput.i32", st_ty, None, false);

    let k0 = m.i32(0);
    let k1 = m.i32(1);
    let k8 = m.i32(8);
    let k59 = m.i32(59);
    let k139 = m.i32(139);

    let base = m.call(pre, load_in, vec![k0]);
    let n = m.call(pre, load_in, vec![k1]);
    let h_pure = m.call(pre, bind_fn, vec![k0]);
    m.mark_pure_handle(h_pure);
    let h_mut = m.call(pre, bind_fn, vec![k1]);
    m.terminate(pre, Term::Br(header));

    // Loop header: induction variable `iv`, invariant chain (`inv_add -> inv_cb -> inv_meta`),
    // non-pure memory load (`mut_ld`), integer UDiv (`int_div`), and conditional branch.
    let iv = m.phi(header, i32t);
    let inv_add = m.bin(header, Bin::Add, base, k1);
    let inv_cb = m.call(header, cbuf_fn, vec![k59, h_pure, inv_add]);
    let inv_meta = m.call(header, raw_fn, vec![k139, h_pure, inv_add]);
    let mut_ld = m.call(header, raw_fn, vec![k139, h_mut, inv_add]);
    let int_div = m.bin(header, Bin::UDiv, base, n);
    let is_even = m.cmp(header, pred::EQ, iv, k0);
    m.terminate(header, Term::CondBr(is_even, cond_b, latch));

    // Conditional block inside loop: must NOT be speculatively hoisted!
    let cond_inv = m.bin(cond_b, Bin::Mul, base, k8);
    m.call(cond_b, store_fn, vec![k1, cond_inv]);
    m.terminate(cond_b, Term::Br(latch));

    // Latch block: uses hoisted values and increments `iv`.
    let sum1 = m.bin(latch, Bin::Add, inv_cb, inv_meta);
    let sum2 = m.bin(latch, Bin::Add, sum1, mut_ld);
    let sum3 = m.bin(latch, Bin::Add, sum2, int_div);
    let var_val = m.bin(latch, Bin::Add, sum3, iv);
    m.call(latch, store_fn, vec![k0, var_val]);
    let next_iv = m.bin(latch, Bin::Add, iv, k1);
    let keep = m.cmp(latch, pred::IULT, next_iv, n);
    m.terminate(latch, Term::CondBr(keep, header, exit));
    m.set_phi(iv, vec![(k0, pre), (next_iv, latch)]);

    m.terminate(exit, Term::Ret);

    let (
        V::Inst(inv_add_id),
        V::Inst(inv_cb_id),
        V::Inst(inv_meta_id),
        V::Inst(mut_ld_id),
        V::Inst(int_div_id),
        V::Inst(cond_inv_id),
        V::Inst(var_val_id),
    ) = (inv_add, inv_cb, inv_meta, mut_ld, int_div, cond_inv, var_val)
    else {
        unreachable!()
    };

    m.optimise(LICM);

    // Pure loop-invariant chain (arith + CBV load + pure-handle SRV load) hoisted to `pre`.
    assert!(m.blocks[pre].body.contains(&inv_add_id));
    assert!(m.blocks[pre].body.contains(&inv_cb_id));
    assert!(m.blocks[pre].body.contains(&inv_meta_id));
    assert!(!m.blocks[header].body.contains(&inv_add_id));
    assert!(!m.blocks[header].body.contains(&inv_cb_id));
    assert!(!m.blocks[header].body.contains(&inv_meta_id));

    // Non-pure memory read, potentially trapping integer UDiv, conditional-block op,
    // and loop-variant op all remain inside the loop.
    assert!(m.blocks[header].body.contains(&mut_ld_id));
    assert!(m.blocks[header].body.contains(&int_div_id));
    assert!(m.blocks[cond_b].body.contains(&cond_inv_id));
    assert!(m.blocks[latch].body.contains(&var_val_id));
    m.write();
}
