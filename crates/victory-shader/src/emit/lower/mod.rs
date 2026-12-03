//! IR to DXIL, one machine instruction at a time (decision 0003).
//!
//! Every register dword is an `i32` (SCC an `i1`); float operations bitcast
//! their operands. Lane masks exist only as the per-lane booleans of
//! structurisation; branches and guards are built from them. A value the
//! emitter cannot express is `Missing` with a reason, and only fails the
//! program when something with an effect (an export, a branch) needs it.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::UserData;
use super::bitcode::{Attr, Bin, Cast, Rmw, Tag, Term, V, pred};
use super::container::SigElement;
use super::shader::{Shader, flags};
use crate::ShaderError;
use crate::gfx10::{Dpp, Fields, NULL, Operand};
use crate::io::{Barycentric, Export, Input, Interp, Io, Target};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, Value};
use crate::native::{HwStage, NativeProgram, ResourceType, RootType, StageIo, Usage, UsedResource};
use crate::resource::{Address, CODE, MEMORY, Resources, Role, Site, Source};
use crate::structure::{Atom, Bool, LaneExit, Structured};

/// The ray-tracing node test (`image_bvh_intersect_ray`), a child module so
/// it shares the emitter's state.
#[path = "intersect.rs"]
pub(super) mod intersect;

/// Static CFG safety and cost verification for Wave64→Wave32 branch widening.
pub(crate) mod wave_verify;

/// Static range, spill-forwarding, and cross-lane Wave64→Wave32 optimizations.
pub(crate) mod wave_opt;

type Why = &'static str;

/// How an interpolation evaluates an input channel.
#[derive(Debug, Clone, Copy)]
enum Eval {
    /// Loaded with this DXIL interpolation mode (1: constant, P0).
    Mode(u8),
    /// From the vertex values of a constant element: P0 when `p0`, plus
    /// i (P1 - P0), plus j (P2 - P0), weights as floats.
    Weights {
        p0: bool,
        i: Option<V>,
        j: Option<V>,
    },
}

#[derive(Debug, Clone, Copy)]
enum Val {
    I32(V),
    Bit(V),
    Missing(Why),
}

pub(crate) struct Lowered {
    pub dxil: Vec<u8>,
    /// Bit n: immediate sampler n is a comparison sampler.
    pub cmp_samplers: u64,
    pub root_cbvs: Vec<u8>,
    pub root_srvs: Vec<u8>,
    pub root_uavs: Vec<u8>,
    pub user_data: Vec<UserData>,
    pub samplers: Vec<[u32; 4]>,
    /// The wave size the shader requires of the host, if any.
    pub wave_size: Option<u32>,
    /// Heap handles made with a non-uniform index.
    #[cfg(test)]
    pub nonuniform_handles: u32,
    /// Whether the program uses wave operations.
    #[cfg(test)]
    pub wave_ops: bool,
    /// Whether the program declares D3D12's early depth-stencil test.
    #[cfg(test)]
    pub early_depth: bool,
}

pub(crate) struct Parts<'a> {
    pub native: &'a NativeProgram,
    pub p: &'a Program,
    pub st: &'a Structured,
    pub io: &'a Io,
    pub res: &'a Resources,
    pub inputs: Vec<SigElement>,
    pub outputs: Vec<SigElement>,
    pub prims: Vec<SigElement>,
    /// Mesh: what the group id arrives multiplied by.
    pub mesh_stride: u32,
}

enum Stop {
    /// A phi whose incoming value has no DXIL form was read: redo with it missing.
    Retry(Value, Why),
    Fail(ShaderError),
}

pub(crate) fn lower(parts: &Parts) -> Result<Lowered, ShaderError> {
    lower_counted(parts, counted_in_threads(parts))
}

/// Whether the title dispatches the program by a count of threads whose last
/// group may be partial: the structure builder's programs of one dimension.
/// Their lanes past the count must not run (they count the lanes of a wave
/// and store). Not where a group barrier would wait for lanes that left, nor
/// where two host waves of 32 stand for a console wave (they exchange, which
/// takes all lanes).
fn counted_in_threads(parts: &Parts) -> bool {
    let crate::native::StageIo::Cs(cs) = &parts.native.io else {
        return false;
    };
    cs.threads[0] > 1
        && cs.threads[1..] == [1, 1]
        && crate::spill::is_spilled(parts.native)
        && (!parts.native.wave64 || host_max_wave() >= 64)
        && !parts.p.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == "s_barrier")
}

/// [`lower`]; `counted`: the lanes past a dispatch's count of threads leave
/// at once (`shader.rs` `USER_DISPATCH_THREADS_X`; after DexNom/VIctory
/// bc3cd4b0, which does so for two of the programs by their digests).
pub(super) fn lower_counted(parts: &Parts, counted: bool) -> Result<Lowered, ShaderError> {
    let mut bad = HashMap::new();
    loop {
        match Lower::new(parts, &bad).run(counted) {
            Ok(l) => return Ok(l),
            Err(Stop::Retry(v, why)) => {
                if bad.insert(v, why).is_some() {
                    return Err(ShaderError::Unsupported {
                        offset: 0,
                        what: "a phi that does not settle",
                    });
                }
            }
            Err(Stop::Fail(e)) => return Err(e),
        }
    }
}

const TWO_PI: f32 = std::f32::consts::TAU;

/// Largest finite value [`Lower::clamp_hdr`] lets a pixel colour output be:
/// `R11G11B10_FLOAT`'s max (`65024.0`, the tightest ceiling across the console's
/// HDR formats; `R9G9B9E5` clamps at `65408.0`, FP16 overflows to `+Inf` past
/// `65504.0`).
const HDR_MAX: f32 = 65024.0;

/// Smallest positive normal IEEE-754 `f32` (`2^-126`): RDNA2 flushes
/// subnormals (`|x| < 2^-126`) to zero in legacy multiply/multiply-add.
const SMALLEST_NORMAL_F32_BITS: u32 = 0x0080_0000;

/// Whether pixel float colour outputs are held to `[-65024, 65024]` while
/// preserving `NaN` unchanged (default on; `VICTORY_HDR_CLAMP=0`: off).
pub(super) fn hdr_clamp() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HDR_CLAMP").is_none_or(|v| v != "0"))
}

/// Whether `s_min_*` / `s_max_*` set `SCC` when the first source wins, as RDNA2
/// does (default on; `VICTORY_SCALAR_MINMAX_SCC=0`: off).
pub(super) fn scalar_minmax_scc() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SCALAR_MINMAX_SCC").is_none_or(|v| v != "0"))
}

/// Whether `descriptor_data` reports a null view as at least 1 texel / 1 level
/// (default on; `VICTORY_NULL_VIEW_SIZE=0`: raw `0 - 1`).
pub(super) fn null_view_size() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NULL_VIEW_SIZE").is_none_or(|v| v != "0"))
}
/// `s_sendmsg` id of a mesh or NGG stage's output allocation request.
const GS_ALLOC_REQ: u16 = 9;
/// `s_sendmsg` id that ends a pixel wave's ordered section.
const ORDERED_PS_DONE: u16 = 7;
/// Hardware register (of `s_setreg_b32`) a pixel wave names its packer in
/// before it waits for the waves it overlaps.
const POPS_PACKER: u16 = 25;
/// The operand `src_pops_exiting_wave_id`.
const POPS_EXITING: u8 = 239;

/// The instructions inside a pixel program's ordered section
/// (primitive-ordered pixel shading, which the console compiler makes of
/// rasterizer ordered views): from the write of `POPS_PACKER`, along every
/// path, to the message that ends the section or the program's end. The
/// console waits there until the waves holding earlier primitives' samples
/// of the same pixels have left their sections; a host's rasterizer ordered
/// views wait by themselves, at their first access. Empty for a program
/// without such a section.
fn ordered_section(p: &Program) -> HashSet<Site> {
    let starts = |i: &Inst| {
        i.name() == "s_setreg_b32"
            && matches!(i.fields, Fields::Sop { imm: Some(imm), .. } if imm & 0x3F == POPS_PACKER)
    };
    let ends = |i: &Inst| {
        i.name() == "s_sendmsg"
            && matches!(i.fields, Fields::Sopp { imm } if imm & 0xF == ORDERED_PS_DONE)
    };
    let mut section = HashSet::new();
    let mut entered = vec![false; p.blocks.len()];
    let mut work: Vec<Site> = p
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(b, block)| {
            (0..block.insts.len())
                .filter(|&i| starts(&block.insts[i]))
                .map(move |i| (b, i))
        })
        .collect();
    while let Some((b, from)) = work.pop() {
        let block = &p.blocks[b];
        let mut done = false;
        for i in from..block.insts.len() {
            if ends(&block.insts[i]) {
                done = true;
                break;
            }
            section.insert((b, i));
        }
        if done {
            continue;
        }
        for (t, next) in p.blocks.iter().enumerate() {
            if next.preds.contains(&b) && !std::mem::replace(&mut entered[t], true) {
                work.push((t, 0));
            }
        }
    }
    section
}

/// The f16 bits of inline float constant `c` (240..=248: 0.5, -0.5, 1.0,
/// -1.0, 2.0, -2.0, 4.0, -4.0, 1/(2 pi)).
fn inline_f16(c: u8) -> u32 {
    [
        0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400, 0x3118,
    ][usize::from(c - 240)]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Numeric {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
}

/// A GFX10 buffer format (the unified format of typed buffer loads): the
/// channel widths from the lowest bits up, and how the channels convert.
/// Formats are numbered in families (`8`, `16`, `8_8`, ...: AMD names
/// list channels from the highest bits), each with its numeric formats in
/// the order unorm, snorm, uscaled, sscaled, uint, sint, float.
fn buffer_format(format: u8) -> Option<(&'static [u32], Numeric)> {
    use Numeric::*;
    const NORM: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint];
    const ALL: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint, Float];
    const WIDE: &[Numeric] = &[Uint, Sint, Float];
    // Numbers and order from LLVM's `UfmtGFX10` (`SIDefines.h`); the GFX10
    // buffer formats have no 5_9_9_9. Channel order from Mesa
    // (`ac_formats.c`): R11G11B10_FLOAT is 10_11_11, and 10_10_10_2 has
    // its 2-bit channel in the lowest bits.
    const FAMILIES: [(&[u32], &[Numeric]); 14] = [
        (&[8], NORM),
        (&[16], ALL),
        (&[8, 8], NORM),
        (&[32], WIDE),
        (&[16, 16], ALL),
        (&[11, 11, 10], ALL),     // 10_11_11
        (&[10, 11, 11], ALL),     // 11_11_10
        (&[2, 10, 10, 10], NORM), // 10_10_10_2
        (&[10, 10, 10, 2], NORM), // 2_10_10_10
        (&[8, 8, 8, 8], NORM),
        (&[32, 32], WIDE),
        (&[16, 16, 16, 16], ALL),
        (&[32, 32, 32], WIDE),
        (&[32, 32, 32, 32], WIDE),
    ];
    let mut n = usize::from(format.checked_sub(1)?);
    for (bits, numerics) in FAMILIES {
        if n < numerics.len() {
            return Some((bits, numerics[n]));
        }
        n -= numerics.len();
    }
    None
}

/// How far a float channel of `width` bits (16, or the unsigned 11- and
/// 10-bit floats of the packed formats) shifts up to be a half:
/// the small floats are a half's exponent (5 bits, biased 15) and the top
/// of its mantissa, without the sign, so `legacyF16ToF32` widens them
/// exactly, denormals, infinities and NaNs included.
fn half_shift(width: u32) -> u32 {
    debug_assert!(matches!(width, 10 | 11 | 16), "{width}-bit float");
    if width == 16 { 0 } else { 15 - width }
}

struct Lower<'a> {
    s: Shader,
    x: &'a Parts<'a>,
    bad: &'a HashMap<Value, Why>,
    lane_fail: HashMap<Value, Why>,
    vals: HashMap<Value, Val>,
    floats: HashMap<Value, V>,
    /// DXIL block per IR block (unreachable: none).
    block: Vec<Option<usize>>,
    cur: usize,
    bools: HashMap<(usize, Bool), V>,
    lane_bits: HashMap<Value, V>,
    /// IR phi location by value.
    phi_at: HashMap<Value, (usize, usize)>,
    /// Descriptor dwords with no host value (addresses, formats, all of a constant
    /// buffer's): no program reads them as numbers ([`Self::dead`]).
    stale: HashSet<Value>,
    /// See [`ordered_section`] (pixel programs).
    ordered: HashSet<Site>,
    /// Raw UAV buffers (see [`Lower::entry`]) the program loads from past its
    /// wave's cache (GLC): other groups write what it waits for. On the host
    /// they are globally coherent; a load in a loop that only waits would
    /// be made once otherwise.
    coherent: HashSet<(usize, u32)>,
    /// In the instruction being lowered: the host copy its root view's bytes
    /// are in ([`Lower::root_memory`]).
    root_copy: Option<V>,
    /// Whether the page [`Lower::memory`] last looked for has a copy.
    page_there: Option<V>,
    mask_phis: HashMap<Value, V>,
    pending_masks: Vec<(V, usize, usize)>,
    data_phis: Vec<(V, usize, usize)>,
    read_phis: HashSet<Value>,
    params: HashMap<Value, (usize, u32)>,
    user_data: Option<V>,
    user_reads: BTreeMap<u32, UserData>,
    samplers: Vec<[u32; 4]>,
    descriptors: HashMap<(Site, bool), &'a Source>,
    scalar: HashMap<Site, Address>,
    exports: HashMap<Site, &'a Export>,
    interps: HashMap<Site, &'a Interp>,
    handles: HashMap<(usize, Site, u8, bool, (u32, u32)), V>,
    /// Virtual table CBV descriptors `(buf_handle, base_off, byte_len)` cached
    /// per `(dxil_block, load_site, first_dword)` for `VICTORY_VIRTUAL_CBV=1`.
    vcbv_cache: HashMap<(usize, Site, u8), (V, V, V)>,
    /// Element strides read from the host's table by heap slot
    /// ([`super::shader::SLOT_STRIDES`]), by block and descriptor load.
    strides: HashMap<(usize, Site, u8), V>,
    /// Dirty-page tag base pairs `[word0, view_offset_bytes]` read from
    /// [`super::shader::SLOT_TAG_BASES`], by IR block and descriptor load.
    tag_bases: HashMap<(usize, Site, u8), (V, V)>,
    /// Dirty-page tag base pairs `[word0, view_offset_bytes]` read from root
    /// constants (`USER_ROOT_TAG_BASE`/`OFF`), by IR block and root slot.
    root_tag_bases: HashMap<(usize, u8), (V, V)>,
    /// Deferred intra-block dirty-page tags awaiting coalesced flush at IR block
    /// end (or before a pixel `discard`).
    pending_tags: Vec<write_tag::PendingDirtyTag>,
    /// Single-leader diamond blocks (`B_leader -> B_merge`) whose constant-offset
    /// `write_tag` dirty marks are deferred to `B_merge` (after `WaveReadLaneFirst`)
    /// so leader-only atomic blocks stay a strict 2-way structured diamond with
    /// zero nested wave ops or multi-exit merges that could break SM86 ITS
    /// reconvergence.
    leader_defer_to: HashMap<usize, usize>,
    /// Deferred leader-block dirty tags `(source, byte_offset, store_bytes)` to
    /// emit at the end of `B_merge` (after `WaveReadLaneFirst` broadcast).
    deferred_leader_tags: HashMap<usize, Vec<(Source, u32, u32)>>,
    /// Immediate dominators per IR block (computed once from RPO).
    idom: Vec<usize>,
    /// In `local_native32` mode: active-subwarp 32-bit `waveActiveBallot(true)`
    /// cached by logical mask `Bool` along with the IR block where it was emitted,
    /// so `s_ff1` (leader), `s_bcnt1` (count), and `v_mbcnt` (rank) all share
    /// the exact same sub-warp ballot under NVIDIA SM86 ITS.
    local_ballots: HashMap<Bool, (usize, V)>,
    /// Whether buffer UAV stores emit GPU dirty-page write-tags.
    write_tag: bool,
    /// Blocks splitting the edge from one IR block to another.
    edges: HashMap<(usize, usize), usize>,
    /// Per IR block: a `done` export is behind every lane entering it.
    exported: Vec<bool>,
    /// Reverse-postorder index per IR block.
    rpo: Vec<usize>,
    /// DXIL block each IR block ends in (guarded stores split blocks).
    tail: Vec<Option<usize>>,
    /// The program writes UAVs: barriers fence them too.
    writes_uavs: bool,
    /// src0 of the current instruction as DPP fetched it.
    src0: Option<V>,
    /// Compute code that reads other lanes: thread ids follow the host
    /// lanes, so lane n is console lane n.
    console_lanes: bool,
    /// Mesh: the thread index in the group (made in the entry block).
    flat: Option<V>,
    /// Mesh: IR blocks whose `s_barrier` is left out.
    no_barrier: HashSet<usize>,
    /// IR blocks whose `s_barrier` not every lane is sure to reach (a lane
    /// branch lies between the entry and the block, or the program has a
    /// loop a lane can be cut out of): the barrier there keeps its fences
    /// and does not wait for the group ([`super::group_sync`]).
    fence_only: HashSet<usize>,
    /// A group barrier before every LDS access (a console wave run as two host waves).
    split_lds: bool,
    /// With `split_lds`, LDS accesses in lane branches: per IR block whether every lane runs
    /// it, and whether the host waves meet at its start and before its exit ([`lds_meetings`]).
    lds_meet: Option<(Vec<bool>, Vec<(bool, bool)>)>,
    /// A console wave64 program run as two host waves of 32 that exchange through LDS: the first
    /// of two exchange dwords, whether the group has no upper half (32 threads or fewer), and per
    /// IR block whether every lane runs it (exchanges need both halves there).
    exchange: Option<(u32, bool, Vec<bool>)>,
    /// With `exchange`: nothing is exchanged, each host wave acts as a wave
    /// of its own ([`with_local_waves`]).
    local: bool,
    /// The instruction being lowered may read a lane mask as a number under
    /// `local` (a bit count, a first set bit, `v_mbcnt`).
    local_ok: bool,
    /// With `local`: every mask read and lane read is taken per host wave
    /// ([`with_local_waves_any`]).
    local_any: bool,
    /// Pure 32-lane native local-wave mode: proven allocation-idiom shader with
    /// zero title LDS and no layout-sensitive intra-wave ops, so each 32-lane
    /// host warp uses hardware `ThreadIdInGroup` + `WaveGetLaneIndex()` (`0..31`)
    /// directly with zero LDS, zero `wave_base()` barrier/atomic, and single-word
    /// 32-bit ballot/popcnt/firstbit/mbcnt lowering.
    local_native32: bool,
    /// With `exchange`: VGPR values every lane holds alike ([`lane_uniform`]); a first-lane
    /// read of one needs nothing from the other host wave.
    uniform: HashSet<Value>,
    /// With `exchange`: the wave ORs that only steer a loop over each lane's own bits, which
    /// a host wave takes over its own lanes wherever they stand ([`super::own_bits`]).
    own_bits: super::own_bits::OwnBits,
    /// With `exchange`: constant-lane `v_writelane_b32` → `v_readlane_b32` SGPR spill map
    /// (Opt W1b), forwarding wave-uniform scalars without LDS exchange or barriers.
    spills: wave_opt::SpillMap,
    /// Exact BDD-backed `v0 == 0` / `v0 < 32` lane-range predicates for 1-D compute groups.
    lane_range: wave_opt::LaneRange,
    /// Dwords reserved per console wave in `exchange` (`4` for 2-word paired exchange when
    /// LDS fits within 32 KiB, else `2`).
    exchange_stride: u32,
    /// The console lane (0..63) of this thread, made in the entry block.
    clane: Option<V>,
    /// The first exchange dword of this thread's console wave ([`Self::exchange_pair`]).
    pair: Option<V>,
    /// A console wave64 program in host waves of 32: the LDS dword counting the console threads
    /// handed to host waves (`wave_base`), and the base made in the entry block.
    halves: Option<u32>,
    /// A program with console lanes in a group of several host waves (not `halves`): the LDS
    /// dword of `wave_base`'s counter. A host need not give a host wave a wave-aligned run of
    /// flat thread ids (NVIDIA fills 2-D groups from 16 x 2 tiles), so the waves take their
    /// console threads from a counter as with `halves` (fxceless issue #1243, Vice-Tay c125c0c).
    ticket: Option<u32>,
    wave_base: Option<V>,
    /// With `wave_base`: this thread's place among the active lanes of its host wave.
    wave_rank: Option<V>,
    /// The host waves of a console wave meet on their own ([`with_pair_meetings`]): the first
    /// of the LDS dwords that count each console wave's arrivals, and the dword of this
    /// thread's console wave (made in the entry block).
    pairs: Option<u32>,
    meeting: Option<V>,
    /// With `pairs`: the LDS accesses that need no meeting ([`LdsOrder`]).
    lds_unordered: HashSet<(usize, usize)>,
    /// LDS atomics in loops that get no meeting ([`LdsOrder::looped`]).
    lds_looped: HashSet<(usize, usize)>,
    /// With `pairs`: the console waves of the group, and the first of this console wave's
    /// exchange dwords ([`Self::exchange_dword`], made in the entry block).
    pair_waves: u32,
    pair_base: Option<V>,
    /// Vertex and mesh outputs holding 16-bit values: row, whether two per
    /// dword, and the row packed after it.
    half_outputs: HashMap<u8, (bool, Option<u8>)>,
    /// How lane masks become data.
    mask_data: MaskData,
    /// The instruction being lowered may read lane masks as data.
    mask_ok: bool,
    /// Ballots of masks read as data, by low dword: (low, high).
    ballots: HashMap<Value, (V, V)>,
    /// Masks whose ballot is being built: a mask whose lane bit needs its
    /// own value as a number (an opaque mask keyed by a dword it shares
    /// with another) would otherwise recurse until the stack overflows.
    balloting: HashSet<Value>,
    /// Block writing each value.
    def_block: HashMap<Value, usize>,
    /// IR block being lowered.
    cur_ir: usize,
    /// Whole-wave sections by block and start index.
    sections: HashMap<usize, HashMap<usize, super::wave::Section>>,
    /// Values written in a section that code outside it reads.
    section_out: HashSet<Value>,
    /// The program's constant table (the code from the first byte read
    /// through `s_getpc_b64` on): global, first byte, dwords.
    code_table: Option<(V, u32, u32)>,
    /// Loop headers' iteration counters (see [`LOOP_LIMIT`]): the phi by
    /// IR block, and its incoming (value, DXIL block) pairs.
    counters: HashMap<usize, (V, Vec<(V, usize)>)>,
    /// The block a loop stopped by [`LOOP_LIMIT`] leaves the program from.
    abort: Option<usize>,
}

/// Iterations after which a loop is left (per entry into it), unless
/// [`super::loop_limit`] says otherwise. The console runs a loop as long as
/// its data says; data the host has not mirrored yet (a null view reads
/// zeros) can make that four billion iterations, which hangs the host GPU
/// until the driver resets it. A lane that reaches the limit leaves the
/// program as killed (a pixel discards).
// shortcut: a genuine loop of more iterations than this is cut short too.
pub(super) const LOOP_LIMIT: u32 = 1 << 20;

/// Lane masks read as numbers (`s_bcnt1`, `s_ff1`, `v_mbcnt`, scalar
/// compares, bit tests) are ballots of the lanes' booleans, taken where the
/// mask is written: structurisation's `active` masks hold only lanes that
/// reach that block, so the ballot misses none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MaskData {
    /// Compute: host lane n is console lane n (the program declares the
    /// console's wave size), so ballots are the console's masks bit for bit
    /// and any use is exact.
    Console,
    /// Pixel and vertex programs: ballots over the host's wave, whatever its
    /// size. Only uses that mean the same on any wave are allowed: counts,
    /// the first lane, the count below a lane, equality (the HLSL wave
    /// operations the console compiler expands). Lane numbers stay host
    /// lanes throughout (`v_mbcnt`, `v_readlane` at a computed lane).
    Host,
    /// Mesh programs: their lanes and waves (LDS per console wave) are the
    /// console's but no host wave size can be declared.
    None,
}

/// What a value holding a lane mask read as a number stops with.
pub(super) const LANE_MASK: Why = "a lane mask read as data";
pub(super) const DIVERGENT_MASK_EXCHANGE: Why = "a lane mask exchanged where not every lane runs";
/// A mask with lanes outside EXEC where it is written, read as a number where the lanes that
/// run that block are not all of the wave.
pub(super) const MASK_ELSEWHERE: Why = "a lane mask holding lanes elsewhere read as data";

/// Instructions that read a lane mask (not EXEC implicitly, not a lane's
/// bit) as a number.
/// Per IR block: every lane of the wave that started the program runs it – no per-lane branch
/// separates it from the entry (it lies in no lane branch's region: the blocks reachable from
/// the branch that do not post-dominate it). None with an indirect exit (not followed).
fn all_lane_blocks(p: &Program, st: &Structured) -> Option<Vec<bool>> {
    all_lane_blocks_of(p, st, false)
}

/// [`all_lane_blocks`]; with `group`, of every console wave of the thread group: the branches
/// a console wave takes together ([`Structured::wide`]) count as per-lane branches too, as
/// two console waves of one group may take them different ways.
fn all_lane_blocks_of(p: &Program, st: &Structured, group: bool) -> Option<Vec<bool>> {
    let n = st.exits.len();
    let mut all = vec![true; n];
    for (_, region) in lane_regions_of(p, st, group)? {
        for b in (0..n).filter(|&b| region[b]) {
            all[b] = false;
        }
    }
    Some(all)
}

/// Every per-lane branch (by its block) with its region: the blocks reachable from it that do
/// not post-dominate it, which only some lanes run. Not the branches the wave takes together
/// ([`Structured::wide`]), nor those on scalar or provably group-uniform conditions. None with
/// an indirect exit.
fn lane_regions(p: &Program, st: &Structured) -> Option<Vec<(usize, Vec<bool>)>> {
    lane_regions_of(p, st, false)
}

/// [`lane_regions`]; with `group`, the wave-wide branches too ([`all_lane_blocks_of`]).
/// With console waves meeting on their own ([`with_pair_meetings`]), a branch that closes a
/// loop (the code leads back to it) is in its own region: a lane that left the loop does not
/// run it again. (Not yet for the other programs: their translations stay as they were.)
fn lane_regions_of(p: &Program, st: &Structured, group: bool) -> Option<Vec<(usize, Vec<bool>)>> {
    let loops = PAIR_MEETINGS.get();
    let n = st.exits.len();
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b, e) in st.exits.iter().enumerate() {
        match *e {
            LaneExit::Jump(t) => succ[b].push(t),
            LaneExit::Branch { taken, not_taken, .. } => {
                succ[b].push(taken);
                succ[b].push(not_taken);
            }
            LaneExit::End => {}
            LaneExit::Indirect => return None,
        }
    }
    // post-dominators (bitsets; a virtual exit after every End)
    let words = n.div_ceil(64);
    let full = vec![u64::MAX; words];
    let mut pdom: Vec<Vec<u64>> = (0..n).map(|b| if succ[b].is_empty() { let mut v = vec![0; words]; v[b / 64] |= 1 << (b % 64); v } else { full.clone() }).collect();
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            if succ[b].is_empty() {
                continue;
            }
            let mut v = full.clone();
            for &t in &succ[b] {
                for w in 0..words {
                    v[w] &= pdom[t][w];
                }
            }
            v[b / 64] |= 1 << (b % 64);
            if v != pdom[b] {
                pdom[b] = v;
                changed = true;
            }
        }
    }
    let build_regions = |group_uniform: &HashSet<Value>, group_mode: bool| -> Vec<(usize, Vec<bool>)> {
        let mut regions = Vec::new();
        for (d, e) in st.exits.iter().enumerate() {
            let LaneExit::Branch { when, .. } = *e else { continue };
            // (a branch each host wave takes for itself separates the halves of a console wave)
            if st.wide.contains(&d) && !st.host_wide.contains(&d) && !group_mode
                || st.bools.support(when).iter().all(|a| match a {
                    Atom::Uniform(_) => true,
                    Atom::Lane(v) => group_uniform.contains(v),
                    _ => false,
                })
            {
                continue; // a wave-wide or group-uniform branch: all lanes go the same way
            }
            // blocks reachable from the lane branch that do not post-dominate it
            let mut seen = vec![false; n];
            let mut stack: Vec<usize> = succ[d].clone();
            while let Some(b) = stack.pop() {
                if seen[b] || pdom[d][b / 64] >> (b % 64) & 1 == 1 && !(loops && b == d) {
                    continue;
                }
                seen[b] = true;
                stack.extend(succ[b].iter().copied());
            }
            regions.push((d, seen));
        }
        regions
    };

    // Monotone fixpoint: prove barrier-synchronized constant-address LDS reads
    // (and pure VALU compares derived from them) group-uniform so branches like
    // `if (lds[count] < 2) skip_sort;` keep native hardware `s_barrier`s inside.
    let mut group_uniform: HashSet<Value> = HashSet::new();
    for _ in 0..4 {
        let mut all_group = vec![true; n];
        for (_, region) in build_regions(&group_uniform, true) {
            for b in (0..n).filter(|&b| region[b]) {
                all_group[b] = false;
            }
        }
        let next = wave_opt::group_uniform_values(p, st, &all_group);
        if next.len() <= group_uniform.len() {
            group_uniform = next;
            break;
        }
        group_uniform = next;
    }

    Some(build_regions(&group_uniform, group))
}

/// The per-lane branches (by block) whose regions hold a block of `needs` (blocks where two
/// host waves must meet, [`take_needs`]): the ones to take wave-wide
/// ([`crate::structure::structure_wide`]) so that every lane runs those blocks. None if one
/// of them is a branch whose wave-wide meaning is not known ([`Structured::wave_any`]).
pub(super) fn branches_around(p: &Program, st: &Structured, needs: &[usize]) -> Option<Vec<usize>> {
    let mut out = Vec::new();
    for (d, region) in lane_regions(p, st)? {
        if needs.iter().any(|&b| region.get(b).copied().unwrap_or(false)) {
            st.wave_any.get(d).copied().flatten()?;
            out.push(d);
        }
    }
    Some(out)
}

/// The per-lane branches (by block) that close a loop or leave one, whose wave-wide meaning
/// is known ([`Structured::wave_any`]): the ones a host wave takes together
/// ([`crate::structure::structure_wide_host`]) so that its lanes stay one wave behind the
/// loop. Not the branches the wave takes together already, nor those on scalar conditions.
pub(super) fn loop_branches(p: &Program, st: &Structured) -> HashSet<usize> {
    let n = p.blocks.len();
    let mut rpo = vec![usize::MAX; n];
    for (i, b) in crate::ir::reverse_postorder(&p.blocks).into_iter().enumerate() {
        rpo[b] = i;
    }
    let succ = |b: usize| -> Vec<usize> {
        match p.blocks[b].exit {
            Exit::Jump(t) => vec![t],
            Exit::Branch { taken, not_taken } => vec![taken, not_taken],
            _ => Vec::new(),
        }
    };
    let mut out = HashSet::new();
    for latch in (0..n).filter(|&b| rpo[b] != usize::MAX) {
        for head in succ(latch).into_iter().filter(|&h| rpo[h] <= rpo[latch]) {
            // the loop's blocks: the head, and what reaches the latch without passing it
            let mut body = vec![false; n];
            body[head] = true;
            let mut stack = vec![latch];
            while let Some(b) = stack.pop() {
                if body[b] {
                    continue;
                }
                body[b] = true;
                stack.extend(p.blocks[b].preds.iter().copied().filter(|&q| rpo[q] != usize::MAX));
            }
            for b in (0..n).filter(|&b| body[b]) {
                let LaneExit::Branch { when, taken, not_taken } = st.exits[b] else { continue };
                let leaves = !body[taken] || !body[not_taken] || b == latch;
                let per_lane = !st.wide.contains(&b)
                    && !st.bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_)));
                if leaves && per_lane && st.wave_any.get(b).copied().flatten().is_some() {
                    out.insert(b);
                }
            }
        }
    }
    out
}

/// Whether accesses outside a program's own shared memory are done as the console does them
/// (reads give 0, writes are dropped; `VICTORY_LDS_BOUNDS=0`: taken as inside, as before).
fn lds_bounds() -> bool {
    !std::env::var("VICTORY_LDS_BOUNDS").is_ok_and(|v| v.trim() == "0")
}

/// Whether a refusal is of code that needs every lane of the wave where it stands (two host
/// waves meeting there), which the other forms of the program may give it.
pub(super) fn needs_every_lane(what: &str) -> bool {
    what.ends_with("where not every lane runs") || what == MASK_ELSEWHERE
}

/// The blocks where the last lowering on this thread wanted every lane and did not have it
/// (its "... where not every lane runs" refusals), which it forgets.
pub(super) fn take_needs() -> Vec<usize> {
    NEEDS.take()
}

/// Puts back what [`take_needs`] gave (a lowering tried in between is forgotten).
pub(super) fn set_needs(needs: Vec<usize>) {
    NEEDS.set(needs);
}

fn need(block: usize) {
    NEEDS.with_borrow_mut(|n| {
        if !n.contains(&block) {
            n.push(block);
        }
    });
}

/// VGPR values that are the same in every lane holding them (`all` is [`all_lane_blocks`]):
/// written by an instruction every arriving lane runs (no guard), lane by lane, from scalars,
/// constants and such values; or loaded from an address made of them. The compiler keeps
/// wave-uniform data in VGPRs and fetches it with `v_readfirstlane`.
/// shortcut: a value joined by a phi counts only where every predecessor is a block all lanes
/// run (no lane branch can have split the arriving lanes); loop-carried values never do.
fn lane_uniform(
    p: &Program,
    st: &Structured,
    all: &[bool],
    ordered_lds: bool,
    unstable: &HashSet<(usize, usize)>,
) -> HashSet<Value> {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let mut same: HashSet<Value> = HashSet::new();
    for b in crate::ir::reverse_postorder(&p.blocks) {
        let block = &p.blocks[b];
        let whole = block.preds.iter().all(|&q| all.get(q).copied().unwrap_or(false));
        for phi in &block.phis {
            if matches!(phi.reg, Reg::V(_)) && whole && phi.args.iter().all(|a| same.contains(a)) {
                same.insert(phi.value);
            }
        }
        for (i, inst) in block.insts.iter().enumerate() {
            let name = inst.name();
            if st.guards[b][i].is_some() {
                continue; // lanes outside EXEC keep another value
            }
            let ops: Vec<Operand> = match &inst.fields {
                Fields::Valu(v)
                    if v.dpp.is_none()
                        && v.sdwa.is_none()
                        && !name.starts_with("v_mbcnt")
                        && !name.starts_with("v_cmpx")
                        && !name.contains("lane") =>
                {
                    v.src.clone()
                }
                Fields::Ds {
                    addr: Some(Operand::Vector { reg, dwords: 1 }),
                    gds: false,
                    ..
                } if ordered_lds && name == "ds_read_b32" && !unstable.contains(&(b, i)) => {
                    if inst.read(Reg::V(*reg)).is_some_and(|a| same.contains(&a)) {
                        same.extend(inst.writes.iter().map(|w| w.1));
                    }
                    continue;
                }
                _ => continue,
            };
            let alike = ops.iter().all(|op| match *op {
                Operand::Vector { reg, .. } => {
                    // every dword of the operand the instruction reads from that register on
                    let read: Vec<Value> =
                        inst.reads.iter().filter(|r| matches!(r.0, Reg::V(x) if x >= reg)).map(|r| r.1).collect();
                    !read.is_empty() && read.iter().all(|x| same.contains(x))
                }
                // a scalar is one value; a lane mask is not, unless a compare of such values made it
                Operand::Scalar { code, .. } if code != NULL => {
                    inst.read(Reg::S(code)).is_none_or(|x| !is_mask(x) || same.contains(&x))
                }
                _ => true,
            });
            if alike {
                same.extend(inst.writes.iter().filter(|w| w.0 != Reg::Scc).map(|w| w.1));
            }
        }
    }
    same
}

/// What a register value holds, for [`wave_local`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Wave {
    /// Nothing that depends on how the threads are divided into waves.
    Plain,
    /// The number of the wave's first lane in a mask (`s_ff1`).
    First,
    /// A reduction over the wave's lanes: a count, a sum, a minimum...
    Total(super::wave::Op),
    /// A count or sum over the lanes below this one.
    Prefix,
    /// Derived from what a first-lane atomic returned: the slots the wave reserved.
    Base,
    /// A mix the idiom does not make.
    Mixed,
}

/// Returns `true` iff every `v_mbcnt_*` reading the all-ones mask (`-1`, i.e.,
/// the lane index) is consumed solely by `v_mbcnt_hi_u32_b32(-1, ...)` or
/// first-lane equality checks (`v_cmp_eq_*` / `v_cmpx_eq_*`), guaranteeing no
/// code treats `v_mbcnt(-1)` as a 0..63 group thread ID or memory offset.
fn mbcnt_lane_only_for_first(p: &Program) -> bool {
    let mut lane_vals: HashSet<Value> = HashSet::new();
    for block in &p.blocks {
        for inst in &block.insts {
            if matches!(inst.name(), "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32")
                && let Fields::Valu(v) = &inst.fields
                && matches!(v.src.first(), Some(&Operand::Const(193)))
            {
                for &(r, w) in &inst.writes {
                    if matches!(r, Reg::V(_)) {
                        lane_vals.insert(w);
                    }
                }
            }
        }
    }
    if lane_vals.is_empty() {
        return true;
    }
    for block in &p.blocks {
        for phi in &block.phis {
            if phi.args.iter().any(|a| lane_vals.contains(a)) {
                return false;
            }
        }
        for inst in &block.insts {
            let name = inst.name();
            let allowed = matches!(
                name,
                "v_cmp_eq_i32" | "v_cmp_eq_u32" | "v_cmpx_eq_i32" | "v_cmpx_eq_u32"
            ) || (name == "v_mbcnt_hi_u32_b32"
                && matches!(&inst.fields, Fields::Valu(v) if matches!(v.src.first(), Some(&Operand::Const(193)))));
            if allowed {
                continue;
            }
            for &(r, v) in &inst.reads {
                if !lane_vals.contains(&v) {
                    continue;
                }
                // Guarded writes keep the old value of their destination VGPR for
                // inactive lanes; that self-read is not a semantic consumer.
                let self_kept = matches!(r, Reg::V(_)) && inst.writes.iter().any(|w| w.0 == r);
                if !self_kept {
                    return false;
                }
            }
        }
    }
    true
}

/// Identifies single-leader diamond blocks (`B_leader -> B_merge`) whose
/// predecessor `B_enter` elects the first active lane (`s_ff1_i32_b64` compared
/// against a lane index) and branches directly to `B_leader` and `B_merge`,
/// with `B_leader` jumping unconditionally to `B_merge`. Deferring constant-
/// offset `write_tag` dirty marks from `B_leader` to `B_merge` keeps `B_leader`
/// a clean 2-way structured diamond so NVIDIA SM86 ITS always reconverges
/// before `WaveReadLaneFirst` in `B_merge`.
fn find_leader_defer_targets(
    p: &Program,
    st: &Structured,
    idom: &[usize],
) -> HashMap<usize, usize> {
    let mut map = HashMap::new();
    for (enter, blk) in p.blocks.iter().enumerate() {
        let LaneExit::Branch { taken: then, not_taken: else_, .. } = st.exits[enter] else {
            continue;
        };
        if then == else_ {
            continue;
        }
        // Check whether `enter` computes `s_ff1_i32_b64` and compares its result
        // in a first-lane equality check (`v_cmp_eq_*` / `v_cmpx_eq_*`).
        let mut ff1_vals: HashSet<Value> = HashSet::new();
        let mut has_leader_cmp = false;
        for inst in &blk.insts {
            if inst.name() == "s_ff1_i32_b64" {
                for &(r, w) in &inst.writes {
                    if matches!(r, Reg::S(_)) {
                        ff1_vals.insert(w);
                    }
                }
            } else if matches!(
                inst.name(),
                "v_cmp_eq_i32" | "v_cmp_eq_u32" | "v_cmpx_eq_i32" | "v_cmpx_eq_u32"
            ) && inst.reads.iter().any(|(_, v)| ff1_vals.contains(v))
            {
                has_leader_cmp = true;
            }
        }
        if !has_leader_cmp {
            continue;
        }
        let check_arm = |arm: usize, merge: usize| {
            p.blocks[arm].preds.as_slice() == [enter]
                && matches!(st.exits[arm], LaneExit::Jump(t) if t == merge)
                && Lower::dominates_block(idom, enter, merge)
        };
        if check_arm(then, else_) {
            map.insert(then, else_);
        } else if check_arm(else_, then) {
            map.insert(else_, then);
        }
    }
    map
}

/// Whether a console wave64 program may run with each host wave as a wave of its own
/// ([`with_local_waves`]): its wave-wide values are used only as the allocation idiom uses
/// them, which does not care how the threads are divided into waves. A first-lane number only
/// picks the first lane; a count or sum only goes into that lane's atomic on a shared counter;
/// a prefix only goes onto the base that atomic returned; the first lane does nothing else.
/// Anything else done with them takes one wave to be the whole thread group (a tile's result,
/// say) and is refused, with the offset and what was found.
/// Lane masks read as numbers by other instructions and lane reads outside whole-wave sections
/// are stopped by the lowering itself.
// shortcut: `v_readfirstlane` of a value that differs between lanes is taken as it is (this
// host wave's first lane), and a guarded write of a plain value over a wave-dependent one is
// the only mix of old and new lanes that is looked at.
pub(super) fn wave_local(p: &Program, st: &Structured) -> Result<(), (usize, &'static str)> {
    use super::wave::{Op, Shape};
    const FIRST: Why = "a wave's first-lane number used as data";
    const TOTAL: Why = "a count or sum over the wave used as data";
    const PREFIX: Why = "a count or sum over the lanes below used without a reserved base";
    const MIXED: Why = "a value that depends on the wave on some paths only";
    const EFFECT: Why = "a write by the wave's first lane other than its reservation";
    fn of(kind: &HashMap<Value, Wave>, v: Option<Value>) -> Wave {
        v.and_then(|v| kind.get(&v).copied()).unwrap_or(Wave::Plain)
    }
    fn put(kind: &mut HashMap<Value, Wave>, v: Value, k: Wave) {
        if k == Wave::Plain {
            kind.remove(&v);
        } else {
            kind.insert(v, k);
        }
    }
    let wild = |k: Wave| !matches!(k, Wave::Plain | Wave::Base);
    let why = |k: Wave| match k {
        Wave::First => FIRST,
        Wave::Total(_) => TOTAL,
        Wave::Prefix => PREFIX,
        _ => MIXED,
    };
    // a mask (by its low dword) under which only a wave's first lane runs
    let first_mask = |firsts: &HashSet<Value>, m: Option<Value>| {
        m.and_then(|m| st.masks.get(&m)).is_some_and(|&b| {
            st.bools
                .support(b)
                .iter()
                .any(|a| matches!(a, Atom::Lane(v) if firsts.contains(v)))
        })
    };
    // One instruction outside a section: the kind of what it writes, and whether it is a
    // first lane's reservation.
    let step = |inst: &Inst, kind: &HashMap<Value, Wave>, firsts: &mut HashSet<Value>| -> Result<(Wave, bool), Why> {
        let name = inst.name();
        let val = |op: &Operand| match *op {
            Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
            Operand::Scalar { code, .. } if code != NULL => inst.read(Reg::S(code)),
            _ => None,
        };
        let ops: Vec<Operand> = match &inst.fields {
            Fields::Valu(v) => v.src.clone(),
            Fields::Sop { dst, src, .. } => {
                let mut o = src.clone();
                if matches!(name, "s_addk_i32" | "s_mulk_i32") {
                    o.extend(dst.iter().copied());
                }
                o
            }
            Fields::Buffer { data, .. } if name.contains("_atomic_") || name.contains("_store_") => {
                data.iter().copied().collect()
            }
            Fields::Ds { data, .. } if matches!(name, "ds_add_rtn_u32" | "ds_add_u32") => {
                data.iter().copied().collect()
            }
            _ => Vec::new(),
        };
        let kinds: Vec<Wave> = ops.iter().map(|o| of(kind, val(o))).collect();
        // Everything else it reads (addresses, descriptors, SCC, the high dwords of wide
        // operands) must not depend on the wave. Not EXEC, and not the old value of a VGPR it
        // writes, which only the lanes outside EXEC keep.
        let named: Vec<Value> = ops.iter().filter_map(&val).collect();
        for &(r, v) in &inst.reads {
            let kept = matches!(r, Reg::V(_)) && inst.writes.iter().any(|w| w.0 == r);
            if matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1) || kept || named.contains(&v) {
                continue;
            }
            let k = of(kind, Some(v));
            if wild(k) {
                return Err(why(k));
            }
        }
        let w = kinds.iter().copied().find(|&k| wild(k)).unwrap_or(Wave::Mixed);
        let sum = |k: Wave| k == Wave::Total(Op::AddU);
        let is_mask = |o: &Operand| {
            val(o).is_some_and(|v| st.masks.contains_key(&v) || st.highs.contains_key(&v))
        };
        let mut reserved = false;
        let out = match (name, &kinds[..]) {
            ("s_ff1_i32_b64" | "s_ff1_i32_b32", _) if ops.first().is_some_and(is_mask) => Wave::First,
            ("s_bcnt1_i32_b64" | "s_bcnt1_i32_b32", _) if ops.first().is_some_and(is_mask) => {
                Wave::Total(Op::AddU)
            }
            // bits of a mask below the lane; with -1 for the mask, the lane's number
            ("v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32", [_, b]) => {
                match (matches!(ops[0], Operand::Scalar { .. }), *b) {
                    (_, Wave::Prefix) | (true, Wave::Plain | Wave::Base) => Wave::Prefix,
                    (false, Wave::Plain | Wave::Base) => Wave::Plain,
                    (_, k) => return Err(why(k)),
                }
            }
            // nothing wave-dependent goes in; what derives from a reserved base stays marked
            _ if !kinds.iter().any(|&k| wild(k)) => {
                let derives = matches!(inst.fields, Fields::Valu(_) | Fields::Sop { .. });
                if derives && kinds.contains(&Wave::Base) { Wave::Base } else { Wave::Plain }
            }
            ("v_mov_b32" | "s_mov_b32", [k]) => *k,
            ("v_cmp_eq_i32" | "v_cmp_eq_u32" | "v_cmpx_eq_i32" | "v_cmpx_eq_u32", [a, b]) => {
                // the lane whose own number is the first lane's
                let lane = match (*a, *b) {
                    (Wave::First, k) if !wild(k) => &ops[1],
                    (k, Wave::First) if !wild(k) => &ops[0],
                    _ => return Err(why(w)),
                };
                if !matches!(lane, Operand::Vector { .. }) {
                    return Err(FIRST);
                }
                let mask = match &inst.fields {
                    _ if name.starts_with("v_cmpx") => inst.write(Reg::S(EXEC)),
                    Fields::Valu(v) => match v.dst {
                        Some(Operand::Scalar { code, .. }) => inst.write(Reg::S(code)),
                        _ => None,
                    },
                    _ => None,
                };
                firsts.extend(mask);
                Wave::Plain
            }
            ("v_add_nc_u32" | "s_add_i32", [a, b]) => match (*a, *b) {
                (Wave::Prefix, Wave::Base) | (Wave::Base, Wave::Prefix) => Wave::Base,
                (Wave::Prefix, Wave::Plain | Wave::Prefix) | (Wave::Plain, Wave::Prefix) => Wave::Prefix,
                (x, y) if sum(x) && sum(y) => x,
                _ => return Err(why(w)),
            },
            ("v_sub_nc_u32" | "s_sub_i32", [a, b]) => match (*a, *b) {
                (Wave::Base, Wave::Prefix) => Wave::Base,
                (Wave::Prefix, Wave::Plain) => Wave::Prefix,
                (Wave::Plain, y) if sum(y) && matches!(ops[0], Operand::Const(128)) => y,
                _ => return Err(why(w)),
            },
            ("s_mul_i32" | "v_mul_lo_u32" | "v_mul_u32_u24", [a, b]) => match (*a, *b) {
                (x, Wave::Plain) | (Wave::Plain, x) if sum(x) || x == Wave::Prefix => x,
                _ => return Err(why(w)),
            },
            ("s_lshl_b32", [x, Wave::Plain]) | ("v_lshlrev_b32", [Wave::Plain, x])
                if sum(*x) || *x == Wave::Prefix =>
            {
                *x
            }
            ("v_lshl_add_u32", [Wave::Prefix, Wave::Plain, c]) if !wild(*c) => {
                if *c == Wave::Base { Wave::Base } else { Wave::Prefix }
            }
            // the reservation: the first lane adds its wave's total to a shared counter
            // (either a global buffer atomic or an LDS atomic counter).
            (_, [Wave::Total(op)]) if name.contains("_atomic_") || matches!(name, "ds_add_rtn_u32" | "ds_add_u32") => {
                let ok_op = match op {
                    Op::AddU => matches!(name, "buffer_atomic_add" | "ds_add_rtn_u32" | "ds_add_u32"),
                    Op::MinU => name == "buffer_atomic_umin",
                    Op::MaxU => name == "buffer_atomic_umax",
                    Op::MinI => name == "buffer_atomic_smin",
                    Op::MaxI => name == "buffer_atomic_smax",
                    Op::Or => name == "buffer_atomic_or",
                    Op::And => name == "buffer_atomic_and",
                    Op::Xor => name == "buffer_atomic_xor",
                    _ => false,
                };
                if !ok_op || !first_mask(firsts, inst.read(Reg::S(EXEC))) {
                    return Err(TOTAL);
                }
                reserved = true;
                Wave::Base
            }
            _ => return Err(why(w)),
        };
        Ok((out, reserved))
    };
    let sections: Vec<_> = (0..p.blocks.len()).map(|b| super::wave::sections(p, b)).collect();
    let order = crate::ir::reverse_postorder(&p.blocks);
    let pass = |kind: &mut HashMap<Value, Wave>, firsts: &mut HashSet<Value>, check: bool| -> Result<(), (usize, Why)> {
        for &b in &order {
            let block = &p.blocks[b];
            for phi in &block.phis {
                let mut k = Wave::Plain;
                for (n, &a) in phi.args.iter().enumerate() {
                    let x = of(kind, Some(a));
                    k = match (k, x) {
                        _ if n == 0 => x,
                        (k, x) if k == x => k,
                        (Wave::Plain, m @ (Wave::Base | Wave::Prefix))
                        | (m @ (Wave::Base | Wave::Prefix), Wave::Plain) => m,
                        _ => Wave::Mixed,
                    };
                }
                put(kind, phi.value, k);
            }
            for (i, inst) in block.insts.iter().enumerate() {
                // inside a whole-wave section: what the simulation found each value to be
                if let Some((_, sec)) = sections[b].iter().find(|(s, sec)| i > **s && i < sec.end) {
                    for &(_, w) in &inst.writes {
                        let k = match sec.shapes.get(&w) {
                            None => Wave::Mixed,
                            Some(&Shape::K(_)) => Wave::Plain,
                            Some(&Shape::Value(v)) => of(kind, Some(v)),
                            Some(&Shape::Masked(src, _, _)) => of(kind, Some(src)),
                            Some(&Shape::Active(op, src, mask, _)) => match of(kind, Some(src)) {
                                Wave::Plain | Wave::Base => Wave::Total(op),
                                // the first lane's own sum of a total is that total
                                Wave::Total(o) if o == op && first_mask(firsts, Some(mask)) => Wave::Total(op),
                                _ => Wave::Mixed,
                            },
                            Some(&Shape::Prefix(Op::AddU, src, mask, _, _)) => match of(kind, Some(src)) {
                                Wave::Plain | Wave::Base => Wave::Prefix,
                                Wave::Total(Op::AddU) if first_mask(firsts, Some(mask)) => Wave::Prefix,
                                _ => Wave::Mixed,
                            },
                            Some(_) => Wave::Mixed,
                        };
                        put(kind, w, k);
                    }
                    continue;
                }
                let name = inst.name();
                if name.starts_with("s_cbranch") {
                    continue; // with the block's exit, below
                }
                let (k, reserved) = match step(inst, kind, firsts) {
                    Ok(r) => r,
                    Err(why) if check => return Err((inst.machine.offset, why)),
                    Err(_) => (Wave::Mixed, false),
                };
                // the same test as `Lower::inst`'s `effect`
                let effect = matches!(inst.fields, Fields::Exp { .. })
                    || matches!(inst.fields, Fields::Flat { .. }) && !name.starts_with("global_load_")
                    || name.contains("store")
                    || name.contains("atomic")
                    || matches!(inst.fields, Fields::Ds { .. })
                        && !(name.starts_with("ds_read")
                            || name.starts_with("ds_swizzle")
                            || name.contains("permute"));
                if check && effect && !reserved && first_mask(firsts, inst.read(Reg::S(EXEC))) {
                    return Err((inst.machine.offset, EFFECT));
                }
                let guarded = st.guards[b][i].is_some();
                for &(r, w) in &inst.writes {
                    let mut kw = match r {
                        // "some lane is counted" keeps the count's kind; any other SCC is one bit of data
                        Reg::Scc if !name.starts_with("s_bcnt1") => {
                            if wild(k) { Wave::Mixed } else { Wave::Plain }
                        }
                        _ => k,
                    };
                    // a guarded write leaves the old value in the lanes outside EXEC
                    if guarded
                        && matches!(r, Reg::V(_))
                        && kw == Wave::Plain
                        && matches!(of(kind, inst.read(r)), Wave::First | Wave::Total(_) | Wave::Prefix)
                    {
                        kw = Wave::Mixed;
                    }
                    put(kind, w, kw);
                }
            }
            // a branch on "some lane is counted": fine where the structure made it the lane's
            // own bit (the mask is EXEC under a scalar condition)
            if check
                && let Some(last) = block.insts.last()
                && last.name().starts_with("s_cbranch_scc")
                && let Some(scc) = last.read(Reg::Scc)
                && wild(of(kind, Some(scc)))
            {
                let own = matches!(st.exits[b], LaneExit::Branch { when, .. }
                    if !st.bools.support(when).iter().any(|a| matches!(a, Atom::Uniform(v) if *v == scc)));
                if !own {
                    return Err((last.machine.offset, TOTAL));
                }
            }
        }
        Ok(())
    };
    let mut kind: HashMap<Value, Wave> = HashMap::new();
    let mut firsts: HashSet<Value> = HashSet::new();
    // to a fixpoint (values carried around loops), then once more to say what is wrong
    let mut settled = false;
    for _ in 0..16 {
        let before = (kind.clone(), firsts.len());
        pass(&mut kind, &mut firsts, false)?;
        if (&before.0, before.1) == (&kind, firsts.len()) {
            settled = true;
            break;
        }
    }
    if !settled {
        return Err((0, MIXED));
    }
    pass(&mut kind, &mut firsts, true)
}

/// The mode of a group barrier the translation adds (host waves meeting):
/// a wait for the group with a shared-memory fence; the fence alone with
/// `VICTORY_GROUP_SYNC=0` ([`super::group_sync`]).
fn meeting_mode() -> u32 {
    if super::group_sync() == 0 { 8 } else { 1 | 8 }
}

/// LDS accesses of a console wave run as two host waves, where some sit in blocks that only
/// some lanes run (`all` is [`all_lane_blocks`]): per IR block, whether the host waves meet (a
/// group barrier) at its start and before its exit. `None` if barriers cannot keep the
/// console's order.
///
/// The console runs the wave's lanes in step, so an LDS write is seen by every later read. Two
/// host waves keep that order if they meet between any two accesses of which one writes. A
/// barrier must be run by every thread, so it cannot stand in a lane branch's region; but
/// every way into and out of such a region passes a block all lanes run, and the waves meet
/// LDS accesses (block, instruction) whose order against the other lanes of their console wave
/// does not count, and of those the reads that may see an LDS atomic of another lane
/// ([`with_pair_meetings`] only).
#[derive(Default)]
pub(super) struct LdsOrder {
    /// No plain write (`ds_write*`) can stand between them and another access without a group
    /// barrier (`s_barrier`) between: what they read was written before the last barrier, or
    /// is changed by atomics only, whose order among the lanes is any the console may take
    /// between its waves too (the triangle clip's relocation pass: a compare-exchange loop
    /// over the list a first pass wrote). They need no meeting of the host waves.
    pub(super) unordered: HashSet<(usize, usize)>,
    /// Of `unordered`, the reads near an LDS atomic: the two halves of a console wave may see
    /// different values there ([`lane_uniform`] does not take them as alike).
    pub(super) unstable: HashSet<(usize, usize)>,
    /// Subset of `unordered` that is only safe when each host wave runs
    /// independently (`LOCAL_WAVES`): a barrier-free piece with either
    /// `Kind::Atomic` + `Kind::Read` or a multi/looped `_rtn` atomic reduction
    /// (and no `all_single_wave` / `all_disjoint` proof). Whenever a 64-lane
    /// console wave is split across two 32-lane host waves (both single-wave
    /// lockstep and multi-wave `PAIR_MEETINGS`), the two halves MUST still
    /// meet (`self.meet()`) between these accesses.
    pub(super) atomic_read_race: HashSet<(usize, usize)>,
    /// LDS atomics in a loop that no plain LDS write or read leads into or stands in: they get
    /// no meeting of the host waves ([`loop_atomics_on`]), with or without
    /// [`with_pair_meetings`].
    ///
    /// A meeting is a group barrier, and the host waves take a loop each on its own
    /// (`crate::structure::structure_wide_host`, or lane by lane): one that makes fewer rounds
    /// stands at the barrier behind the loop while the others stand at the one inside it, the
    /// host lets them all go on, and the first reads what the others have not written yet.
    /// Seen in `CS_SortRayTiles` (the cloud pass, 256 threads, the game, build 1.0.2.1; captures
    /// cloud3 and cloud4, RTX 4070 SUPER): its counting and its scattering loop take 15
    /// entries a thread, the last threads none; the host waves of those read the bins' counts
    /// while the others still counted, the places they worked out overlapped, and of the 1,068
    /// tiles of the sorted class 971 were left (644: 605), the others written over or never
    /// moved. A tile that is not in the list gets no ray: a square of clear sky in a cloud,
    /// 8 by 4 of the clouds' pixels, until a later frame traces it (seen for a second or two
    /// after a cut, when no earlier frame's cloud stands in).
    ///
    /// Without the meeting the atomic's order against the accesses around the loop is kept by
    /// their own meetings and the title's barriers: what comes before the loop is asked for
    /// here (nothing but atomics, back to a barrier), and what comes behind it meets first,
    /// which every thread does only once its loop is done.
    pub(super) looped: HashSet<(usize, usize)>,
}

/// [`LdsOrder`] of `p`: the program cut at its `s_barrier`s into pieces joined by the edges
/// between blocks; an access is ordered when a plain write stands in a piece it can reach or
/// be reached from (or it is a plain write that can reach itself or another access).
/// A piece whose every LDS access runs exclusively on thread 0 (`v0 == 0`) or
/// within the single lower 32-lane host wave (`v0 < 32`) of a 1-D group needs
/// no inter-wave meeting.
pub(super) fn lds_order(
    p: &crate::ir::Program,
    st: &Structured,
    native: &NativeProgram,
) -> LdsOrder {
    #[derive(Clone, Copy, PartialEq)]
    enum Kind {
        Read,
        Write,
        Atomic,
    }
    let n = st.exits.len().min(p.blocks.len());
    let range = wave_opt::LaneRange::analyze(p, native);
    // pieces: per block, the barriers' places; piece k of block b lies after its k-th barrier
    let mut first = vec![0usize; n + 1];
    for b in 0..n {
        let barriers = p.blocks[b].insts.iter().filter(|i| i.name() == "s_barrier").count();
        first[b + 1] = first[b] + barriers + 1;
    }
    let pieces = first[n];
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); pieces];
    // (block, inst, kind, thread_zero_only, single_low_half_only)
    let mut accesses: Vec<Vec<(usize, usize, Kind, bool, bool)>> = vec![Vec::new(); pieces];
    for b in 0..n {
        let mut k = first[b];
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            let name = inst.name();
            if name == "s_barrier" {
                k += 1;
                continue;
            }
            if !matches!(inst.fields, Fields::Ds { gds: false, .. }) || name.starts_with("ds_swizzle") || name.contains("permute") {
                continue;
            }
            let kind = if name.starts_with("ds_read") {
                Kind::Read
            } else if name.starts_with("ds_write") {
                Kind::Write
            } else {
                Kind::Atomic
            };
            let t0_only = range.inst_is_thread_zero(st, b, i);
            let lo_half_only = t0_only || range.inst_is_low_half(st, b, i);
            accesses[k].push((b, i, kind, t0_only, lo_half_only));
        }
        let last = first[b + 1] - 1;
        let to: Vec<usize> = match st.exits[b] {
            LaneExit::Jump(t) => vec![t],
            LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
            LaneExit::End => Vec::new(),
            // (anywhere: every access stays ordered)
            LaneExit::Indirect => return LdsOrder::default(),
        };
        succ[last].extend(to.into_iter().filter(|&t| t < n).map(|t| first[t]));
    }
    let mut pred: Vec<Vec<usize>> = vec![Vec::new(); pieces];
    for (a, s) in succ.iter().enumerate() {
        for &t in s {
            pred[t].push(a);
        }
    }
    // the pieces reachable from each (`next`) and reaching it, itself only on a cycle
    let reach = |edges: &Vec<Vec<usize>>, from: usize| -> Vec<bool> {
        let mut seen = vec![false; pieces];
        let mut stack = edges[from].clone();
        while let Some(x) = stack.pop() {
            if !seen[x] {
                seen[x] = true;
                stack.extend(edges[x].iter().copied());
            }
        }
        seen
    };
    let mut out = LdsOrder::default();
    for k in 0..pieces {
        if accesses[k].is_empty() {
            continue;
        }
        let (fwd, bwd) = (reach(&succ, k), reach(&pred, k));
        let near: Vec<&(usize, usize, Kind, bool, bool)> = (0..pieces)
            .filter(|&x| x == k || fwd[x] || bwd[x])
            .flat_map(|x| accesses[x].iter())
            .collect();
        let all_t0 = near.iter().all(|a| a.3);
        let all_single_wave = near.iter().all(|a| a.4);
        let reads = near.iter().any(|a| a.2 == Kind::Read);
        let writes = near.iter().any(|a| a.2 == Kind::Write);
        let atomics = near.iter().any(|a| a.2 == Kind::Atomic);
        let has_atomic_rtn = atomics
            && near.iter().any(|a| {
                a.2 == Kind::Atomic && p.blocks[a.0].insts[a.1].name().contains("_rtn")
            });
        // Multiple atomics with `_rtn` OR a single `_rtn` atomic inside a cycle
        // (`fwd[k]`) can interleave out-of-order across the two 32-lane host
        // halves if left unordered.
        let atomic_rtn_race = has_atomic_rtn
            && (fwd[k] || near.iter().filter(|a| a.2 == Kind::Atomic).count() >= 2);
        let all_disjoint = !all_single_wave && writes && {
            let sites: Vec<(usize, usize)> = near.iter().map(|a| (a.0, a.1)).collect();
            wave_opt::piece_is_thread_disjoint(p, native, &sites)
        };
        // (on a cycle, and nothing but atomics in it and in what leads to it)
        if fwd[k] && (0..pieces).filter(|&x| x == k || bwd[x]).flat_map(|x| accesses[x].iter()).all(|a| a.2 == Kind::Atomic) {
            out.looped.extend(accesses[k].iter().map(|a| (a.0, a.1)));
        }
        for &(b, i, kind, _, _) in &accesses[k] {
            let ordered = if all_single_wave || all_disjoint {
                false
            } else {
                match kind {
                    Kind::Read | Kind::Atomic => writes,
                    Kind::Write => fwd[k] || near.iter().any(|a| (a.0, a.1) != (b, i)),
                }
            };
            if !ordered {
                out.unordered.insert((b, i));
                if !all_single_wave && !all_disjoint && atomics && (reads || atomic_rtn_race) {
                    out.atomic_read_race.insert((b, i));
                }
                if kind == Kind::Read && atomics && !all_t0 && !all_disjoint {
                    out.unstable.insert((b, i));
                }
            }
        }
    }
    out
}

/// there: before the exit of an all-lane block into a region with LDS accesses, and at the
/// start of an all-lane block entered from one. Accesses in all-lane blocks get their own
/// barrier as before. What that cannot order is a write and a read inside one region (blocks
/// joined without an all-lane block between them): refused.
/// shortcut: two writes in one region are taken not to hit the same dword from both halves.
fn lds_meetings(
    p: &crate::ir::Program,
    st: &Structured,
    all: &[bool],
    unordered: &HashSet<(usize, usize)>,
) -> Option<Vec<(bool, bool)>> {
    let n = st.exits.len();
    let succ = |b: usize| -> Vec<usize> {
        match st.exits[b] {
            LaneExit::Jump(t) => vec![t],
            LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
            LaneExit::End | LaneExit::Indirect => Vec::new(),
        }
    };
    // regions: blocks not every lane runs, joined by the edges between them
    let mut region: Vec<usize> = (0..n).collect();
    fn find(region: &mut [usize], mut b: usize) -> usize {
        while region[b] != b {
            region[b] = region[region[b]];
            b = region[b];
        }
        b
    }
    for b in 0..n {
        for t in succ(b) {
            if !all[b] && !all[t] {
                let (x, y) = (find(&mut region, b), find(&mut region, t));
                region[x] = y;
            }
        }
    }
    // per region: LDS reads, LDS writes
    let mut reads = vec![false; n];
    let mut writes = vec![false; n];
    for (b, block) in p.blocks.iter().enumerate().take(n) {
        if all[b] {
            continue;
        }
        let r = find(&mut region, b);
        for (k, i) in block.insts.iter().enumerate() {
            let name = i.name();
            if !matches!(i.fields, Fields::Ds { .. }) || name.starts_with("ds_swizzle") || name.contains("permute") {
                continue;
            }
            if unordered.contains(&(b, k)) {
                continue; // (no meeting: [`LdsOrder`])
            }
            if name.starts_with("ds_read") {
                reads[r] = true;
            } else {
                writes[r] = true;
            }
        }
    }
    if (0..n).any(|r| reads[r] && writes[r]) {
        return None;
    }
    let mut meet = vec![(false, false); n];
    for b in 0..n {
        for t in succ(b) {
            if all[b] && !all[t] {
                let r = find(&mut region, t);
                meet[b].1 |= reads[r] || writes[r];
            } else if !all[b] && all[t] {
                let r = find(&mut region, b);
                meet[t].0 |= reads[r] || writes[r];
            }
        }
    }
    Some(meet)
}

/// Masks held as numbers or constant lane sets in guards or lane branches: the lane tests its
/// own bit by its console lane.
fn lane_constant_masks(st: &Structured) -> bool {
    let whens = st.exits.iter().filter_map(|e| match *e {
        LaneExit::Branch { when, .. } => Some(when),
        _ => None,
    });
    let mut work: Vec<Bool> = st.guards.iter().flatten().flatten().copied().chain(whens).collect();
    // Through lane-mask joins too: an edge that brings a number or a constant lane set needs
    // the lane's own bit of it.
    // shortcut: masks only selects read (`v_cndmask_b32`, carries in) are not followed; such
    // a program still stops with "a constant lane mask" or "an opaque lane mask".
    let (mut seen, mut joins) = (HashSet::new(), HashSet::new());
    while let Some(g) = work.pop() {
        if !seen.insert(g) {
            continue;
        }
        for a in st.bools.support(g) {
            match a {
                Atom::Opaque(_) | Atom::Constant(_) => return true,
                Atom::Phi(id) if joins.insert(id) => {
                    if let Some(edges) = st.phi_masks.get(&id) {
                        work.extend(edges.iter().copied());
                    }
                }
                _ => {}
            }
        }
    }
    false
}

/// The widest wave the host GPU runs (0: not known – no host-specific forms); see
/// [`set_host_max_wave`].
static HOST_MAX_WAVE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The host GPU's `WaveLaneCountMax`: 32 lets console wave64 compute programs whose cross-lane
/// code stays inside 32-lane halves run in waves of 32 instead of being refused.
pub fn set_host_max_wave(lanes: u32) {
    HOST_MAX_WAVE.store(lanes, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    /// See [`take_needs`].
    static NEEDS: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    /// See [`with_local_waves`].
    static LOCAL_WAVES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_local_waves_any`].
    static LOCAL_ANY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_pair_meetings`].
    static PAIR_MEETINGS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// LDS dwords a host thread group has (D3D12: 32 KiB).
const HOST_LDS_DWORDS: u32 = 8192;

/// Runs `f` with the two host waves of each console wave meeting on their own
/// ([`Lower::meet`]) in console wave64 programs on 32-lane hosts whose thread group holds
/// several console waves, instead of with the whole group. Every console wave of such a group
/// takes its wave-wide branches ([`crate::structure::structure_wide`]) its own way, as the
/// console does: a group barrier inside one would wait for threads that took the other way.
/// The meeting is an LDS counter per console wave that its 64 lanes count up and wait on
/// (spinning, bounded): the host has no barrier for part of a group. Groups of whole console
/// waves only.
pub(super) fn with_pair_meetings<R>(f: impl FnOnce() -> R) -> R {
    let was = PAIR_MEETINGS.replace(true);
    let r = f();
    PAIR_MEETINGS.set(was);
    r
}

/// Polls of a meeting's counter before a host wave goes on without its partner
/// ([`Lower::meet`]): a partner that never comes (lanes cut out of a loop at
/// [`LOOP_LIMIT`]) costs wrong values, not a hung card. A poll is a few hundred
/// nanoseconds; the partner, in the same group on the same unit, is at most a memory
/// fetch behind.
const MEETING_POLLS: u32 = 1 << 12;

/// As [`with_local_waves`], with every other use of a lane mask as a number
/// and every lane read and write taken per host wave too: the program runs
/// as it would on a console of 32-lane waves, lanes numbered 0..31 or
/// 32..63 by half. Right for code that only relies on what HLSL's wave
/// operations promise; a program that takes one wave to be its whole
/// thread group gets per-half results. The last resort for programs that
/// do not translate otherwise.
pub(super) fn with_local_waves_any<R>(f: impl FnOnce() -> R) -> R {
    let was = LOCAL_ANY.replace(true);
    let r = with_local_waves(f);
    LOCAL_ANY.set(was);
    r
}

/// Runs `f` with console wave64 programs on 32-lane hosts lowered with each
/// host wave as a wave of its own ("local"): no exchange between the two
/// halves of a console wave, so no barriers and no need for every lane to
/// reach the code. What HLSL's wave operations promise holds for any
/// division of the threads into waves, and the idiom the title's compute
/// programs use them for does not care which wave a thread is in: count or
/// sum over the wave, the first lane reserves that many slots with an atomic
/// add, every lane takes the base (`WaveReadLaneFirst`) plus its prefix.
/// Each lane still gets a slot of its own; only the order differs.
/// Only that idiom's operations are lowered this way: a lane mask read as
/// a number by anything but a bit count, a first-set-bit or `v_mbcnt`, and
/// lane reads and writes outside whole-wave sections, stop the translation.
/// shortcut: where a count or sum goes is not checked. A program that uses
/// a wave-wide result as data for the whole console wave (a tile's maximum,
/// say, with one wave per thread group) gets its half's result. It is used
/// only for programs that do not translate otherwise.
pub(super) fn with_local_waves<R>(f: impl FnOnce() -> R) -> R {
    let was = LOCAL_WAVES.replace(true);
    let r = f();
    LOCAL_WAVES.set(was);
    r
}

/// `VICTORY_F16_NEAREST=1`: the results of 16-bit float operations (`v_add_f16`,
/// `v_mul_f16`, `v_cvt_f16_f32` ...) are rounded to nearest as the console rounds them
/// ([`Lower::f16_nearest`]) instead of as the host's `f32tof16` does (toward zero on NVIDIA:
/// the last place of a result that is not exact is then one lower than the console's).
/// Off by default: it is exact but untried in a game run, and adds instructions to every
/// such operation. The wave sum of 16-bit floats ([`Lower::half_sum`]) is always exact.
fn f16_nearest_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_F16_NEAREST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_F16_NEAREST").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`f16_nearest_on`], for its thread only.
    pub(super) static TEST_F16_NEAREST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// A test's choice for [`filter_3d_on`], for its thread only.
    pub(super) static TEST_FILTER_3D: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_FILTER_3D=1`: a level-0 sample of a 3D texture with an immediate
/// sampler that filters linearly and clamps (`image_sample_lz`: the colour
/// grading's 33^3 and 64^3 tables in PS_CompositeNMB) is done in the shader:
/// the eight texels around the point are read as they are (`textureLoad`)
/// and weighted by distance, instead of the card's filtered sample.
/// Off by default: an experiment. In some runs the composite's first table
/// came out unfiltered (each pixel exactly one table entry: posterized light
/// in steps of 0.44 stops, green and magenta fringes where the channels step
/// apart), with every static part right: the root signature's sampler
/// linear, the view a Texture3D of the 33^3 RGBA16F texture, its contents
/// smooth, and the card filtering such a texture in a test program. Reads
/// that bypass the sampler say whether the sampling is what fails.
fn filter_3d_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_FILTER_3D.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FILTER_3D").is_some_and(|v| v == "1"))
}

/// Whether immediate sampler words filter linearly in both directions
/// (any mip filter) without anisotropy, comparison or min/max reduction,
/// and clamp on all three axes: what [`filter_3d_on`] does by hand.
fn linear_clamp_sampler(words: &[u32]) -> bool {
    let Some(&[w0, w1, w2, w3]) = words.get(..4) else {
        return false;
    };
    let s = super::sampler::StaticSampler::from_words([w0, w1, w2, w3]);
    s.filter & !1 == 0x14 && s.address == [3, 3, 3]
}

/// Whether LDS atomics in loops go without a meeting of the host waves ([`LdsOrder::looped`];
/// `VICTORY_LDS_LOOP_ATOMICS=0`: they meet, as before 2026-11-27).
fn loop_atomics_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LDS_LOOP_ATOMICS").is_none_or(|v| v != "0"))
}

/// `VICTORY_WAVE_OWN_BITS=0`: a wave OR where not every lane runs is refused as before
/// ([`super::own_bits`]).
fn own_bits_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAVE_OWN_BITS").is_none_or(|v| v != "0"))
}

/// What the translator was told of the host, for a cache's key: the widest
/// wave, the view heap's limit, where the raw twins of its views start, and
/// what it writes for the console's own hardware.
pub fn host_settings() -> [u32; 4] {
    [host_max_wave(), super::shader::view_heap_limit(), super::shader::raw_views(), host_rdna()]
}

static HOST_RDNA: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tells the translator that the host's shaders run on AMD RDNA hardware
/// ([`super::rdna_float`]).
pub fn set_host_rdna(on: bool) {
    HOST_RDNA.store(on, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`host_rdna`], for its thread only.
    pub(super) static TEST_RDNA: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
    /// A test's choice for [`host_fast_float`], for its thread only.
    /// Defaults to `0` (strict RDNA2 semantics) in unit tests unless set.
    pub(super) static TEST_FAST_FLOAT: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// The bits of [`super::rdna`] that count on this host.
pub(super) fn host_rdna() -> u32 {
    #[cfg(test)]
    if let Some(bits) = TEST_RDNA.get() {
        return bits;
    }
    if HOST_RDNA.load(std::sync::atomic::Ordering::Relaxed) { super::rdna_float() } else { 0 }
}

/// The bits of [`super::fast_float`] active for lowering.
///
/// Under `#[cfg(test)]`, defaults to `0` so strict RDNA2 compliance tests
/// (`diff_tests`, `valu_tests`) keep exercising exact hardware semantics unless
/// a test explicitly sets [`TEST_FAST_FLOAT`].
pub(super) fn host_fast_float() -> u32 {
    #[cfg(test)]
    {
        TEST_FAST_FLOAT.get().unwrap_or(0)
    }
    #[cfg(not(test))]
    {
        super::fast_float()
    }
}

/// Whether hardware-independent float lowering simplifications (Phase K5:
/// non-zero constant `max_min`, two-constant `med3`, finite/non-zero `legacy_mul`)
/// are enabled via `VICTORY_SHADER_OPT`.
fn float_simplify() -> bool {
    #[cfg(test)]
    if TEST_RDNA.get().is_some() {
        return false;
    }
    super::shader_opt() & super::bitcode::opt::FLOAT_SIMPLIFY != 0
}

/// The refusal of a first half of an interpolation whose result is read
/// as data ([`Lower::interp`]).
pub(super) const FIRST_HALF: &str = "the first half of an interpolation";

thread_local! {
    /// Whether first halves of interpolations are evaluated as the pair
    /// they start ([`with_first_half_pairs`]).
    static FIRST_HALF_PAIRS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `translate` with first halves of interpolations evaluated as the
/// pair they start: the translation of a program refused with
/// [`FIRST_HALF`] (`VICTORY_FIRST_HALF=0`: refused again, as before).
pub(super) fn with_first_half_pairs<R>(translate: impl FnOnce() -> R) -> R {
    let before = FIRST_HALF_PAIRS.replace(true);
    let result = translate();
    FIRST_HALF_PAIRS.set(before);
    result
}

/// Whether programs with console lanes in groups of several host waves take their console
/// threads from a group counter (`ticket`). `VICTORY_THREAD_TICKET=0`: as before.
fn ticket_on() -> bool {
    std::env::var_os("VICTORY_THREAD_TICKET").is_none_or(|v| v != "0")
}

pub(super) fn host_max_wave() -> u32 {
    #[cfg(test)]
    if let Some(lanes) = TEST_HOST_WAVE.get() {
        return lanes;
    }
    HOST_MAX_WAVE.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    /// A test's host wave size, for its thread only ([`set_host_max_wave`] is the process's).
    pub(super) static TEST_HOST_WAVE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

pub(super) fn reads_mask_as_data(st: &Structured, i: &Inst) -> bool {
    // A scalar select uses the condition of the whole guest wave, even
    // when the preceding mask operation has no scalar-dword consumers.
    if matches!(i.fields, Fields::Sop { .. } | Fields::Valu(_))
        && i.read(Reg::Scc).is_some_and(|s| st.scc_some.contains_key(&s))
    {
        return true;
    }
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let ops: Vec<&Operand> = match &i.fields {
        // A mask operation (its result a mask) is no data use.
        Fields::Sop { .. }
            if i.writes
                .iter()
                .any(|&(r, w)| matches!(r, Reg::S(_)) && is_mask(w)) =>
        {
            return false;
        }
        Fields::Sop { src, .. } => src.iter().collect(),
        Fields::Valu(v)
            if !matches!(i.name(), "v_cndmask_b32") && !i.name().contains("_co_ci_") =>
        {
            v.src.iter().collect()
        }
        _ => return false,
    };
    ops.into_iter().any(|op| match *op {
        Operand::Scalar { code, .. } if code != NULL => i.read(Reg::S(code)).is_some_and(is_mask),
        _ => false,
    })
}

/// The parameters packing 16-bit rows two per dword and where each lays
/// its elements out: (first row, [(dword, register, column, columns)]).
///
/// The console gives every 16-bit element whole dwords. A parameter leads
/// with the first element of its first row, then the first element of its
/// second row. An element that shares a register behind another one (the
/// signature packs a short element into the free columns of an earlier
/// register) is NOT in that row's halves: it follows in the first
/// parameter, in row order, that has whole dwords left.
/// The title's packed pedestrian shaders show both cases: TEXCOORD7 (register 1,
/// columns 2-3, behind the two columns of TEXCOORD0) is exported in dword 3
/// of parameter 0, after TEXCOORD1's two dwords; TEXCOORD6 (register 4,
/// column 3, behind the three columns of TEXCOORD4) in dword 3 of
/// parameter 3, after TEXCOORD5 and TEXCOORD7, while the high half of
/// TEXCOORD4's second dword stays zero.
type PackedLayout = Vec<(u8, Vec<(u8, u8, u8, u8)>)>;

fn packed_layout(elements: &[SigElement], packs: &[(u8, Option<u8>)]) -> PackedLayout {
    let of_row = |r: u8| {
        let mut of: Vec<&SigElement> = elements
            .iter()
            .filter(|e| e.row == Some(u32::from(r)))
            .collect();
        of.sort_by_key(|e| e.col);
        of
    };
    let mut packs = packs.to_vec();
    packs.sort_unstable();
    packs.dedup_by_key(|p| p.0);
    // Per parameter: its first row, the dwords used, the elements.
    let mut layout: Vec<(u8, u8, Vec<(u8, u8, u8, u8)>)> = Vec::new();
    let mut behind = Vec::new();
    for &(a, b) in &packs {
        let mut placed = Vec::new();
        let mut at = 0u8;
        if !of_row(a).is_empty() {
            for r in [Some(a), b].into_iter().flatten() {
                let of = of_row(r);
                let Some((lead, more)) = of.split_first() else {
                    continue;
                };
                placed.push((at, r, lead.col, lead.cols));
                at += lead.cols.div_ceil(2);
                behind.extend(more.iter().map(|e| (r, e.col, e.cols)));
            }
        }
        layout.push((a, at, placed));
    }
    behind.sort_unstable();
    for (r, col, cols) in behind {
        let need = cols.div_ceil(2);
        if let Some(p) = layout.iter_mut().find(|p| p.1 + need <= 4) {
            p.2.push((p.1, r, col, cols));
            p.1 += need;
        }
    }
    layout.into_iter().map(|(a, _, of)| (a, of)).collect()
}

/// Where half `h` (dword h / 2, the high half when odd) of the parameter
/// whose first 16-bit row is `a` comes from: a register and column of
/// `elements`, none for padding ([`packed_layout`]; `packs` lists every
/// parameter packing two 16-bit rows per dword).
fn packed_half(
    elements: &[SigElement],
    packs: &[(u8, Option<u8>)],
    a: u8,
    h: u8,
) -> Option<(u8, u8)> {
    let layout = packed_layout(elements, packs);
    let (_, of) = layout.iter().find(|p| p.0 == a)?;
    of.iter().find_map(|&(dword, row, col, cols)| {
        let k = h.checked_sub(2 * dword)?;
        (k < cols).then_some((row, col + k))
    })
}

/// The pixel inputs packing two 16-bit rows per dword, as (first row,
/// second row) ([`packed_layout`]).
fn input_packs(io: &StageIo, inputs: &[SigElement]) -> Vec<(u8, Option<u8>)> {
    let StageIo::Ps {
        inputs: entries, ..
    } = io
    else {
        return Vec::new();
    };
    let partners = half_input_partners(io, inputs);
    entries
        .iter()
        .filter(|i| i.fp16 && i.pack2)
        .map(|i| {
            let b = if i.row2 != i.row {
                Some(i.row2)
            } else {
                partners.get(&i.row).copied()
            };
            (i.row, b)
        })
        .collect()
}

/// Vertex or mesh outputs of 16-bit values (see [`Lower::half_outputs`]):
/// a packed row's partner is the next 16-bit row of the signature that no
/// output entry names, taken in row order.
fn half_outputs(io: &StageIo, outputs: &[SigElement]) -> HashMap<u8, (bool, Option<u8>)> {
    let entries = match io {
        StageIo::Vs { outputs, .. } => outputs,
        StageIo::Ms(ms) => &ms.outputs,
        _ => return HashMap::new(),
    };
    let per_vertex = || entries.iter().filter(|o| o.param & 0x80 == 0);
    let mut free: Vec<u8> = outputs
        .iter()
        .filter(|e| e.half && e.kind == 0)
        .filter_map(|e| u8::try_from(e.row?).ok())
        .filter(|&r| !per_vertex().any(|o| o.row == r))
        .collect();
    free.sort_unstable();
    free.dedup();
    let mut halves: Vec<_> = per_vertex().filter(|o| o.fp16).collect();
    halves.sort_by_key(|o| o.row);
    halves
        .into_iter()
        .map(|o| {
            let b = o
                .pack2
                .then(|| free.iter().position(|&r| r > o.row))
                .flatten();
            (o.row, (o.pack2, b.map(|i| free.remove(i))))
        })
        .collect()
}

/// Pixel inputs packing two 16-bit rows per dword whose second row the
/// metadata leaves out (`row2` = `row`): as for outputs
/// ([`half_outputs`]), the next 16-bit row of the signature that no input
/// entry names, taken in row order (rows the metadata does give are taken
/// first).
fn half_input_partners(io: &StageIo, inputs: &[SigElement]) -> HashMap<u8, u8> {
    let StageIo::Ps {
        inputs: entries, ..
    } = io
    else {
        return HashMap::new();
    };
    let packed = || entries.iter().filter(|i| i.fp16 && i.pack2);
    let mut free: Vec<u8> = inputs
        .iter()
        .filter(|e| e.half && e.kind == 0)
        .filter_map(|e| u8::try_from(e.row?).ok())
        .filter(|&r| !entries.iter().any(|i| i.row == r))
        .filter(|&r| !packed().any(|i| i.row2 != i.row && i.row2 == r))
        .collect();
    free.sort_unstable();
    free.dedup();
    let mut missing: Vec<_> = packed().filter(|i| i.row2 == i.row).collect();
    missing.sort_by_key(|i| i.row);
    let mut partners = HashMap::new();
    for i in missing {
        if let Some(k) = free.iter().position(|&r| r > i.row) {
            partners.insert(i.row, free.remove(k));
        }
    }
    partners
}

fn unsupported(offset: usize, what: Why) -> Stop {
    Stop::Fail(ShaderError::Unsupported { offset, what })
}

impl<'a> Lower<'a> {
    fn new(x: &'a Parts<'a>, bad: &'a HashMap<Value, Why>) -> Self {
        let p = x.p;
        let mut phi_at = HashMap::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, phi) in block.phis.iter().enumerate() {
                phi_at.insert(phi.value, (b, i));
            }
        }
        let mut s = Shader::new(x.native.stage == HwStage::Ps);
        s.inputs = x.inputs.clone();
        s.outputs = x.outputs.clone();
        // The console's early depth test, where it asks for one and the
        // switch is on (`VICTORY_EARLY_DEPTH`).
        if let StageIo::Ps { db_shader_control, .. } = &x.native.io
            && super::early_depth_of(*db_shader_control, &s.outputs, super::early_depth())
                == super::EarlyDepth::Given
        {
            s.flags |= flags::EARLY_DEPTH_STENCIL;
        }
        let insts = || p.blocks.iter().flat_map(|b| &b.insts);
        let writes_uavs = insts().any(|i| {
            matches!(i.fields, Fields::Image { .. } | Fields::Buffer { .. })
                && (i.name().contains("store") || i.name().contains("atomic"))
        });
        let mut console_lanes = false;
        // LDS accesses get a group barrier each (a console wave split in two host waves)
        let mut split_lds = false;
        // with `split_lds`, LDS accesses in lane branches: the blocks every lane runs, and
        // where the host waves meet around those branches (`lds_meetings`)
        let mut lds_meet: Option<(Vec<bool>, Vec<(bool, bool)>)> = None;
        // a console wave64 program in two host waves of 32 (`exchange`)
        let mut exchange: Option<(u32, bool, Vec<bool>)> = None;
        let mut exchange_stride: u32 = 2;
        // a console wave64 program in host waves of 32: the LDS dword of `wave_base`'s counter
        let mut halves: Option<u32> = None;
        let mut local_native32 = false;
        // console lanes in a group of several host waves: the LDS dword of `wave_base`'s counter
        let mut ticket: Option<u32> = None;
        // its host waves meet per console wave (`with_pair_meetings`): the first counter's dword
        let mut pairs: Option<u32> = None;
        let mut pair_waves = 0;
        // (and only around the LDS accesses whose order counts)
        let lds_order = {
            let local_waves = LOCAL_WAVES.get();
            let need_unordered =
                PAIR_MEETINGS.get() || local_waves || (x.native.wave64 && host_max_wave() == 32);
            let mut all = if need_unordered || loop_atomics_on() {
                lds_order(p, x.st, x.native)
            } else {
                LdsOrder::default()
            };
            // Only `LOCAL_WAVES` runs each 32-lane host wave independently.
            // Both single-wave Wave64→Wave32 AND multi-wave `PAIR_MEETINGS`
            // split each 64-lane console wave across two 32-lane host waves,
            // so atomic+read and multi/looped `_rtn` atomic pieces MUST keep
            // `self.meet()` barriers.
            if !local_waves {
                for site in &all.atomic_read_race {
                    all.unordered.remove(site);
                    all.unstable.remove(site);
                }
            }
            let looped = if loop_atomics_on() { all.looped } else { HashSet::new() };
            if need_unordered {
                LdsOrder {
                    looped,
                    unordered: all.unordered,
                    unstable: all.unstable,
                    atomic_read_race: all.atomic_read_race,
                }
            } else {
                LdsOrder { looped, ..LdsOrder::default() }
            }
        };
        if let StageIo::Cs(cs) = x.native.io {
            s.threads = Some(cs.threads);
            s.lds_dwords = cs.lds_bytes() / 4;
            s.title_lds_dwords = s.lds_dwords;
            // Code reading other lanes needs the console's wave size and
            // lane order; so do lane masks read as numbers, and LDS shared
            // within one wave, where the console compiler leaves out barriers.
            console_lanes = insts().any(|i| {
                let n = i.name();
                n.starts_with("ds_swizzle")
                    || n.contains("permute")
                    || n.starts_with("v_permlane")
                    || n.starts_with("v_mbcnt")
                    || matches!(n, "v_readlane_b32" | "v_writelane_b32")
                    || matches!(&i.fields, Fields::Valu(v) if v.dpp.is_some())
                    || reads_mask_as_data(x.st, i)
            }) || lane_constant_masks(x.st)
                // (a branch the wave takes together asks the wave)
                || !x.st.wide.is_empty();
            let mut wave = if x.native.wave64 { 64 } else { 32 };
            let group = cs.threads.iter().product::<u32>();
            let one_wave = group <= wave;
            // A host whose waves are at most 32 lanes (NVIDIA) refuses `WaveSize(64)`. A console
            // wave64 program whose cross-lane code stays inside 32-lane halves – DPP rows,
            // `ds_swizzle`, `v_permlane16` / `v_permlanex16`, which the ISA confines there – runs
            // exactly in waves of 32: the thread relabelling makes each host wave one half of a
            // console wave (lanes 32k..32k+31). Not when it crosses halves (`v_mbcnt`,
            // `v_readlane`, `v_writelane`, `ds_(b)permute`, masks as numbers or lane-constant
            // masks), nor when LDS may be shared within the console wave without barriers (a
            // group over 32 threads with LDS): those still need 64-lane waves.
            if wave == 64 && host_max_wave() == 32 && (console_lanes || one_wave && s.lds_dwords > 0) {
                let crosses = insts().any(|i| {
                    let n = i.name();
                    n.starts_with("v_mbcnt")
                        || matches!(n, "v_readlane_b32" | "v_writelane_b32")
                        || n.starts_with("ds_permute")
                        || n.starts_with("ds_bpermute")
                        || reads_mask_as_data(x.st, i)
                }) || lane_constant_masks(x.st)
                    || !x.st.wide.is_empty();
                if !crosses && (s.lds_dwords == 0 || group <= 32) {
                    wave = 32;
                } else {
                    // (Groups of several console waves too: each console wave is two host
                    // waves, which exchange through their own pair of dwords.)
                    // LDS the console shares within its one wave without barriers: split into
                    // two waves of 32, a group barrier before every LDS access keeps their order
                    // – where every thread of the group gets there (no lane branch around it,
                    // no guard), else a barrier would hang the group
                    // (with console waves meeting on their own, only the accesses whose order
                    // counts: [`LdsOrder`])
                    let lds = |b: usize, k: usize, i: &Inst| {
                        matches!(i.fields, Fields::Ds { .. })
                            && !(i.name().starts_with("ds_swizzle") || i.name().contains("permute"))
                            && !lds_order.unordered.contains(&(b, k))
                    };
                    if let Some(all) = all_lane_blocks(p, x.st) {
                        let ok = p.blocks.iter().enumerate().all(|(b, blk)| {
                            blk.insts.iter().enumerate().all(|(k, inst)| {
                                !lds(b, k, inst) || all.get(b).copied().unwrap_or(false)
                            })
                        });
                        let mut lds_ok = !(s.lds_dwords > 0 && group > 32) || ok;
                        if !lds_ok && let Some(meet) = lds_meetings(p, x.st, &all, &lds_order.unordered) {
                            lds_meet = Some((all.clone(), meet));
                            lds_ok = true;
                        }
                        if !lds_ok {
                            // (the blocks whose LDS accesses not every lane runs: with the
                            // branches around them taken wave-wide they get their barriers)
                            for (b, blk) in p.blocks.iter().enumerate() {
                                if !all.get(b).copied().unwrap_or(false)
                                    && blk.insts.iter().enumerate().any(|(k, inst)| lds(b, k, inst))
                                {
                                    need(b);
                                }
                            }
                        }
                        if lds_ok {
                            wave = 32;
                            split_lds = s.lds_dwords > 0 && group > 32;
                            if crosses {
                                // lanes 32..63 are the other host wave: masks, lane reads and lane
                                // numbers go through exchange dwords past the program's LDS
                                // (local waves run each host wave on its own and never touch them).
                                // Reserve 4 dwords per console wave (2-word paired exchange, Opt W2)
                                // when it fits within D3D12's 32 KiB (8,192 dword) TGSM limit.
                                exchange = Some((s.lds_dwords, group <= 32, all));
                                if !LOCAL_WAVES.get() {
                                    let waves = group.div_ceil(64);
                                    let need_pairs = PAIR_MEETINGS.get() && group > 64 && group % 64 == 0;
                                    let pair_extra = if need_pairs { 9 * (group / 64) } else { 0 };
                                    if !need_pairs && s.lds_dwords + 4 * waves + 1 + pair_extra <= 8192 {
                                        exchange_stride = 4;
                                    }
                                    s.lds_dwords += exchange_stride * waves;
                                }
                            }
                        }
                    }
                }
                // `VICTORY_WAVE_WHY=1`: why a program keeps 64-lane waves (one line per reason)
                if wave == 64 && std::env::var_os("VICTORY_WAVE_WHY").is_some() {
                    let mut why: Vec<&str> = Vec::new();
                    for i in insts() {
                        let n = i.name();
                        let r = if n.starts_with("v_mbcnt") {
                            "v_mbcnt"
                        } else if n == "v_readlane_b32" {
                            "v_readlane"
                        } else if n == "v_writelane_b32" {
                            "v_writelane"
                        } else if n.starts_with("ds_permute") || n.starts_with("ds_bpermute") {
                            "ds_(b)permute"
                        } else if reads_mask_as_data(x.st, i) {
                            "mask as data"
                        } else {
                            continue;
                        };
                        if !why.contains(&r) {
                            why.push(r);
                        }
                    }
                    if lane_constant_masks(x.st) {
                        why.push("lane-constant mask");
                    }
                    if s.lds_dwords > 0 && group > 32 {
                        why.push("LDS in a group over 32");
                        match all_lane_blocks(p, x.st) {
                            None => why.push("an indirect exit"),
                            Some(all) if lds_meetings(p, x.st, &all, &lds_order.unordered).is_none() => {
                                why.push("an LDS read and write in one lane-branch region")
                            }
                            Some(_) => {}
                        }
                    }
                    why.sort_unstable();
                    eprintln!("WAVE64-WHY group={group} lds={} [{}]", s.lds_dwords > 0, why.join(", "));
                }
            }
            if wave == 32 && x.native.wave64 {
                // In proven exact `LOCAL_WAVES` mode (`!LOCAL_ANY`) with zero title LDS,
                // no layout-sensitive intra-wave ops, and `v_mbcnt(-1)` only feeding
                // first-lane comparisons, each 32-lane host warp is completely independent:
                // skip `halves` (`wave_base()` LDS counter + barrier) and lower directly to
                // hardware `ThreadIdInGroup` + 32-bit native wave intrinsics.
                let has_layout_op = insts().any(|i| {
                    let n = i.name();
                    n.starts_with("ds_swizzle")
                        || n.contains("permute")
                        || n.starts_with("v_permlane")
                        || matches!(n, "v_readlane_b32" | "v_writelane_b32")
                        || matches!(&i.fields, Fields::Valu(v) if v.dpp.is_some())
                });
                let mbcnt_ok = mbcnt_lane_only_for_first(p);
                let lcm = lane_constant_masks(x.st);
                let console_wide = x.st.wide.iter().any(|b| !x.st.host_wide.contains(b));
                local_native32 = LOCAL_WAVES.get()
                    && !LOCAL_ANY.get()
                    && exchange.is_some()
                    && s.title_lds_dwords == 0
                    && !split_lds
                    && !has_layout_op
                    && !lcm
                    && !console_wide
                    && mbcnt_ok;
                if LOCAL_WAVES.get() && std::env::var_os("VICTORY_WAVE_WHY").is_some() {
                    eprintln!(
                        "WAVE64-LOCAL-NATIVE32 active={local_native32} any={} exch={} lds={} split={} layout={} lcm={} cwide={console_wide} hwide={} mbcnt_ok={mbcnt_ok}",
                        LOCAL_ANY.get(),
                        exchange.is_some(),
                        s.title_lds_dwords,
                        split_lds,
                        has_layout_op,
                        lcm,
                        x.st.host_wide.len(),
                    );
                }
                // console threads go to host waves in the order the waves take them (`wave_base`);
                // in local-wave mode for a 1-D group with a full 32 KiB LDS (8,192 dwords) no
                // exchange happens and host waves already hold 32-aligned runs of flat ids, so
                // skip `halves` to stay within D3D12's 32 KiB TGSM limit (`console_thread`
                // falls back to `waveReadLaneFirst(flat) & !31 + lane`).
                let one_dim = cs.threads[1] == 1 && cs.threads[2] == 1;
                if !local_native32 && !(LOCAL_WAVES.get() && one_dim && s.lds_dwords >= 8192) {
                    halves = Some(s.lds_dwords);
                    s.lds_dwords += 1;
                }
                if PAIR_MEETINGS.get() && group > 64 && group % 64 == 0 && (split_lds || exchange.is_some()) {
                    // a counter per console wave, then two exchange buffers of four dwords each
                    pairs = Some(s.lds_dwords);
                    pair_waves = group / 64;
                    s.lds_dwords += 9 * pair_waves;
                }
            } else if console_lanes && group > wave && ticket_on() {
                // the flat id rounded down is not a host wave's base on every host (#1243)
                ticket = Some(s.lds_dwords);
                s.lds_dwords += 1;
            }
            if console_lanes || one_wave && s.lds_dwords > 0 {
                s.wave_size = Some(wave);
            }
        }
        // The title's barriers a thread of the group may never reach, which
        // leaves the others waiting on the host: those in blocks some lanes
        // do not run, and all of them in a program with a loop closed by a
        // plain jump (a lane still in it at the iteration limit leaves the
        // program there, `abort_block`).
        let fence_only: HashSet<usize> = if insts().any(|i| i.name() == "s_barrier") {
            let order = crate::ir::reverse_postorder(&p.blocks);
            let mut place = vec![usize::MAX; p.blocks.len()];
            for (n, &b) in order.iter().enumerate() {
                place[b] = n;
            }
            let back = |from: usize, to: usize| {
                let at = |b: usize| place.get(b).copied().unwrap_or(usize::MAX);
                at(from) != usize::MAX && at(to) <= at(from)
            };
            let cut_short = x
                .st
                .exits
                .iter()
                .enumerate()
                .any(|(b, e)| matches!(*e, LaneExit::Jump(t) if back(b, t)));
            // (with console waves meeting on their own, a branch one takes wave-wide may be
            // taken another way by the others)
            let all = all_lane_blocks_of(p, x.st, pairs.is_some());
            (0..p.blocks.len())
                .filter(|&b| p.blocks[b].insts.iter().any(|i| i.name() == "s_barrier"))
                .filter(|&b| {
                    cut_short
                        || all
                            .as_ref()
                            .is_none_or(|all| !all.get(b).copied().unwrap_or(false))
                })
                .collect()
        } else {
            HashSet::new()
        };
        let mut no_barrier = HashSet::new();
        if let StageIo::Ms(ms) = &x.native.io {
            s.prims = x.prims.clone();
            s.threads = Some([ms.threads, 1, 1]);
            s.lds_dwords = ms.lds_bytes.div_ceil(4);
            s.title_lds_dwords = s.lds_dwords;
            s.mesh = Some(super::shader::Mesh {
                max_vertices: ms.max_vertices,
                max_primitives: ms.max_primitives,
                topology: ms.topology,
            });
            // Barriers order the lanes' LDS accesses; the console's
            // allocation request needs them too, but the host does not. One
            // lane sends that request, and what it dominates (the path for
            // counts out of range) runs in that lane alone, so its barrier
            // would hang the host.
            let order = crate::ir::reverse_postorder(&p.blocks);
            let mut index = vec![usize::MAX; p.blocks.len()];
            for (n, &b) in order.iter().enumerate() {
                index[b] = n;
            }
            let idom = crate::ir::idoms(&p.blocks, &order, &index);
            let alloc: Vec<usize> = (0..p.blocks.len())
                .filter(|&b| {
                    p.blocks[b].insts.iter().any(|i| {
                        i.name() == "s_sendmsg"
                            && matches!(i.fields, Fields::Sopp { imm } if imm & 0xF == GS_ALLOC_REQ)
                    })
                })
                .collect();
            for &b in &order {
                let mut d = b;
                let dominated = loop {
                    if alloc.contains(&d) {
                        break true;
                    }
                    if idom[d] == d || idom[d] == usize::MAX {
                        break false;
                    }
                    d = idom[d];
                };
                if ms.lds_bytes == 0 || dominated {
                    no_barrier.insert(b);
                }
            }
        }
        Lower {
            s,
            x,
            bad,
            lane_fail: HashMap::new(),
            vals: HashMap::new(),
            floats: HashMap::new(),
            block: vec![None; p.blocks.len()],
            cur: 0,
            bools: HashMap::new(),
            lane_bits: HashMap::new(),
            phi_at,
            mask_phis: HashMap::new(),
            pending_masks: Vec::new(),
            data_phis: Vec::new(),
            read_phis: HashSet::new(),
            stale: HashSet::new(),
            coherent: HashSet::new(),
            root_copy: None,
            page_there: None,
            ordered: if x.native.stage == HwStage::Ps {
                ordered_section(p)
            } else {
                HashSet::new()
            },
            params: x.res.params.iter().map(|&(v, p, d)| (v, (p, d))).collect(),
            user_data: None,
            user_reads: BTreeMap::new(),
            samplers: Vec::new(),
            descriptors: x
                .res
                .descriptors
                .iter()
                .map(|d| ((d.site, d.role == Role::Sampler), &d.source))
                .collect(),
            scalar: x.res.scalar.iter().copied().collect(),
            exports: x.io.exports.iter().map(|e| (e.site, e)).collect(),
            interps: {
                let mut m: HashMap<Site, &Interp> = x.io.interps.iter().map(|(s, i)| (*s, i)).collect();
                // A first half whose result is also read as data (an f16 second half keeps
                // the other half of its dst, PS_DeferredTextured): evaluated as the pair it
                // starts. Approximate for those other bits (P0 + i P10 on the console); a
                // first half only the second half reads is gone before lowering.
                // Only in the second translation of a program the first
                // one refused for it ([`with_first_half_pairs`]).
                if FIRST_HALF_PAIRS.get() && std::env::var_os("VICTORY_FIRST_HALF").is_none_or(|v| v != "0") {
                    for (_, i) in &x.io.interps {
                        if let Interp::Interpolated { first, .. } = i {
                            for s in first {
                                m.entry(*s).or_insert(i);
                            }
                        }
                    }
                }
                m
            },
            handles: HashMap::new(),
            vcbv_cache: HashMap::new(),
            strides: HashMap::new(),
            tag_bases: HashMap::new(),
            root_tag_bases: HashMap::new(),
            pending_tags: Vec::new(),
            leader_defer_to: HashMap::new(),
            deferred_leader_tags: HashMap::new(),
            idom: vec![usize::MAX; p.blocks.len()],
            local_ballots: HashMap::new(),
            write_tag: super::write_tag_emit(),
            edges: HashMap::new(),
            exported: vec![false; p.blocks.len()],
            rpo: vec![usize::MAX; p.blocks.len()],
            tail: vec![None; p.blocks.len()],
            writes_uavs,
            src0: None,
            console_lanes,
            split_lds,
            lds_meet,
            local: exchange.is_some() && LOCAL_WAVES.get(),
            local_ok: false,
            local_any: LOCAL_ANY.get(),
            local_native32,
            uniform: match &exchange {
                Some((_, false, all)) if !LOCAL_WAVES.get() => {
                    let mut u = lane_uniform(
                        p,
                        x.st,
                        all,
                        split_lds && super::group_sync() != 0,
                        &lds_order.unstable,
                    );
                    if let Some(all_group) = all_lane_blocks_of(p, x.st, true) {
                        u.extend(wave_opt::group_uniform_values(p, x.st, &all_group));
                    }
                    u
                }
                _ => HashSet::new(),
            },
            own_bits: match &exchange {
                Some((_, false, _)) if !LOCAL_WAVES.get() && own_bits_on() => {
                    super::own_bits::find(p, x.st, std::env::var_os("VICTORY_WAVE_WHY").is_some())
                }
                _ => Default::default(),
            },
            spills: match &exchange {
                Some((_, false, all)) if !LOCAL_WAVES.get() => {
                    wave_opt::compute_writelane_spills(p, x.st, all)
                }
                _ => Default::default(),
            },
            lane_range: wave_opt::LaneRange::analyze(p, x.native),
            exchange_stride,
            exchange,
            clane: None,
            pair: None,
            halves,
            ticket,
            wave_base: None,
            wave_rank: None,
            pairs,
            meeting: None,
            lds_unordered: lds_order.unordered.clone(),
            lds_looped: lds_order.looped.clone(),
            pair_waves,
            pair_base: None,
            flat: None,
            no_barrier,
            fence_only,
            half_outputs: half_outputs(&x.native.io, &x.outputs),
            mask_data: match x.native.stage {
                HwStage::Cs => MaskData::Console,
                HwStage::Ps | HwStage::Vs => MaskData::Host,
                _ => MaskData::None,
            },
            mask_ok: false,
            ballots: HashMap::new(),
            balloting: HashSet::new(),
            def_block: p
                .blocks
                .iter()
                .enumerate()
                .flat_map(|(b, block)| {
                    block
                        .insts
                        .iter()
                        .flat_map(move |i| i.writes.iter().map(move |w| (w.1, b)))
                        .chain(block.phis.iter().map(move |phi| (phi.value, b)))
                })
                .collect(),
            cur_ir: 0,
            sections: HashMap::new(),
            section_out: HashSet::new(),
            code_table: None,
            counters: HashMap::new(),
            abort: None,
        }
    }

    /// The dword of the program's code at byte `byte` (a constant table
    /// the compiler appends to the code), as an internal constant array.
    // shortcut: an index outside the table reads its last dword (the
    // console would read whatever memory follows the code).
    fn code_dword(&mut self, byte: V) -> Result<V, Why> {
        let (g, base, len) = match self.code_table {
            Some(t) => t,
            None => {
                let first = self
                    .x
                    .res
                    .scalar
                    .iter()
                    .map(|s| s.1)
                    .chain(self.x.res.descriptors.iter().flat_map(|d| {
                        d.source.leaves().into_iter().filter_map(|l| match l {
                            Source::Built { address, .. } => Some(*address),
                            _ => None,
                        })
                    }))
                    .filter(|a| a.param == CODE)
                    .map(|a| a.offset & !3)
                    .min()
                    .ok_or("a code table")?;
                let code = &self.x.native.code;
                let words: Vec<u32> = code
                    .get(first as usize..)
                    .ok_or("a code table past the code")?
                    .chunks(4)
                    .map(|c| {
                        let mut w = [0u8; 4];
                        w[..c.len()].copy_from_slice(c);
                        u32::from_le_bytes(w)
                    })
                    .collect();
                if words.is_empty() {
                    return Err("a code table past the code");
                }
                let elems: Vec<V> = words.iter().map(|&w| self.s.m.i32(w)).collect();
                let arr = self.s.m.array(words.len() as u32, self.s.t.i32);
                let init = self.s.m.aggregate(arr, &elems);
                let g = self.s.m.constant_global("code", init);
                let t = (g, first, words.len() as u32);
                self.code_table = Some(t);
                t
            }
        };
        let c = self.cur;
        let k = self.s.m.i32(base);
        let rel = self.s.m.bin(c, Bin::Sub, byte, k);
        let two = self.s.m.i32(2);
        let index = self.s.m.bin(c, Bin::LShr, rel, two);
        let last = self.s.m.i32(len - 1);
        let over = self.s.m.cmp(c, pred::IUGT, index, last);
        let index = self.s.m.select(c, over, last, index);
        let at = self.s.m.element(c, g, index);
        Ok(self.s.m.load(c, at))
    }

    /// A global memory load (`global_load_*`): from the program's constant
    /// table, or from a root SRV at the address the title sets.
    fn flat(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Flat { dst, .. } = &inst.fields else {
            unreachable!()
        };
        self.root_copy = None;
        let name = inst.name();
        if self.scalar.get(&(b, i)).is_some_and(|a| a.param == MEMORY) {
            return self.memory_flat(inst, b, i);
        }
        let rest = name
            .strip_prefix("global_load_")
            .ok_or("a global memory write")?;
        let (n, sub) = match rest {
            "dword" => (1, None),
            "dwordx2" => (2, None),
            "dwordx3" => (3, None),
            "dwordx4" => (4, None),
            "ubyte" => (1, Some((8, false))),
            "sbyte" => (1, Some((8, true))),
            "ushort" => (1, Some((16, false))),
            "sshort" => (1, Some((16, true))),
            _ => return Err(name),
        };
        let a = *self
            .scalar
            .get(&(b, i))
            .ok_or("an untracked global address")?;
        let guard = self.guard(b, i)?;
        let Some(Operand::Vector { reg, .. }) = *dst else {
            return Err("a global load result");
        };
        let c = self.cur;
        let mut off = self.s.m.i32(a.offset);
        if let Some(d) = a.dynamic {
            let d = self.i32_of(d)?;
            off = self.s.m.bin(c, Bin::Add, off, d);
        }
        let h = if a.param == CODE {
            None
        } else {
            let src = Source::Built {
                address: a,
                bits: 0,
                words: [0, 0],
            };
            if let Some(bias) = self.root_bias(a.param) {
                off = self.s.m.bin(c, Bin::Add, off, bias);
            }
            match self.root_memory(&src, off, guard, false) {
                Some((h, byte)) => {
                    off = byte;
                    Some(h)
                }
                None => Some(self.handle((b, i), &src, false, (11, 0))?),
            }
        };
        let c = self.cur;
        let dword = |l: &mut Self, byte: V| -> Result<V, Why> {
            match h {
                None => l.code_dword(byte),
                Some(h) => {
                    let c = l.cur;
                    let (u, mask, al) = (l.s.m.undef(l.s.t.i32), l.s.m.i8(1), l.s.m.i32(4));
                    let r = l.s.op(
                        c,
                        "rawBufferLoad.f32",
                        Attr::ReadOnly,
                        l.s.t.res_ret,
                        139,
                        &[h, byte, u, mask, al],
                    );
                    let x = l.s.m.extract(c, r, 0);
                    Ok(l.as_int(x))
                }
            }
        };
        for k in 0..n {
            let x = match sub {
                None => {
                    let four = self.s.m.i32(4 * k);
                    let at = self.s.m.bin(c, Bin::Add, off, four);
                    dword(self, at)?
                }
                Some((width, signed)) => {
                    // shortcut: the field is taken not to cross a dword.
                    let (not3, three) = (self.s.m.i32(!3), self.s.m.i32(3));
                    let at = self.s.m.bin(c, Bin::And, off, not3);
                    let w = dword(self, at)?;
                    let byte = self.s.m.bin(c, Bin::And, off, three);
                    let sh = self.s.m.bin(c, Bin::Shl, byte, three);
                    let x = self.s.m.bin(c, Bin::LShr, w, sh);
                    let left = self.s.m.i32(32 - width);
                    let x = self.s.m.bin(c, Bin::Shl, x, left);
                    self.s
                        .m
                        .bin(c, if signed { Bin::AShr } else { Bin::LShr }, x, left)
                }
            };
            self.write(inst, Reg::V(reg + k as u8), x, guard);
        }
        Ok(())
    }

    /// Finds the whole-wave sections and the values they leave.
    fn find_sections(&mut self) {
        let p = self.x.p;
        let mut inside: HashMap<Value, (usize, usize, usize)> = HashMap::new();
        for b in 0..p.blocks.len() {
            let found = super::wave::sections(p, b);
            for (&start, sec) in &found {
                for i in start + 1..sec.end {
                    for &(_, w) in &p.blocks[b].insts[i].writes {
                        inside.insert(w, (b, start, sec.end));
                    }
                }
            }
            if !found.is_empty() {
                self.sections.insert(b, found);
            }
        }
        if inside.is_empty() {
            return;
        }
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                self.section_out
                    .extend(phi.args.iter().filter(|a| inside.contains_key(a)));
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, r) in &inst.reads {
                    if let Some(&(sb, start, end)) = inside.get(&r)
                        && !(sb == b && i > start && i < end)
                    {
                        self.section_out.insert(r);
                    }
                }
            }
        }
    }

    /// An instruction inside a whole-wave section: the values that leave
    /// the section are made from what the simulation found them to be.
    fn section_inst(&mut self, b: usize, i: usize, start: usize) {
        const UNKNOWN: Why = "a whole-wave section step the simulation does not follow";
        let inst = &self.x.p.blocks[b].insts[i];
        for &(_, w) in &inst.writes {
            let val = if self.section_out.contains(&w) {
                let shape = self.sections[&b][&start].shapes.get(&w).copied();
                let own = self.own_bits.totals.contains(&w);
                match shape.ok_or(UNKNOWN).and_then(|sh| self.shape(sh, own)) {
                    Ok(x) => Val::I32(x),
                    Err(why) => Val::Missing(why),
                }
            } else {
                Val::Missing(UNKNOWN)
            };
            self.vals.insert(w, val);
        }
    }

    /// A value a whole-wave section leaves, as DXIL wave operations over the
    /// host's active lanes: the console's result with console lanes; on
    /// another wave size, what the HLSL wave operation the console compiler
    /// expanded gives on that wave.
    ///
    /// `own`: a wave OR that only steers a loop over each lane's own bits
    /// ([`super::own_bits`]); where two host waves cannot exchange their halves' ORs it is
    /// this host wave's.
    fn shape(&mut self, shape: super::wave::Shape, own: bool) -> Result<V, Why> {
        use super::wave::{Op, Shape};
        let (op, src, mask, ident, prefix) = match shape {
            Shape::K(k) => return Ok(self.s.m.i32(k)),
            Shape::Value(v) => return self.i32_of(v),
            Shape::Active(op, src, mask, ident) => (op, src, mask, ident, None),
            Shape::ActiveF64(lo, hi, mask, high) => {
                return self.active_f64_sum(lo, hi, mask, high);
            }
            Shape::Masked(src, mask, ident) => {
                let c = self.cur;
                let &m = self
                    .x
                    .st
                    .masks
                    .get(&mask)
                    .ok_or("a wave reduction's untracked mask")?;
                let on = self.boolean(m, c)?;
                let x = self.i32_of(src)?;
                let id = self.s.m.i32(ident);
                return Ok(self.s.m.select(c, on, x, id));
            }
            Shape::Prefix(op, src, mask, ident, inclusive) => {
                (op, src, mask, ident, Some(inclusive))
            }
        };
        // Mesh: no host wave size can be declared, so a reduction is over this host wave
        // only. A minimum or maximum is taken that way: the compiler's "next distinct
        // value" loop (the wave's minimum, then the lanes that hold it) serves every
        // lane however the lanes are divided into waves. A sum, a bit reduction or a
        // prefix would be of part of a console wave: still refused.
        if self.mask_data == MaskData::None
            && (prefix.is_some()
                || !matches!(
                    op,
                    Op::MinU | Op::MaxU | Op::MinI | Op::MaxI | Op::MinF | Op::MaxF
                ))
        {
            return Err("a wave reduction in a mesh shader");
        }
        let c = self.cur;
        let &m = self
            .x
            .st
            .masks
            .get(&mask)
            .ok_or("a wave reduction's untracked mask")?;
        let on = self.boolean(m, c)?;
        let x = self.i32_of(src)?;
        let id = self.s.m.i32(ident);
        let x = self.s.m.select(c, on, x, id);
        self.s.flags |= flags::WAVE_OPS;
        if op == Op::AddH {
            return match prefix {
                Some(_) => Err("a wave prefix of an operation other than a sum"),
                None => self.half_sum(x),
            };
        }
        let float = matches!(op, Op::AddF | Op::MinF | Op::MaxF);
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let arg = if float { self.as_float(x) } else { x };
        let ty = if float { f32t } else { i32t };
        let sfx = if float { "f32" } else { "i32" };
        let r = match (op, prefix) {
            (Op::AddU | Op::AddF, Some(inclusive)) => {
                let (k0, k1) = (self.s.m.i8(0), self.s.m.i8(1));
                let r = self.s.op(
                    c,
                    &format!("wavePrefixOp.{sfx}"),
                    Attr::NoUnwind,
                    ty,
                    121,
                    &[arg, k0, k1],
                );
                if inclusive {
                    self.s.m.bin(c, Bin::Add, r, arg)
                } else {
                    r
                }
            }
            (_, Some(_)) => return Err("a wave prefix of an operation other than a sum"),
            (Op::Or | Op::And | Op::Xor, None) => {
                let k = self.s.m.i8(match op {
                    Op::And => 0,
                    Op::Or => 1,
                    _ => 2,
                });
                self.s
                    .op(c, "waveActiveBit.i32", Attr::NoUnwind, i32t, 120, &[arg, k])
            }
            (_, None) => {
                let (code, unsigned) = match op {
                    Op::AddU => (0, 1),
                    Op::AddF => (0, 0),
                    Op::MinU => (2, 1),
                    Op::MaxU => (3, 1),
                    Op::MinI | Op::MinF => (2, 0),
                    _ => (3, 0),
                };
                let (k, u) = (self.s.m.i8(code), self.s.m.i8(unsigned));
                self.s.op(
                    c,
                    &format!("waveActiveOp.{sfx}"),
                    Attr::NoUnwind,
                    ty,
                    119,
                    &[arg, k, u],
                )
            }
        };
        // two host waves of 32 hold the console's 64 lanes: their results combine
        let r = if self.local || self.exchange.as_ref().is_some_and(|e| e.1) {
            // this host wave's own result (and prefix): each wave on its own, or a group of
            // 32 threads or fewer, which one host wave holds whole (combining with the 0 a
            // missing half "gives" broke AND, MIN and signed MAX)
            r
        } else if own && prefix.is_none() && op == Op::Or && !self.all_lanes(self.cur_ir) {
            // each thread walks the bits of this value and works only at its own, which the
            // host wave's OR holds: the same run as with the console wave's OR
            r
        } else if self.exchange.is_some() {
            if !self.all_lanes(self.cur_ir) {
                need(self.cur_ir);
                return Err("a wave reduction where not every lane runs");
            }
            let bits = |l: &mut Self, v: V| if float { l.as_int(v) } else { v };
            let back = |l: &mut Self, v: V| if float { l.as_float(v) } else { v };
            match prefix {
                Some(_) => {
                    // the upper half adds the lower half's total to its prefix
                    let (k0, ku) = (self.s.m.i8(0), self.s.m.i8(u8::from(!float)));
                    let total = self.s.op(c, &format!("waveActiveOp.{sfx}"), Attr::NoUnwind, ty, 119, &[arg, k0, ku]);
                    let tb = bits(self, total);
                    let c = self.cur;
                    let (lo, _) = self.exchange_halves(c, tb)?;
                    let c = self.cur;
                    let lo = back(self, lo);
                    let cl = self.console_lane();
                    let k32 = self.s.m.i32(32);
                    let upper = self.s.m.cmp(c, pred::IUGE, cl, k32);
                    let zero = if float { self.s.m.f32(0) } else { self.s.m.i32(0) };
                    let add = self.s.m.select(c, upper, lo, zero);
                    self.s.m.bin(c, Bin::Add, r, add)
                }
                None => {
                    let rb = bits(self, r);
                    let c = self.cur;
                    let (lo, hi) = self.exchange_halves(c, rb)?;
                    let c = self.cur;
                    let (lo, hi) = (back(self, lo), back(self, hi));
                    match op {
                        Op::AddU | Op::AddF => self.s.m.bin(c, Bin::Add, lo, hi),
                        Op::Or => self.s.m.bin(c, Bin::Or, lo, hi),
                        Op::And => self.s.m.bin(c, Bin::And, lo, hi),
                        Op::Xor => self.s.m.bin(c, Bin::Xor, lo, hi),
                        _ => {
                            // FMax 35, FMin 36, IMax 37, IMin 38, UMax 39, UMin 40
                            let code = match op {
                                Op::MaxF => 35,
                                Op::MinF => 36,
                                Op::MinU => 40,
                                Op::MaxU => 39,
                                Op::MinI => 38,
                                _ => 37,
                            };
                            self.s.op(c, &format!("binary.{sfx}"), Attr::ReadNone, ty, code, &[lo, hi])
                        }
                    }
                }
            }
        } else {
            r
        };
        Ok(if float { self.as_int(r) } else { r })
    }

    /// `WaveActiveSum` of 64-bit floats (`f64(lo, hi)` in active lanes, `+0.0` elsewhere),
    /// returning the low (`!high`) or high (`high`) 32-bit word.
    fn active_f64_sum(
        &mut self,
        lo: Value,
        hi: Value,
        mask: Value,
        high: bool,
    ) -> Result<V, Why> {
        if self.mask_data == MaskData::None {
            return Err("a wave reduction in a mesh shader");
        }
        let c = self.cur;
        let &m = self
            .x
            .st
            .masks
            .get(&mask)
            .ok_or("a wave reduction's untracked mask")?;
        let on = self.boolean(m, c)?;
        let lo = self.i32_of(lo)?;
        let hi = self.i32_of(hi)?;
        let z = self.s.m.i32(0);
        let lo = self.s.m.select(c, on, lo, z);
        let hi = self.s.m.select(c, on, hi, z);
        self.s.flags |= flags::WAVE_OPS | flags::DOUBLES;
        let f64t = self.s.m.double();
        let i32t = self.s.t.i32;
        let split_ty = self
            .s
            .m
            .named_struct("dx.types.splitdouble", vec![i32t, i32t]);
        let arg = self
            .s
            .op(c, "makeDouble.f64", Attr::ReadNone, f64t, 101, &[lo, hi]);
        let (k0, k0b) = (self.s.m.i8(0), self.s.m.i8(0));
        let sum = self
            .s
            .op(c, "waveActiveOp.f64", Attr::NoUnwind, f64t, 119, &[arg, k0, k0b]);
        let split = self
            .s
            .op(c, "splitDouble.f64", Attr::ReadNone, split_ty, 102, &[sum]);
        let mut r_lo = self.s.m.extract(c, split, 0);
        let mut r_hi = self.s.m.extract(c, split, 1);
        if self.exchange.is_some() {
            if !self.all_lanes(self.cur_ir) {
                need(self.cur_ir);
                return Err("a wave reduction where not every lane runs");
            }
            let ((lo0, lo1), (hi0, hi1)) = self.exchange_halves_pair(self.cur, r_lo, r_hi)?;
            let c = self.cur;
            let d0 = self
                .s
                .op(c, "makeDouble.f64", Attr::ReadNone, f64t, 101, &[lo0, hi0]);
            let d1 = self
                .s
                .op(c, "makeDouble.f64", Attr::ReadNone, f64t, 101, &[lo1, hi1]);
            let total = self.s.m.bin(c, Bin::Add, d0, d1);
            let split = self
                .s
                .op(c, "splitDouble.f64", Attr::ReadNone, split_ty, 102, &[total]);
            r_lo = self.s.m.extract(c, split, 0);
            r_hi = self.s.m.extract(c, split, 1);
        }
        Ok(if high { r_hi } else { r_lo })
    }

    /// The sum of two 16-bit floats (the low halves of `a` and `b`) as the console's
    /// `v_add_f16` gives it: added in f32 and rounded to 16 bits, to nearest
    /// ([`Self::f16_nearest`]).
    fn add_halves(&mut self, a: V, b: V) -> V {
        let c = self.cur;
        let f32t = self.s.t.f32;
        let low = self.s.m.i32(0xFFFF);
        let wide = |l: &mut Self, x: V| {
            let h = l.s.m.bin(c, Bin::And, x, low);
            l.s.op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[h])
        };
        let (fa, fb) = (wide(self, a), wide(self, b));
        let f = self.s.m.bin(c, Bin::Add, fa, fb);
        self.f16_nearest(f)
    }

    /// `WaveActiveSum` of 16-bit floats (`x`: each lane's term in its low half, +0 in the
    /// lanes outside the mask), bit for bit as the console adds it: every addition rounds to
    /// 16 bits, so the order counts, and the compiler's is the balanced tree over the lanes
    /// in their order (lanes 2k and 2k+1, then pairs, ... then the wave's two halves;
    /// [`super::wave::buddies`]). Each lane adds its partner's partial sum, read from the
    /// lane whose number differs in one bit, step by step; two host waves of 32 then exchange
    /// their halves' sums for the last addition. The high half of the result is lane 0's,
    /// which no `v_add_f16` writes.
    /// On a host wave of 64 lanes where not every lane runs, the lanes that are elsewhere
    /// count as the console's do (it masks them to +0): a partner's partial sum is read from
    /// the first lane there is of the partner's run of lanes, and is +0 without one. Two host
    /// waves of 32 can only exchange where every lane runs: refused elsewhere, in a thread
    /// group that does not fill its waves, and for each half-wave on its own (half a sum is
    /// no sum).
    fn half_sum(&mut self, x: V) -> Result<V, Why> {
        const WHERE: Why = "a wave sum of 16-bit floats where not every lane runs";
        let threads = self.s.threads.ok_or("a wave sum of 16-bit floats outside compute")?;
        if threads.iter().product::<u32>() % 64 != 0 {
            return Err("a wave sum of 16-bit floats in a wave that is not full");
        }
        if self.local {
            return Err("a wave sum of 16-bit floats in a half-wave");
        }
        // two host waves of 32 that exchange, or one host wave of 64 lanes
        let halves = match (&self.exchange, self.s.wave_size) {
            (Some((_, false, _)), _) => true,
            (None, Some(64)) if self.x.p.wave64 => false,
            _ => return Err("a wave sum of 16-bit floats on these waves"),
        };
        let every = if halves {
            self.all_lanes(self.cur_ir)
        } else {
            all_lane_blocks(self.x.p, self.x.st).is_some_and(|all| all.get(self.cur_ir).copied().unwrap_or(false))
        };
        if !every && halves {
            need(self.cur_ir);
            return Err(WHERE);
        }
        let c = self.cur;
        let i32t = self.s.t.i32;
        let lane = self.s.op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let (high, low, zero) = (self.s.m.i32(0xFFFF_0000), self.s.m.i32(0xFFFF), self.s.m.i32(0));
        // the lanes that are here, when not all are
        let here = (!every).then(|| {
            self.s.flags |= flags::WAVE_OPS;
            let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
            let yes = self.s.m.bool(true);
            let r = self.s.op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[yes]);
            (self.s.m.extract(c, r, 0), self.s.m.extract(c, r, 1))
        });
        // `v` of the first lane here of the `n` (a power of two) lanes from `base`: +0 of none
        let first_of = |l: &mut Self, v: V, base: V, n: u32| {
            let Some((lo, hi)) = here else {
                return l.read_lane(v, base);
            };
            let (k31, k32) = (l.s.m.i32(31), l.s.m.i32(32));
            let lower = l.s.m.cmp(c, pred::IULT, base, k32);
            let word = l.s.m.select(c, lower, lo, hi);
            let shift = l.s.m.bin(c, Bin::And, base, k31);
            let word = l.s.m.bin(c, Bin::LShr, word, shift);
            let run = l.s.m.i32(u32::MAX >> (32 - n));
            let word = l.s.m.bin(c, Bin::And, word, run);
            let any = l.s.m.cmp(c, pred::NE, word, zero);
            let nth = l.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[word]);
            let from = l.s.m.bin(c, Bin::Add, base, nth);
            // (no lane there: this one, which is here; the read is not used)
            let from = l.s.m.select(c, any, from, lane);
            let got = l.read_lane(v, from);
            l.s.m.select(c, any, got, zero)
        };
        let mut sum = x;
        for step in 0..if halves { 5 } else { 6 } {
            let bit = self.s.m.i32(1 << step);
            let mut partner = self.s.m.bin(c, Bin::Xor, lane, bit);
            if !every {
                let run = self.s.m.i32(!((1 << step) - 1));
                partner = self.s.m.bin(c, Bin::And, partner, run);
            }
            let theirs = first_of(self, sum, partner, 1 << step);
            sum = self.add_halves(sum, theirs);
        }
        let first = first_of(self, x, zero, 1);
        let first = self.s.m.bin(c, Bin::And, first, high);
        let sum = self.s.m.bin(c, Bin::And, sum, low);
        let mine = self.s.m.bin(c, Bin::Or, first, sum);
        if !halves {
            return Ok(mine);
        }
        let (lo, hi) = self.exchange_halves(c, mine)?;
        let c = self.cur;
        let total = self.add_halves(lo, hi);
        let total = self.s.m.bin(c, Bin::And, total, low);
        let first = self.s.m.bin(c, Bin::And, lo, high);
        Ok(self.s.m.bin(c, Bin::Or, first, total))
    }

    fn run(mut self, counted: bool) -> Result<Lowered, Stop> {
        let p = self.x.p;
        // A host group has 32 KiB of LDS (D3D12): the program's LDS with the meetings' and
        // exchanges' dwords past it must fit (`CS_CollectTriangles_Meshlets` uses all 32 KiB).
        if self.pairs.is_some() && self.s.lds_dwords > HOST_LDS_DWORDS {
            return Err(unsupported(0, "LDS for the console waves' meetings past the host's 32 KiB"));
        }
        if counted {
            // Before anything else, so that wave counts, reads of the first
            // lane and stores know only the lanes that run.
            let original = self.s.entry;
            let width = self.s.threads.expect("compute thread count")[0];
            let limit = self.host_word(RootType::Other(super::shader::USER_DISPATCH_THREADS_X), 0, width);
            let Val::I32(group) = self.compute_id("groupId.i32", 94, 0) else {
                unreachable!()
            };
            let Val::I32(thread) = self.thread_id(0) else {
                unreachable!()
            };
            let width = self.s.m.i32(width);
            let first = self.s.m.bin(original, Bin::Mul, group, width);
            let x = self.s.m.bin(original, Bin::Add, first, thread);
            let zero = self.s.m.i32(0);
            let all = self.s.m.cmp(original, pred::EQ, limit, zero);
            let inside = self.s.m.cmp(original, pred::IULT, x, limit);
            let runs = self.s.m.bin(original, Bin::Or, all, inside);
            let (body, done) = (self.s.m.new_block(), self.s.m.new_block());
            self.s.m.terminate(original, Term::CondBr(runs, body, done));
            self.s.m.terminate(done, Term::Ret);
            self.s.entry = body;
        }
        self.find_coherent();
        let order = crate::ir::reverse_postorder(&p.blocks);
        for (n, &b) in order.iter().enumerate() {
            self.rpo[b] = n;
        }
        self.idom = crate::ir::idoms(&p.blocks, &order, &self.rpo);
        if self.write_tag {
            self.leader_defer_to = find_leader_defer_targets(p, self.x.st, &self.idom);
        }
        for (n, &b) in order.iter().enumerate() {
            self.block[b] = Some(if n == 0 {
                self.s.entry
            } else {
                self.s.m.new_block()
            });
        }
        // Loop headers count iterations (`LOOP_LIMIT`).
        for &b in &order {
            let header = p.blocks[b]
                .preds
                .iter()
                .any(|&q| self.block[q].is_some() && self.rpo[b] <= self.rpo[q]);
            if header {
                let blk = self.block[b].expect("reachable");
                let phi = self.s.m.phi(blk, self.s.t.i32);
                self.counters.insert(b, (phi, Vec::new()));
            }
        }
        self.cur = self.s.entry;
        self.find_sections();
        self.inputs()?;
        if let Some(mesh) = self.s.mesh {
            self.mesh_prologue(mesh).map_err(|w| unsupported(0, w))?;
            self.block[order[0]] = Some(self.cur);
        }
        for &b in &order {
            self.cur = self.block[b].expect("reachable");
            self.cur_ir = b;
            let preds: Vec<usize> = p.blocks[b]
                .preds
                .iter()
                .copied()
                .filter(|&q| self.block[q].is_some())
                .collect();
            self.exported[b] = !preds.is_empty() && preds.iter().all(|&q| self.exported_out(q));
            for (i, phi) in p.blocks[b].phis.iter().enumerate() {
                let val = match phi.reg {
                    Reg::S(c) if c == EXEC || c == EXEC + 1 => Val::Missing("a lane mask"),
                    _ if self.bad.contains_key(&phi.value) => Val::Missing(self.bad[&phi.value]),
                    Reg::Scc => {
                        let v = self.s.m.phi(self.cur, self.s.t.i1);
                        self.data_phis.push((v, b, i));
                        Val::Bit(v)
                    }
                    _ => {
                        let v = self.s.m.phi(self.cur, self.s.t.i32);
                        self.data_phis.push((v, b, i));
                        Val::I32(v)
                    }
                };
                self.vals.insert(phi.value, val);
            }
            if self.lds_meet.as_ref().is_some_and(|(_, meet)| meet[b].0) {
                self.lds_meeting();
            }
            let mut i = 0;
            while i < p.blocks[b].insts.len() {
                self.inst(b, i)?;
                if let Some(end) = self.sections.get(&b).and_then(|s| s.get(&i)).map(|s| s.end) {
                    for j in i + 1..end {
                        self.section_inst(b, j, i);
                    }
                    i = end;
                    continue;
                }
                i += 1;
            }
            if let Some(tags) = self.deferred_leader_tags.remove(&b) {
                for (src, byte_off, store_bytes) in tags {
                    let off = self.s.m.i32(byte_off);
                    self.emit_dirty_tag(&src, Some(off), None, store_bytes, None)
                        .map_err(|w| unsupported(0, w))?;
                }
            }
            self.flush_dirty_tags();
            self.mask_ok = self.mask_data == MaskData::Console;
            if self.lds_meet.as_ref().is_some_and(|(_, meet)| meet[b].1) {
                self.lds_meeting();
            }
            self.tail[b] = Some(self.cur);
            self.exit(b)?;
        }
        self.fill_phis()?;
        let user_data = self.user_reads.values().copied().collect();
        self.s.samplers = self.samplers.len() as u32;
        let root_cbvs = self.s.root_cbvs.iter().map(|r| r.0).collect();
        let root_srvs = self.s.root_srvs.iter().map(|r| r.0).collect();
        let root_uavs = self.s.root_uavs.iter().map(|r| r.0).collect();
        let cmp_samplers = self.s.cmp_samplers;
        let wave_size = self.s.wave_size;
        Ok(Lowered {
            wave_size,
            cmp_samplers,
            root_cbvs,
            root_srvs,
            root_uavs,
            #[cfg(test)]
            nonuniform_handles: self.s.nonuniform_handles,
            #[cfg(test)]
            wave_ops: self.s.flags & flags::WAVE_OPS != 0,
            #[cfg(test)]
            early_depth: self.s.flags & flags::EARLY_DEPTH_STENCIL != 0,
            dxil: self.s.finish(),
            user_data,
            samplers: self.samplers,
        })
    }

    fn exported_out(&self, b: usize) -> bool {
        self.exported[b] || self.has_done_export(b)
    }

    fn has_done_export(&self, b: usize) -> bool {
        (0..self.x.p.blocks[b].insts.len())
            .any(|i| self.exports.get(&(b, i)).is_some_and(|e| e.done))
    }

    /// Values of the program's input registers.
    fn inputs(&mut self) -> Result<(), Stop> {
        let io_inputs: HashMap<Value, Input> = self.x.io.inputs.iter().copied().collect();
        for &(reg, v) in &self.x.p.inputs {
            let val = match reg {
                Reg::S(_) if self.params.contains_key(&v) => continue, // loaded on first use
                // Most programs only interpolate with them: loaded on first
                // use as a value (`get`).
                Reg::V(_) if matches!(io_inputs.get(&v), Some(Input::Barycentric { .. })) => {
                    continue;
                }
                Reg::S(n) => match io_inputs.get(&v) {
                    Some(&input) => self.input(input),
                    // Above the SGPRs the hardware initializes, a register
                    // holds what the last wave left, so no program depends
                    // on it: a read the paths only seem to allow (a branch
                    // past the write, taken only with one past the read)
                    // reads zero, as VGPRs do.
                    None if n <= 105 && self.x.io.initialized_sgprs.is_some_and(|k| n >= k) => {
                        Val::I32(self.s.m.i32(0))
                    }
                    // A scalar parked in a VGPR lane (`ir::unspill`), read where the
                    // paths only seem to allow it before any save: the lane of a VGPR
                    // nobody wrote, and VGPRs nobody set read as zero.
                    None if n >= crate::ir::PARKED => Val::I32(self.s.m.i32(0)),
                    // No wave overlaps this one (see `ordered_section`).
                    None if self.pops_collision(v) => Val::I32(self.s.m.i32(0)),
                    None => Val::Missing("a hardware SGPR input"),
                },
                Reg::Scc => Val::Missing("SCC on entry"),
                Reg::V(_) => match io_inputs.get(&v) {
                    Some(&input) => self.input(input),
                    // Registers no one set read as zero (the validator
                    // refuses reads of undef).
                    None => Val::I32(self.s.m.i32(0)),
                },
            };
            self.vals.insert(v, val);
        }
        Ok(())
    }

    /// Whether the input SGPR `v` is the POPS collision wave id: a program
    /// with an ordered section only takes its fields apart (bit 31 says
    /// that the wave overlaps another, the others which packer and waves).
    fn pops_collision(&self, v: Value) -> bool {
        if self.ordered.is_empty() {
            return false;
        }
        let mut packer = false;
        for block in &self.x.p.blocks {
            if block.phis.iter().any(|p| p.args.contains(&v)) {
                return false;
            }
            for i in &block.insts {
                if !i.reads.iter().any(|r| r.1 == v) {
                    continue;
                }
                let Fields::Sop { src, .. } = &i.fields else {
                    return false;
                };
                match (i.name(), src.get(1)) {
                    // bits 28 and 29: the packer
                    ("s_bfe_u32", Some(Operand::Literal(0x0002_001C))) => packer = true,
                    ("s_bfe_u32" | "s_lshr_b32", _) => {}
                    _ => return false,
                }
            }
        }
        packer
    }

    fn input(&mut self, input: Input) -> Val {
        let (kind, col) = match input {
            Input::VertexId => (1, 0),
            Input::InstanceId => (2, 0),
            Input::Position(c) => (3, c),
            Input::Attribute { row, channel } => {
                return match self.find_input(row, channel) {
                    Some((id, col)) => self.load_input(id, col),
                    None => Val::Missing("a vertex input the signature lacks"),
                };
            }
            Input::Barycentric { kind, index } => return self.barycentric(kind, index),
            Input::PrimitiveId => return Val::Missing("the primitive id"),
            // The console code tests it against 0 (`v_cmp_ne_u32`), as the
            // host's value can be.
            Input::FrontFace => (13, 0),
            Input::ThreadIdInGroup(c) => return self.thread_id(c),
            Input::GroupId(c) => return self.compute_id("groupId.i32", 94, c),
            Input::GroupInfo => return Val::Missing("the thread-group info SGPR"),
            Input::MeshGroup => {
                let Val::I32(g) = self.compute_id("groupId.i32", 94, 0) else {
                    unreachable!()
                };
                let n = self.s.m.i32(self.x.mesh_stride);
                return Val::I32(self.s.m.bin(self.s.entry, Bin::Mul, g, n));
            }
            Input::MergedWaveInfo => {
                // shortcut: only the wave index (bits 24-27) is set; the
                // console's other bits (lane counts) are read by no program.
                let f = self.mesh_thread();
                let shift = self.s.m.i32(self.wave().trailing_zeros());
                let w = self.s.m.bin(self.s.entry, Bin::LShr, f, shift);
                let k24 = self.s.m.i32(24);
                return Val::I32(self.s.m.bin(self.s.entry, Bin::Shl, w, k24));
            }
            _ => return Val::Missing("a pixel system input"),
        };
        let free = self
            .s
            .inputs
            .iter()
            .filter_map(|e| e.row)
            .map(|r| r + 1)
            .max()
            .unwrap_or(0);
        let id = match self.s.inputs.iter().position(|e| e.kind == kind) {
            Some(id) => {
                if kind != 3 {
                    self.s.inputs[id].row.get_or_insert(free);
                }
                id
            }
            None if kind >= 3 => return Val::Missing("a pixel system input the signature lacks"),
            None => {
                // The console signature leaves out vertex and instance ids; PC
                // gives them a row after the others.
                let row = self
                    .s
                    .inputs
                    .iter()
                    .filter_map(|e| e.row)
                    .map(|r| r + 1)
                    .max()
                    .unwrap_or(0);
                self.s.inputs.push(SigElement {
                    name: ["", "SV_VertexID", "SV_InstanceID"][kind as usize].into(),
                    index: 0,
                    kind,
                    comp: 5,
                    interp: 0,
                    row: Some(row),
                    col: 0,
                    cols: 1,
                    usage: 0,
                    half: false,
                });
                self.s.inputs.len() - 1
            }
        };
        self.load_input(id, col)
    }

    /// A component of a compute thread or group id, read in the entry block.
    fn compute_id(&mut self, name: &str, opcode: u32, c: u8) -> Val {
        let (entry, c) = (self.s.entry, self.s.m.i32(u32::from(c)));
        Val::I32(
            self.s
                .op(entry, name, Attr::ReadNone, self.s.t.i32, opcode, &[c]),
        )
    }

    fn find_input(&self, row: u8, channel: u8) -> Option<(usize, u8)> {
        self.s.inputs.iter().enumerate().find_map(|(id, e)| {
            let r = e.row?;
            // `then`, not `then_some`: the channel is only past `col` when
            // the condition holds.
            (r == u32::from(row) && channel >= e.col && channel < e.col + e.cols)
                .then(|| (id, channel - e.col))
        })
    }

    fn load_input(&mut self, id: usize, col: u8) -> Val {
        if self.s.inputs[id].half {
            // shortcut: 16-bit vertex inputs (the fetch routine's) are not
            // unpacked; pixel inputs are (`interp`).
            return Val::Missing("a 16-bit input");
        }
        self.load_any_input(id, col)
    }

    /// An input element's channel as declared (16-bit ones as 32-bit floats).
    fn load_any_input(&mut self, id: usize, col: u8) -> Val {
        let e = &mut self.s.inputs[id];
        e.usage |= 1 << col;
        let (int, bit) = (e.comp != 9, e.comp == 1);
        let ty = if bit {
            self.s.t.i1
        } else if int {
            self.s.t.i32
        } else {
            self.s.t.f32
        };
        let suffix = if bit {
            ".i1"
        } else if int {
            ".i32"
        } else {
            ".f32"
        };
        let entry = self.s.entry;
        let args = [
            self.s.m.i32(id as u32),
            self.s.m.i32(0),
            self.s.m.i8(col),
            self.s.m.undef(self.s.t.i32),
        ];
        let v = self.s.op(
            entry,
            &format!("loadInput{suffix}"),
            Attr::ReadNone,
            ty,
            4,
            &args,
        );
        if bit {
            let z = self.s.m.cast(entry, Cast::ZExt, v, self.s.t.i32);
            Val::I32(z)
        } else if int {
            Val::I32(v)
        } else {
            Val::I32(self.s.m.cast(entry, Cast::Bitcast, v, self.s.t.i32))
        }
    }

    /// The DXIL form of an IR value.
    fn get(&mut self, v: Value) -> Result<Val, Why> {
        if self.phi_at.contains_key(&v) {
            self.read_phis.insert(v);
        }
        let is_mask = self.x.st.masks.contains_key(&v) || self.x.st.highs.contains_key(&v);
        match self.vals.get(&v) {
            Some(&Val::Missing(_)) | None if self.mask_ok && is_mask => {
                return self.mask_dword(v).map(Val::I32);
            }
            Some(&Val::Missing(w)) => return Err(w),
            Some(&val) => return Ok(val),
            None => {}
        }
        if let Some(&(param, dword)) = self.params.get(&v) {
            let val = self.user(param, dword);
            self.vals.insert(v, val);
            return Ok(val);
        }
        if let Some(loaded) = self.lazy_barycentric(v) {
            loaded?;
            return Ok(self.vals[&v]);
        }
        Err("a value defined after its use")
    }

    /// Loads `v` if it is a barycentric input VGPR not loaded yet (see
    /// `inputs`): `None` if it is not one.
    fn lazy_barycentric(&mut self, v: Value) -> Option<Result<(), Why>> {
        let (kind, index) = self.x.io.inputs.iter().find_map(|&(w, i)| match i {
            Input::Barycentric { kind, index } if w == v => Some((kind, index)),
            _ => None,
        })?;
        let val = self.barycentric(kind, index);
        self.vals.insert(v, val);
        Some(match val {
            Val::Missing(w) => Err(w),
            _ => Ok(()),
        })
    }

    /// Barycentric `index` (0 i, 1 j) of `kind` as a value: a channel of
    /// `SV_Barycentrics` declared with the same interpolation mode.
    ///
    /// GFX10 interpolates P0 + i (P1 - P0) + j (P2 - P0), so i and j are
    /// the weights of vertices 1 and 2. The host's weights (x, y, z) are
    /// those of vertices 0, 1 and 2, vertex 0 being the provoking vertex,
    /// which is the console's P0 (`v_interp_mov` P0 is lowered to a flat
    /// input): i is y and j is z.
    /// shortcut: triangles only; on lines and points the console's i and j
    /// are not checked against the host's weights.
    fn barycentric(&mut self, kind: Barycentric, index: u8) -> Val {
        let Some(mode) = interp_mode(kind) else {
            return Val::Missing("pull-model barycentrics");
        };
        if index > 1 {
            return Val::Missing("pull-model barycentrics");
        }
        // One element per interpolation mode (the console's own, if its
        // signature declares one): DXIL allows two.
        let bary = |e: &SigElement| e.kind == 28;
        let id = match self
            .s
            .inputs
            .iter()
            .position(|e| bary(e) && (e.interp == mode || e.usage == 0))
        {
            Some(id) => id,
            None => {
                let index = self.s.inputs.iter().filter(|e| bary(e)).count() as u32;
                if index >= 2 {
                    return Val::Missing("barycentrics of a third interpolation mode");
                }
                // A system value the validator wants unpacked (packing
                // location -1), like other non-packed system values.
                self.s.inputs.push(SigElement {
                    name: "SV_Barycentrics".into(),
                    index,
                    kind: 28,
                    comp: 9,
                    interp: mode,
                    row: None,
                    col: 0,
                    cols: 3,
                    usage: 0,
                    half: false,
                });
                self.s.inputs.len() - 1
            }
        };
        let e = &mut self.s.inputs[id];
        if e.col != 0 || e.cols < 3 {
            return Val::Missing("a console barycentrics element without i and j");
        }
        e.row = None;
        e.interp = mode;
        self.s.flags |= flags::BARYCENTRICS;
        self.load_any_input(id, index + 1)
    }

    fn i32_of(&mut self, v: Value) -> Result<V, Why> {
        match self.get(v)? {
            Val::I32(x) => Ok(x),
            Val::Bit(x) => Ok(self.s.m.cast(self.cur, Cast::ZExt, x, self.s.t.i32)),
            Val::Missing(w) => Err(w),
        }
    }

    /// A user-data dword: a root parameter's value.
    fn user(&mut self, param: usize, dword: u32) -> Val {
        let rp = self.x.native.layout[param];
        match rp.root {
            RootType::ResourceHeap | RootType::SamplerHeap => return Val::I32(self.s.m.i32(0)),
            RootType::Constants | RootType::Table => {}
            _ => return Val::Missing("a root descriptor"),
        }
        let index = u32::from(rp.user_data) + dword - self.user_first();
        self.user_reads.insert(
            index,
            UserData {
                index,
                slot: rp.slot,
                root: rp.root,
                dword,
            },
        );
        Val::I32(self.user_at(index))
    }

    /// The user-data index that is dword 0 of the host's user data: 0, or
    /// 16 for a program with a spilled user-data table, whose parameters
    /// all sit at 16 and above. (The host's root signature has 64 dwords:
    /// a builder stage with constants up to index 45, eight root views,
    /// their biases and the memory directory would not fit with 16 dwords
    /// nothing reads in front.)
    fn user_first(&self) -> u32 {
        if crate::spill::is_spilled(self.x.native) {
            16
        } else {
            0
        }
    }

    /// A user-data dword no register of the console's holds: one the host
    /// computes when it binds (`root` says what, an `Other` code of
    /// `shader.rs`), placed after the layout's own dwords.
    fn host_word(&mut self, root: RootType, slot: u8, dword: u32) -> V {
        let known = self
            .user_reads
            .values()
            .find(|u| u.root == root && u.slot == slot && u.dword == dword)
            .map(|u| u.index);
        let index = match known {
            Some(index) => index,
            None => {
                let first = self.user_first();
                let layout = &self.x.native.layout;
                let mut index = layout
                    .iter()
                    .map(|e| u32::from(e.user_data) + e.sgprs)
                    .max()
                    .unwrap_or(0)
                    .saturating_sub(first);
                while self.user_reads.contains_key(&index) {
                    index += 1;
                }
                self.user_reads.insert(
                    index,
                    UserData {
                        index,
                        slot,
                        root,
                        dword,
                    },
                );
                index
            }
        };
        self.user_at(index)
    }

    /// User-data dword `index`, loaded in the entry block.
    fn user_at(&mut self, index: u32) -> V {
        self.s.user_data = self.s.user_data.max(index + 1);
        let h = match self.user_data {
            Some(h) => h,
            None => {
                let h = self.s.user_data_handle();
                self.user_data = Some(h);
                h
            }
        };
        let entry = self.s.entry;
        let row = self.s.m.i32(index / 4);
        let r = self.s.op(
            entry,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            self.s.t.cbuf_ret,
            59,
            &[h, row],
        );
        self.s.m.extract(entry, r, index % 4)
    }

    /// Whether some instruction reads `v` as a number (or may, through a
    /// join), rather than in a descriptor operand.
    fn read_as_number(&self, v: Value) -> bool {
        self.x.p.blocks.iter().any(|b| {
            b.phis.iter().any(|p| p.args.contains(&v))
                || b.insts.iter().any(|i| {
                    matches!(i.fields, Fields::Sop { .. } | Fields::Valu(_))
                        && i.reads.iter().any(|r| r.1 == v)
                })
        })
    }

    /// Whether some instruction computes with `v` (scalar or vector
    /// arithmetic), rather than only naming it in a descriptor operand,
    /// moving it (at most `depth` moves are followed) or comparing it: a
    /// waterfall loop keeps a descriptor's dwords per lane, reads the first
    /// lane's back and compares the lanes' with them.
    fn computed_with(&self, v: Value, depth: u32) -> bool {
        self.x.p.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            if !i.reads.iter().any(|r| r.1 == v) {
                return false;
            }
            let name = i.name();
            let moves = matches!(
                name,
                "s_mov_b32"
                    | "s_mov_b64"
                    | "v_mov_b32"
                    | "v_readfirstlane_b32"
                    | "v_readlane_b32"
                    | "v_writelane_b32"
                    | "v_cndmask_b32"
            );
            match &i.fields {
                Fields::Sop { .. } | Fields::Valu(_) if moves => {
                    depth > 0 && i.writes.iter().any(|w| self.computed_with(w.1, depth - 1))
                }
                Fields::Sop { .. } | Fields::Valu(_) => {
                    !(name.starts_with("v_cmp") || name.starts_with("s_cmp"))
                }
                _ => false,
            }
        })
    }

    /// Whether the image `src` names is one of 32-bit integers (one channel):
    /// the program has an integer atomic on the same table entry, which
    /// takes no other view.
    fn is_counter(&self, src: &Source) -> bool {
        let Some(this) = self.entry(src) else {
            return false;
        };
        self.x.res.descriptors.iter().any(|d| {
            let i = &self.x.p.blocks[d.site.0].insts[d.site.1];
            d.role == Role::Resource
                && matches!(i.fields, Fields::Image { dmask: 1, .. })
                && matches!(
                    i.name(),
                    "image_atomic_add"
                        | "image_atomic_sub"
                        | "image_atomic_and"
                        | "image_atomic_or"
                        | "image_atomic_xor"
                        | "image_atomic_smin"
                        | "image_atomic_smax"
                        | "image_atomic_umin"
                        | "image_atomic_umax"
                )
                && self.entry(&d.source) == Some(this)
        })
    }

    /// Which table entry `src` is loaded from: its root parameter and byte.
    fn entry(&self, src: &Source) -> Option<(usize, u32)> {
        let Source::Loaded { load, first } = src else {
            return None;
        };
        let a = self.scalar.get(load).filter(|a| a.dynamic.is_none())?;
        Some((a.param, a.offset + 4 * u32::from(*first)))
    }

    /// See [`Lower::coherent`].
    fn find_coherent(&mut self) {
        let found: Vec<_> = self
            .x
            .res
            .descriptors
            .iter()
            .filter(|d| {
                let i = &self.x.p.blocks[d.site.0].insts[d.site.1];
                matches!(&i.fields, Fields::Buffer { cache, .. } if cache.glc)
                    && i.name().starts_with("buffer_load_dword")
                    && self.used_kind(&d.source).is_some_and(|u| u.kind == ResourceType::Uav)
            })
            .filter_map(|d| self.entry(&d.source))
            .collect();
        self.coherent.extend(found);
    }


    /// Returns `true` iff IR block `def_b` dominates `use_b`.
    pub(super) fn dominates_block(idom: &[usize], def_b: usize, mut use_b: usize) -> bool {
        while use_b != def_b {
            let next = idom.get(use_b).copied().unwrap_or(usize::MAX);
            if next == use_b || next == usize::MAX {
                return false;
            }
            use_b = next;
        }
        true
    }

    /// Returns `true` iff a `local_native32` ballot emitted in `def_ir` dominates
    /// `cur_ir` without crossing any intervening loop header.
    fn local_ballot_valid(&self, def_ir: usize, mut cur_ir: usize) -> bool {
        while cur_ir != def_ir {
            if self.counters.contains_key(&cur_ir) {
                return false;
            }
            let next = self.idom.get(cur_ir).copied().unwrap_or(usize::MAX);
            if next == cur_ir || next == usize::MAX {
                return false;
            }
            cur_ir = next;
        }
        true
    }

    /// A dword of a lane mask as a number: the ballot of the lanes' bits,
    /// taken in the block that writes the mask (see [`MaskData`]).
    fn mask_dword(&mut self, v: Value) -> Result<V, Why> {
        let (lo, high) = match self.x.st.highs.get(&v) {
            Some(&lo) => (lo, true),
            None => (v, false),
        };
        let &m = self.x.st.masks.get(&lo).ok_or(LANE_MASK)?;
        // In `local_native32` mode, all 32 lanes live in one native host warp
        // (high word is always 0). Take the active sub-warp's ballot ONCE inside
        // the current executing block (`m == reach[cur_ir]`) instead of reaching
        // back to a pre-branch `def_block`, and reuse that exact dominating
        // ballot across `s_ff1` (leader), `s_bcnt1` (count), and `v_mbcnt`
        // (rank). This guarantees leader/count/rank are computed on the exact
        // same active sub-warp even if NVIDIA SM86 ITS splits the warp across
        // branches.
        if self.local_native32 {
            if high {
                return Ok(self.s.m.i32(0));
            }
            if !self.local_ok && !self.local_any {
                return Err("a lane mask read as data in a half-wave");
            }
            if let Some(&(def_ir, mask_v)) = self.local_ballots.get(&m)
                && self.local_ballot_valid(def_ir, self.cur_ir)
            {
                return Ok(mask_v);
            }
            if m == self.x.st.reach[self.cur_ir] {
                let c = self.cur;
                let i32t = self.s.t.i32;
                let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
                let yes = self.s.m.bool(true);
                let r = self
                    .s
                    .op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[yes]);
                self.s.flags |= flags::WAVE_OPS;
                let lo_v = self.s.m.extract(c, r, 0);
                self.local_ballots.insert(m, (self.cur_ir, lo_v));
                return Ok(lo_v);
            }
        }
        // A mask that holds lanes outside EXEC where it is written (the complement of one,
        // say) is the ballot of the lanes that are there: all of them, where two exchanging
        // host waves know every lane runs that block.
        let made = self.def_block.get(&lo).copied();
        let whole = self.exchange.is_some() && !self.local && made.is_none_or(|b| self.all_lanes(b));
        if !self.x.st.active.contains(&lo) && !whole {
            if self.exchange.is_some() && !self.local {
                need(made.unwrap_or(0));
            }
            return Err(MASK_ELSEWHERE);
        }
        // Opt W5: if mask `m` logically requires `v0 < 32` in a 1-D group,
        // lanes 32..63 can never satisfy `m`, so the high 32 bits are always 0.
        if high && self.lane_range.forces_low_half(&self.x.st.bools, m) {
            return Ok(self.s.m.i32(0));
        }
        let (x, y) = match self.ballots.get(&lo) {
            Some(&xy) => xy,
            None => {
                let at = match self.def_block.get(&lo) {
                    // Program inputs (EXEC on entry).
                    None => self.s.entry,
                    Some(&b) if b == self.cur_ir => self.cur,
                    Some(&b) => self.tail[b].ok_or("a lane mask written after its use")?,
                };
                if !self.balloting.insert(lo) {
                    return Err("a lane mask whose lanes depend on its own value");
                }
                let bit = self.boolean(m, at);
                self.balloting.remove(&lo);
                let bit = bit?;
                let i32t = self.s.t.i32;
                let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
                let r = self
                    .s
                    .op(at, "waveActiveBallot", Attr::NoUnwind, four, 116, &[bit]);
                self.s.flags |= flags::WAVE_OPS;
                let mut xy = (self.s.m.extract(at, r, 0), self.s.m.extract(at, r, 1));
                if self.exchange.is_some() {
                    // a host wave's ballot is its half's 32 bits: the halves exchange them
                    let b = self.def_block.get(&lo).copied();
                    let low_half_only = b.is_some_and(|db| {
                        self.lane_range
                            .forces_low_half(&self.x.st.bools, self.x.st.reach[db])
                    }) && self.lane_range.forces_low_half(&self.x.st.bools, m)
                        && self.lane_range.uses_all_in_low_half(self.x.p, self.x.st, lo);
                    if low_half_only {
                        // Opt W5: both producer and every consumer lie strictly inside
                        // host wave 0 (`v0 < 32`), so no inter-wave exchange is needed.
                        xy = (xy.0, self.s.m.i32(0));
                    } else {
                        if self.local {
                            if !self.local_ok && !self.local_any {
                                return Err("a lane mask read as data in a half-wave");
                            }
                        } else if !self.exchange.as_ref().is_some_and(|e| e.1) && !b.is_none_or(|b| self.all_lanes(b)) {
                            // (a group of 32 or fewer has no other half to exchange with)
                            need(b.unwrap_or(0));
                            return Err(DIVERGENT_MASK_EXCHANGE);
                        }
                        xy = self.exchange_halves(at, xy.0)?;
                    }
                }
                self.ballots.insert(lo, xy);
                xy
            }
        };
        Ok(if high { y } else { x })
    }

    // ---- operands ----

    fn operand(&mut self, inst: &Inst, op: &Operand) -> Result<V, Why> {
        match *op {
            Operand::Scalar { code: NULL, .. } => Ok(self.s.m.i32(0)),
            Operand::Scalar { code, .. } => {
                let v = inst.read(Reg::S(code)).ok_or("an unread operand")?;
                self.i32_of(v)
            }
            Operand::Vector { reg, .. } => {
                let v = inst.read(Reg::V(reg)).ok_or("an unread operand")?;
                self.i32_of(v)
            }
            // src_scc: SCC as 0 or 1 (VIctory upstream 0b35b7f, as the dot
            // products and packed multiply-adds below).
            Operand::Const(253) => {
                let bit = self.scc_in(inst)?;
                Ok(self.s.m.cast(self.cur, Cast::ZExt, bit, self.s.t.i32))
            }
            // Nothing to wait for (see `ordered_section`).
            Operand::Const(POPS_EXITING) if !self.ordered.is_empty() => Ok(self.s.m.i32(0)),
            Operand::Const(c) => crate::resource::inline(c)
                .map(|x| self.s.m.i32(x))
                .ok_or("a special operand (vccz, execz, scc, lds_direct)"),
            Operand::Literal(x) => Ok(self.s.m.i32(x)),
            Operand::Attr { .. } => Err("an attribute operand"),
        }
    }

    /// An operand read as f16 data: GFX10 puts an inline f16 constant in
    /// the low half of the operand (upstream PR #637, checked there against
    /// the instruction encodings; the half-and-half reading taken from PR
    /// #458 gave the high half the constant too).
    fn f16_operand(&mut self, inst: &Inst, op: &Operand) -> Result<V, Why> {
        match *op {
            Operand::Const(c @ 240..=248) => Ok(self.s.m.i32(inline_f16(c))),
            _ => self.operand(inst, op),
        }
    }

    fn as_float(&mut self, x: V) -> V {
        self.s.m.cast(self.cur, Cast::Bitcast, x, self.s.t.f32)
    }

    fn as_int(&mut self, f: V) -> V {
        self.s.m.cast(self.cur, Cast::Bitcast, f, self.s.t.i32)
    }

    /// The SDWA operand selection of source `k`: a byte or word of the
    /// dword, zero- or sign-extended (none: the whole dword).
    fn sdwa_src(inst: &Inst, k: usize) -> Option<(u8, bool)> {
        let Fields::Valu(v) = &inst.fields else {
            return None;
        };
        let s = v.sdwa?;
        let sel = *s.src_sel.get(k)?;
        let sext = s.sext >> k & 1 != 0;
        (sel < 6).then_some((sel, sext))
    }

    /// Bits `sel` (0-3 a byte, 4-5 a word) of `x`, extended.
    fn select_bits(&mut self, x: V, sel: u8, sext: bool) -> V {
        let c = self.cur;
        let (width, at) = if sel < 4 {
            (8, 8 * sel)
        } else {
            (16, 16 * (sel - 4))
        };
        let left = self.s.m.i32(u32::from(32 - width - at));
        let t = self.s.m.bin(c, Bin::Shl, x, left);
        let right = self.s.m.i32(32 - u32::from(width));
        let op = if sext { Bin::AShr } else { Bin::LShr };
        self.s.m.bin(c, op, t, right)
    }

    /// A float source with its abs/neg modifiers.
    fn fsrc(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let selected = Self::sdwa_src(inst, k);
        let mut f = match op {
            _ if selected.is_some() => {
                let (sel, sext) = selected.expect("checked");
                let x = self.operand(inst, &op)?;
                let x = self.select_bits(x, sel, sext);
                self.as_float(x)
            }
            _ if k == 0 && self.src0.is_some() => {
                let x = self.src0.expect("checked");
                self.as_float(x)
            }
            Operand::Vector { reg, .. } | Operand::Scalar { code: reg, .. }
                if !matches!(op, Operand::Scalar { code: NULL, .. }) =>
            {
                let r = if matches!(op, Operand::Vector { .. }) {
                    Reg::V(reg)
                } else {
                    Reg::S(reg)
                };
                let val = inst.read(r).ok_or("an unread operand")?;
                match self.floats.get(&val) {
                    Some(&f) => f,
                    None => {
                        let x = self.i32_of(val)?;
                        self.as_float(x)
                    }
                }
            }
            _ => {
                let x = self.operand(inst, &op)?;
                self.as_float(x)
            }
        };
        if v.abs >> k & 1 != 0 {
            f = self.unary(6, f);
        }
        if v.neg >> k & 1 != 0 {
            let z = self.s.m.f32(0x8000_0000);
            f = self.s.m.bin(self.cur, Bin::Sub, z, f);
        }
        Ok(f)
    }

    fn src(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        if v.abs >> k & 1 != 0 || v.neg >> k & 1 != 0 {
            return Err("integer operand modifiers");
        }
        match self.src0 {
            Some(x) if k == 0 => Ok(x),
            _ => {
                let x = self.operand(inst, &op)?;
                Ok(match Self::sdwa_src(inst, k) {
                    Some((sel, sext)) => self.select_bits(x, sel, sext),
                    None => x,
                })
            }
        }
    }

    fn unary(&mut self, op: u32, f: V) -> V {
        self.s.op(
            self.cur,
            "unary.f32",
            Attr::ReadNone,
            self.s.t.f32,
            op,
            &[f],
        )
    }

    fn binary(&mut self, op: u32, a: V, b: V) -> V {
        self.s.op(
            self.cur,
            "binary.f32",
            Attr::ReadNone,
            self.s.t.f32,
            op,
            &[a, b],
        )
    }

    /// The hardware's maximum (`max`) or minimum of two floats: as DXIL's
    /// FMax/FMin, but -0 orders below +0 (RDNA2 ISA, `v_max_f32`), where
    /// the compare and select DXIL specifies gives either zero.
    fn max_min(&mut self, max: bool, a: V, b: V) -> V {
        let c = self.cur;
        let r = self.binary(if max { 35 } else { 36 }, a, b);
        let non_zero_const = |v: V| {
            self.s
                .m
                .float_k(v)
                .is_some_and(|k| (k.to_bits() & 0x7FFF_FFFF) != 0)
        };
        if host_rdna() & super::rdna::MAX_MIN != 0
            || host_fast_float() & super::fast_float::MAX_MIN != 0
            || (float_simplify() && (non_zero_const(a) || non_zero_const(b)))
        {
            return r;
        }
        let (ia, ib) = (self.as_int(a), self.as_int(b));
        let either = self.s.m.bin(c, Bin::Or, ia, ib);
        let magnitude = self.s.m.i32(0x7FFF_FFFF);
        let either = self.s.m.bin(c, Bin::And, either, magnitude);
        let zero = self.s.m.i32(0);
        let zeros = self.s.m.cmp(c, pred::EQ, either, zero);
        // Of two zeros, +0 unless both are -0 (max), -0 unless neither (min).
        let op = if max { Bin::And } else { Bin::Or };
        let sign = self.s.m.bin(c, op, ia, ib);
        let signed = self.as_float(sign);
        self.s.m.select(c, zeros, signed, r)
    }

    fn binary_i32(&mut self, code: u32, a: V, b: V) -> V {
        self.s.op(
            self.cur,
            "binary.i32",
            Attr::ReadNone,
            self.s.t.i32,
            code,
            &[a, b],
        )
    }

    /// Native DXIL bitfield extract (`Ibfe = 51` signed, `Ubfe = 52` unsigned):
    /// operand order is `(width, offset, value)`, masking `width` and `offset`
    /// to their low 5 bits (`0..31`), bit-exact with RDNA2 `v_bfe_i32`/`v_bfe_u32`.
    fn ibfe_ubfe(&mut self, a: V, off: V, width: V, signed: bool) -> V {
        let code = if signed { 51 } else { 52 };
        self.s.op(
            self.cur,
            "tertiary.i32",
            Attr::ReadNone,
            self.s.t.i32,
            code,
            &[width, off, a],
        )
    }

    fn fmad(&mut self, a: V, b: V, c: V) -> V {
        self.s.op(
            self.cur,
            "tertiary.f32",
            Attr::ReadNone,
            self.s.t.f32,
            46,
            &[a, b, c],
        )
    }

    /// Exact RTZ conversion (`f32 -> f16` low bits) preserving `±Inf` and
    /// stepping any finite overflow back to `±65504.0` (`0x7BFF`/`0xFBFF`).
    fn f16_toward_zero_exact(&mut self, f: V) -> V {
        let c = self.cur;
        let i32t = self.s.t.i32;
        let h = self
            .s
            .op(c, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[f]);
        let back = self
            .s
            .op(c, "legacyF16ToF32", Attr::ReadNone, self.s.t.f32, 131, &[h]);
        let (fa, ba) = (self.unary(6, f), self.unary(6, back));
        // Ordered: never for NaN.
        let away = self.s.m.cmp(c, pred::OGT, ba, fa);
        let one = self.s.m.i32(1);
        let stepped = self.s.m.bin(c, Bin::Sub, h, one);
        self.s.m.select(c, away, stepped, h)
    }

    /// `f` as an f16 in the low bits, rounded toward zero: under
    /// [`fast_float::F16_RTZ`], uses static `bounded()` range proofs to
    /// eliminate the slow `legacyF16ToF32` XU round-trip stall while keeping
    /// true SM86 RTZ rounding (truncating the low 13 f32 mantissa bits with
    /// `& 0xFFFF_E000` before `legacyF32ToF16` so NVIDIA's `CVT.RN.F16.F32`
    /// never rounds normal values away from zero, e.g. pushing unit normals
    /// `nx²+ny² > 1.0` into `sqrt(neg) = NaN`):
    /// - Provably `|f| <= 2^15` (`bounded <= 15.0`, finite & non-NaN): **2 ops**
    ///   (`(f & 0xFFFF_E000) -> legacyF32ToF16`, zero XU round-trip).
    /// - Provably finite (`bounded.is_some()`, never NaN, may exceed `65504.0`):
    ///   **4 ops** (`FMax(-65504)` + `FMin(65504)` + `& 0xFFFF_E000` + `legacyF32ToF16`).
    /// - Dynamic unknown (may overflow, be `±Inf`, or be `NaN`): delegates to
    ///   `f16_toward_zero_exact` (7 DXIL / 5 SASS ops, smaller than an integer
    ///   `±Inf`/`sNaN`/overflow guard and 100% bit-exact across all `2^32` f32 values).
    fn f16_toward_zero(&mut self, f: V) -> V {
        if host_fast_float() & super::fast_float::F16_RTZ != 0
            && let Some(bound) = self.s.m.bounded(f, 12)
        {
            let c = self.cur;
            let src = if bound <= 15.0 {
                f
            } else {
                let neg_max = self.s.m.f32((-65504.0f32).to_bits());
                let pos_max = self.s.m.f32(65504.0f32.to_bits());
                let lo = self.binary(35, f, neg_max);
                self.binary(36, lo, pos_max)
            };
            let rtz_mask = self.s.m.i32(0xFFFF_E000);
            let bits = self.as_int(src);
            let trunc_bits = self.s.m.bin(c, Bin::And, bits, rtz_mask);
            let trunc = self.as_float(trunc_bits);
            return self.s.op(
                c,
                "legacyF32ToF16",
                Attr::ReadNone,
                self.s.t.i32,
                130,
                &[trunc],
            );
        }
        self.f16_toward_zero_exact(f)
    }

    /// `f` as an f16 in the low bits, rounded to nearest, ties to even, as the console's
    /// 16-bit float operations round, whatever the host's own conversion does: D3D lets
    /// `f32tof16` round toward zero, and the NVIDIA driver's does (measured on an RTX 4070:
    /// `wave64_tests`). The conversion toward zero, or the next half away from zero where
    /// that one is nearer, or as near and the first one odd. Past the largest half the next
    /// one counts as 2^16, the bound IEEE rounds by, so 65520 and up become infinity.
    /// (`f` is an f32 result of two halves here; rounding it again to 16 bits gives the
    /// rounding of the exact result, 24 bits being more than twice 11 and two.)
    fn f16_nearest(&mut self, f: V) -> V {
        let c = self.cur;
        let f32t = self.s.t.f32;
        let lo = self.f16_toward_zero_exact(f);
        let (one, zero) = (self.s.m.i32(1), self.s.m.i32(0));
        let hi = self.s.m.bin(c, Bin::Add, lo, one);
        let size = |l: &mut Self, h: V| {
            let w = l.s.op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[h]);
            l.unary(6, w)
        };
        let (below, above) = (size(self, lo), size(self, hi));
        let (magnitude, infinity) = (self.s.m.i32(0x7FFF), self.s.m.i32(0x7C00));
        let m = self.s.m.bin(c, Bin::And, hi, magnitude);
        let top = self.s.m.cmp(c, pred::EQ, m, infinity);
        let bound = self.s.m.f32(65536.0f32.to_bits());
        let above = self.s.m.select(c, top, bound, above);
        let fa = self.unary(6, f);
        // (both differences are exact: the three values lie within one half's step)
        let under = self.s.m.bin(c, Bin::Sub, fa, below);
        let over = self.s.m.bin(c, Bin::Sub, above, fa);
        // Ordered: never for NaN, which stays what the conversion made of it.
        let nearer = self.s.m.cmp(c, pred::OLT, over, under);
        let tie = self.s.m.cmp(c, pred::OEQ, over, under);
        let odd = self.s.m.bin(c, Bin::And, lo, one);
        let odd = self.s.m.cmp(c, pred::NE, odd, zero);
        let tie = self.s.m.bin(c, Bin::And, tie, odd);
        let up = self.s.m.bin(c, Bin::Or, nearer, tie);
        self.s.m.select(c, up, hi, lo)
    }

    /// `(a >> off[4:0]) & ((1 << width) - 1)`, sign-extended from the field's
    /// top bit when `signed`; widths from 32 on take every bit. A signed
    /// field that runs past bit 31 extends from bit 31, as the hardware
    /// does: the shift is arithmetic then.
    fn bfe(&mut self, a: V, off: V, width: V, signed: bool) -> V {
        if self.s.m.const_u32(width).is_some_and(|w| w < 32) {
            return self.ibfe_ubfe(a, off, width, signed);
        }
        let c = self.cur;
        let (k31, k32, zero, one, ones) = (
            self.s.m.i32(31),
            self.s.m.i32(32),
            self.s.m.i32(0),
            self.s.m.i32(1),
            self.s.m.i32(u32::MAX),
        );
        let off = self.s.m.bin(c, Bin::And, off, k31);
        let shift = if signed { Bin::AShr } else { Bin::LShr };
        let shifted = self.s.m.bin(c, shift, a, off);
        let full = self.s.m.cmp(c, pred::IUGE, width, k32);
        let w = self.s.m.bin(c, Bin::And, width, k31);
        let mask = self.s.m.bin(c, Bin::Shl, one, w);
        let mask = self.s.m.bin(c, Bin::Sub, mask, one);
        let mask = self.s.m.select(c, full, ones, mask);
        let r = self.s.m.bin(c, Bin::And, shifted, mask);
        if !signed {
            return r;
        }
        // Sign-extend a field narrower than 32 bits (none for width 0).
        let left = self.s.m.bin(c, Bin::Sub, k32, w);
        let left = self.s.m.bin(c, Bin::And, left, k31);
        let t = self.s.m.bin(c, Bin::Shl, r, left);
        let t = self.s.m.bin(c, Bin::AShr, t, left);
        let is0 = self.s.m.cmp(c, pred::EQ, w, zero);
        let keep = self.s.m.bin(c, Bin::Or, full, is0);
        self.s.m.select(c, keep, r, t)
    }

    /// Whether an f32 value is NaN, tested in integer arithmetic so host
    /// drivers (such as NVIDIA) do not fold `fcmp uno` away under fast-math.
    fn is_nan_f32(&mut self, f: V) -> V {
        let c = self.cur;
        let bits = self.as_int(f);
        let mask = self.s.m.i32(0x7FFF_FFFF);
        let abs = self.s.m.bin(c, Bin::And, bits, mask);
        let inf = self.s.m.i32(0x7F80_0000);
        self.s.m.cmp(c, pred::IUGT, abs, inf)
    }

    /// The median of three. With a NaN among them the hardware gives the
    /// minimum of the three instead (the host's minimum skips NaNs, so that
    /// is the smallest number among them).
    fn med3(&mut self, a: V, b: V, third: V) -> V {
        let c = self.cur;
        // Between two constants in order: the lower one for a NaN either way.
        if host_rdna() & super::rdna::MED3 != 0 || float_simplify() {
            let k = [a, b, third].map(|x| self.s.m.float_k(x));
            let ordered = match k {
                [None, Some(x), Some(y)] => Some((a, b, third, x, y)),
                [Some(x), None, Some(y)] => Some((b, a, third, x, y)),
                [Some(x), Some(y), None] => Some((third, a, b, x, y)),
                _ => None,
            };
            if let Some((v, p, q, x, y)) = ordered
                && !x.is_nan()
                && !y.is_nan()
                && x != y
            {
                let (low, high) = if x < y { (p, q) } else { (q, p) };
                let t = self.binary(35, v, low);
                return self.binary(36, t, high);
            }
        }
        let lo = self.binary(36, a, b);
        let hi = self.binary(35, a, b);
        let t = self.binary(36, hi, third);
        let median = self.binary(35, lo, t);
        if host_fast_float() & super::fast_float::MED3 != 0 {
            return median;
        }
        let least = self.binary(36, lo, third);
        let nan_a = self.is_nan_f32(a);
        let nan_b = self.is_nan_f32(b);
        let nan_3 = self.is_nan_f32(third);
        let nan_ab = self.s.m.bin(c, Bin::Or, nan_a, nan_b);
        let nan = self.s.m.bin(c, Bin::Or, nan_ab, nan_3);
        self.s.m.select(c, nan, least, median)
    }

    /// `a - floor(a)`, which on the hardware never reaches 1.0: where it
    /// would round to it (a tiny negative `a`), the result is `below_one`,
    /// the largest value under 1.0 in the operation's width. Hosts differ
    /// here (some give 1.0). Comparing against a `threshold` distinct from
    /// `below_one` prevents drivers (observed on NVIDIA) from folding
    /// `r > k ? k : r` into `minNum` (`FMNMX`) and swallowing NaN.
    fn fract(&mut self, a: V, threshold: f32, below_one: f32) -> V {
        let c = self.cur;
        let r = self.unary(22, a);
        if (host_rdna() & super::rdna::FRACT != 0 && below_one == f32::from_bits(0x3F7F_FFFF))
            || host_fast_float() & super::fast_float::FRACT != 0
        {
            return r;
        }
        let limit = self.s.m.f32(threshold.to_bits());
        let k = self.s.m.f32(below_one.to_bits());
        let over = self.s.m.cmp(c, pred::OGE, r, limit);
        self.s.m.select(c, over, k, r)
    }

    /// Sine, or cosine, of an angle in turns, as the hardware takes it. The
    /// whole turns are taken off first (`x - round_even(x)`, exact, within
    /// half a turn), so a large angle keeps its fraction; scaling to radians
    /// first rounds it away. A zero passes unreduced (the sine of -0 is -0).
    /// The sine of a half turn and the cosine of a quarter turn are exactly
    /// +0 on the hardware, where the host's function of the rounded angle
    /// gives about 1e-7. Infinities and NaN give NaN.
    /// shortcut: below 2^-12 turns the hardware scales by a slightly
    /// different constant than 2π (a last-place difference).
    fn trig_turns(&mut self, x: V, cosine: bool) -> V {
        let c = self.cur;
        let ff = host_fast_float();
        if ff & super::fast_float::TRIG != 0 {
            let k = self.s.m.f32(TWO_PI.to_bits());
            let angle = self.s.m.bin(c, Bin::Mul, x, k);
            return self.unary(if cosine { 12 } else { 13 }, angle);
        }
        let whole = self.unary(26, x);
        let part = self.s.m.bin(c, Bin::Sub, x, whole);
        let zero = self.s.m.f32(0);
        // Under `TRIG_RANGE`: drop the `-0.0` sign-preserving `is_zero` branch
        // before scaling, while keeping the exact quarter/half-turn zero guard
        // (`|part| == 0.25/0.5 -> +0.0`). On SM86, `|part|` folds into `FSETP`
        // for free and executes in parallel under `MUFU.SIN/COS` SFU latency,
        // preventing `-4.37e-8` / `-8.74e-8` negative epsilons from turning
        // downstream `sqrt`/`pow` into `NaN`.
        let part = if ff & super::fast_float::TRIG_RANGE != 0 {
            part
        } else {
            let is_zero = self.s.m.cmp(c, pred::OEQ, x, zero);
            self.s.m.select(c, is_zero, x, part)
        };
        let k = self.s.m.f32(TWO_PI.to_bits());
        let angle = self.s.m.bin(c, Bin::Mul, part, k);
        let r = self.unary(if cosine { 12 } else { 13 }, angle);
        let at = if cosine { 0.25f32 } else { 0.5 };
        let at = self.s.m.f32(at.to_bits());
        let size = self.unary(6, part);
        let exact = self.s.m.cmp(c, pred::OEQ, size, at);
        self.s.m.select(c, exact, zero, r)
    }

    /// The high dword of a 32 × 32-bit product.
    fn mul_hi(&mut self, a: V, b: V, signed: bool) -> V {
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let ext = if signed { Cast::SExt } else { Cast::ZExt };
        let a = self.s.m.cast(c, ext, a, i64t);
        let b = self.s.m.cast(c, ext, b, i64t);
        let m = self.s.m.bin(c, Bin::Mul, a, b);
        let k32 = self.s.m.int_const(i64t, 32);
        let hi = self.s.m.bin(c, Bin::LShr, m, k32);
        self.s.flags |= flags::INT64;
        self.s.m.cast(c, Cast::Trunc, hi, self.s.t.i32)
    }

    /// Clamp a pixel shader float colour export to `[-65024.0, 65024.0]` while
    /// preserving `NaN` and `±0.0` unchanged (`VICTORY_HDR_CLAMP`, default on).
    ///
    /// Console HDR render targets (`R9G9B9E5` / `R11G11B10_FLOAT`) clamp bright
    /// specular highlights instead of writing `+Inf`; host FP16 stand-ins store
    /// values past `65504.0` as `+Inf`, which poisons tile-wide averages
    /// (`CS_TransmissionVolumetrics_Tiled*`) and bloom/tonemap passes into dark
    /// gray/black blocks. Tiered by static `bounded()` proofs:
    /// - `bounded <= 15.0` (`|f| <= 32768`, finite non-NaN): **0 ops**.
    /// - `bounded > 15.0` (finite non-NaN): **2 ops** (`FMax(-65024)` + `FMin(65024)`).
    /// - Dynamic unknown (may be `±Inf` or `NaN`): **5 pure INT32 ops**
    ///   checking `0x477E_0001 <= (bits & 0x7FFF_FFFF) <= 0x7F80_0000` in one
    ///   unsigned range compare, clamping `(65024, +Inf]` to `±65024.0` while
    ///   leaving every `NaN` payload bit-identical (preventing auto-exposure
    ///   cutscene blackouts).
    pub(super) fn clamp_hdr(&mut self, f: V) -> V {
        if !hdr_clamp() {
            return f;
        }
        if let Some(bound) = self.s.m.bounded(f, 12) {
            if bound <= 15.0 {
                return f;
            }
            let min = self.s.m.f32((-HDR_MAX).to_bits());
            let max = self.s.m.f32(HDR_MAX.to_bits());
            let lo = self.binary(35, f, min);
            return self.binary(36, lo, max);
        }
        let c = self.cur;
        let bits = self.as_int(f);
        let abs_mask = self.s.m.i32(0x7FFF_FFFF);
        let abs = self.s.m.bin(c, Bin::And, bits, abs_mask);
        let over_lo = self.s.m.i32(HDR_MAX.to_bits() + 1); // 0x477E_0001
        let delta = self.s.m.bin(c, Bin::Sub, abs, over_lo);
        // 0x7F80_0001 (first NaN) - 0x477E_0001 = 0x3802_0000:
        // unsigned `< 0x3802_0000` matches strictly `(65024.0, +Inf]`, excluding NaN.
        let span = self.s.m.i32(0x7F80_0001 - (HDR_MAX.to_bits() + 1));
        let over = self.s.m.cmp(c, pred::IULT, delta, span);
        let sign_mask = self.s.m.i32(0x8000_0000);
        let sign = self.s.m.bin(c, Bin::And, bits, sign_mask);
        let hdr_max_bits = self.s.m.i32(HDR_MAX.to_bits());
        let clamped = self.s.m.bin(c, Bin::Or, sign, hdr_max_bits);
        let out = self.s.m.select(c, over, clamped, bits);
        self.as_float(out)
    }

    /// Flush IEEE-754 f32 subnormals (`|x| < 2^-126`) to a zero of the same
    /// sign, matching RDNA2 legacy multiply-add input flushing in strict mode
    /// (`VICTORY_FAST_FLOAT=0`).
    fn flush_subnormal(&mut self, x: V) -> V {
        let c = self.cur;
        let mag = self.unary(6, x);
        let smallest = self.s.m.f32(SMALLEST_NORMAL_F32_BITS);
        let tiny = self.s.m.cmp(c, pred::OLT, mag, smallest);
        let zero = self.s.m.f32(0);
        let signed = self.s.m.bin(c, Bin::Mul, x, zero);
        self.s.m.select(c, tiny, signed, x)
    }

    /// Zero/subnormal-factor predicate for `v_mul_legacy_f32` /
    /// `v_mac_legacy_f32` / `v_mad_legacy_f32`: returns `None` when the
    /// product can never be `0/subnormal * Inf/NaN`, or `Some(pred)` which is
    /// `true` whenever either factor is zero or subnormal (`|x| < 2^-126`).
    ///
    /// On SM86, testing `FMin(|a|, |b|) < 2^-126` instead of `== 0.0` adds
    /// **0 instructions** (`FMNMX` folds `|a|,|b|`; `FSETP.LT` compares against
    /// `0x0080_0000`), works whether or not the GPU flushes denorms, and stops
    /// `subnormal * Inf -> +Inf` black/gray tile poisoning.
    fn legacy_mul_zero_guard(&mut self, a: V, b: V) -> Option<V> {
        let c = self.cur;
        if host_fast_float() & super::fast_float::LEGACY_MUL != 0 {
            return None;
        }
        let rdna_legacy = host_rdna() & super::rdna::LEGACY != 0;
        let simplify = rdna_legacy || float_simplify();
        let smallest_f = f32::from_bits(SMALLEST_NORMAL_F32_BITS);
        let smallest = self.s.m.f32(SMALLEST_NORMAL_F32_BITS);
        if simplify {
            let (fa, fb) = (
                self.s.m.bounded(a, 12).is_some(),
                self.s.m.bounded(b, 12).is_some(),
            );
            let not_zero = |l: &Self, x: V| {
                l.s.m
                    .float_k(x)
                    .is_some_and(|k| k.abs() >= smallest_f && k.is_finite())
            };
            if self.s.m.same_float_val(a, b)
                || (fa && fb)
                || not_zero(self, a)
                || not_zero(self, b)
            {
                return None;
            }
            if fa || fb {
                let asked = if fa { a } else { b };
                let mag = self.unary(6, asked);
                return Some(self.s.m.cmp(c, pred::OLT, mag, smallest));
            }
            // Fast 3-op SM86/RDNA guard: `FMin(|a|, |b|) < 2^-126` handles
            // `0 * Inf = 0`, `0 * NaN = 0`, `subnormal * Inf = 0`, and
            // `subnormal * NaN = 0` (`minNum` skips NaN).
            if rdna_legacy || host_fast_float() != 0 {
                let (aa, bb) = (self.unary(6, a), self.unary(6, b));
                let asked = self.binary(36, aa, bb);
                return Some(self.s.m.cmp(c, pred::OLT, asked, smallest));
            }
        }
        let (aa, bb) = (self.unary(6, a), self.unary(6, b));
        let az = self.s.m.cmp(c, pred::OLT, aa, smallest);
        let bz = self.s.m.cmp(c, pred::OLT, bb, smallest);
        Some(self.s.m.bin(c, Bin::Or, az, bz))
    }

    /// `0/subnormal × anything = +0`, as on RDNA2.
    fn legacy_mul(&mut self, a: V, b: V) -> V {
        let c = self.cur;
        let m = self.s.m.bin(c, Bin::Mul, a, b);
        match self.legacy_mul_zero_guard(a, b) {
            None => m,
            Some(z) => {
                let zero = self.s.m.f32(0);
                self.s.m.select(c, z, zero, m)
            }
        }
    }

    /// `v_mac_legacy_f32` / `v_mad_legacy_f32` (both decoded as single-rounding
    /// `v_fma_legacy_f32` on RDNA2):
    /// - Fast SM86 path (`VICTORY_FAST_FLOAT != 0`): single-cycle `FMad`
    ///   (`FFMA`) with zero-overhead `FMin(|a|, |b|) < 2^-126` guard
    ///   (`0` guard ops on statically safe operands, `3` ops on dynamic ones).
    /// - Strict RDNA2 path (`VICTORY_FAST_FLOAT == 0`): full 3-operand
    ///   `flush_subnormal` + `+0.0 + acc` signed-zero emulation.
    fn legacy_mad(&mut self, a: V, b: V, acc: V) -> V {
        let c = self.cur;
        if host_fast_float() != 0 {
            let guard = self.legacy_mul_zero_guard(a, b);
            let fma = self.fmad(a, b, acc);
            return match guard {
                None => fma,
                Some(z) => self.s.m.select(c, z, acc, fma),
            };
        }
        let (a, b, acc) = (
            self.flush_subnormal(a),
            self.flush_subnormal(b),
            self.flush_subnormal(acc),
        );
        let fma = self.fmad(a, b, acc);
        let zero = self.s.m.f32(0);
        let az = self.s.m.cmp(c, pred::OEQ, a, zero);
        let bz = self.s.m.cmp(c, pred::OEQ, b, zero);
        let either = self.s.m.bin(c, Bin::Or, az, bz);
        let plain = self.s.m.bin(c, Bin::Add, zero, acc);
        self.s.m.select(c, either, plain, fma)
    }

    // ---- lane booleans ----

    fn boolean(&mut self, b: Bool, at: usize) -> Result<V, Why> {
        if b == Bool::TRUE || b == Bool::FALSE {
            return Ok(self.s.m.bool(b == Bool::TRUE));
        }
        if let Some(&v) = self.bools.get(&(at, b)) {
            return Ok(v);
        }
        let (atom, lo, hi) = self.x.st.bools.node(b).expect("not a constant");
        let a = self.atom(atom, at)?;
        let m = &mut self.s.m;
        let v = match (lo, hi) {
            (Bool::FALSE, Bool::TRUE) => a,
            (Bool::TRUE, Bool::FALSE) => {
                let t = m.bool(true);
                m.bin(at, Bin::Xor, a, t)
            }
            (Bool::FALSE, h) => {
                let h = self.boolean(h, at)?;
                self.s.m.bin(at, Bin::And, a, h)
            }
            (l, Bool::TRUE) => {
                let l = self.boolean(l, at)?;
                self.s.m.bin(at, Bin::Or, a, l)
            }
            (l, h) => {
                let l = self.boolean(l, at)?;
                let h = self.boolean(h, at)?;
                self.s.m.select(at, a, h, l)
            }
        };
        self.bools.insert((at, b), v);
        Ok(v)
    }

    fn atom(&mut self, atom: Atom, at: usize) -> Result<V, Why> {
        match atom {
            Atom::Lane(v) => self.lane_bits.get(&v).copied().ok_or_else(|| {
                self.lane_fail
                    .get(&v)
                    .copied()
                    .unwrap_or("a lane mask from a carry")
            }),
            Atom::Uniform(v) => match self.get(v)? {
                Val::Bit(x) => Ok(x),
                Val::I32(x) => {
                    let z = self.s.m.i32(0);
                    Ok(self.s.m.cmp(at, pred::NE, x, z))
                }
                Val::Missing(w) => Err(w),
            },
            Atom::Phi(id) => {
                if let Some(&v) = self.mask_phis.get(&id) {
                    return Ok(v);
                }
                let &(b, i) = self
                    .phi_at
                    .get(&id)
                    .ok_or("a lane-mask join without a phi")?;
                let blk = self.block[b].ok_or("an unreachable join")?;
                let v = self.s.m.phi(blk, self.s.t.i1);
                self.mask_phis.insert(id, v);
                self.pending_masks.push((v, b, i));
                Ok(v)
            }
            // shortcut: "some lane of the quad is set" is taken as true: the
            // lanes it adds only feed derivatives, and exports keep their own
            // masks. Wrong if such a section had a side effect.
            Atom::Quad(_) => Ok(self.s.m.bool(true)),
            // With console lanes, a mask held as a number is the console's:
            // the lane tests its own bit.
            Atom::Opaque(v) if self.console_lanes => {
                let hi = match self.pair_high(v) {
                    Some(h) => Some(self.get(h)?),
                    None => None,
                };
                let lo = self.get(v)?;
                let word = |w: Val| match w {
                    Val::I32(x) => Ok(x),
                    _ => Err("an opaque lane mask"),
                };
                let lo = word(lo)?;
                let hi = hi.map(word).transpose()?;
                Ok(self.lane_bit(at, lo, hi))
            }
            Atom::Constant(k) if self.console_lanes => {
                let lo = self.s.m.i32(k as u32);
                let hi = self.s.m.i32((k >> 32) as u32);
                Ok(self.lane_bit(at, lo, Some(hi)))
            }
            Atom::Opaque(_) => Err("an opaque lane mask"),
            Atom::Constant(_) => Err("a constant lane mask"),
        }
    }

    /// A console wave64 program in host waves of 32: the first console thread of this host wave
    /// (0, 32, 64, ...). A GPU need not give a host wave consecutive thread indices (NVIDIA's
    /// 8 x 8 groups), so each wave takes the next 32 from an LDS counter instead: every thread
    /// zeroes it, the group meets, each wave's first lane adds 32 and the wave takes what it
    /// found. Branch-free, in the entry block, which every thread runs.
    fn wave_base(&mut self) -> Option<V> {
        let slot = self.halves.or(self.ticket)?;
        if let Some(v) = self.wave_base {
            return Some(v);
        }
        let (e, i32t) = (self.s.entry, self.s.t.i32);
        let w = self.s.wave_size.unwrap_or(32);
        let group: u32 = self.s.threads.map_or(w, |t| t.iter().product());
        let lds = self.s.lds();
        let k = self.s.m.i32(slot);
        let ptr = self.s.m.element(e, lds, k);
        let zero = self.s.m.i32(0);
        self.s.m.store(e, ptr, zero);
        if let (Some(first), StageIo::Cs(cs)) = (self.pairs, &self.x.native.io) {
            // the console waves' meeting counters too: thread n zeroes counter n (the last one
            // past them)
            let waves = cs.threads.iter().product::<u32>() / 64;
            let i32t = self.s.t.i32;
            let flat = self.s.op(e, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
            let last = self.s.m.i32(waves - 1);
            let past = self.s.m.cmp(e, pred::IUGT, flat, last);
            let n = self.s.m.select(e, past, last, flat);
            let first = self.s.m.i32(first);
            let at = self.s.m.bin(e, Bin::Add, first, n);
            let ptr = self.s.m.element(e, lds, at);
            self.s.m.store(e, ptr, zero);
        }
        self.group_sync(e);
        let one = self.s.m.i32(1);
        let (sum, unsigned) = (self.s.m.i8(0), self.s.m.i8(1));
        let count = self.s.op(e, "waveActiveOp.i32", Attr::NoUnwind, i32t, 119, &[one, sum, unsigned]);
        let rank = self.s.op(e, "wavePrefixOp.i32", Attr::NoUnwind, i32t, 121, &[one, sum, unsigned]);
        let kw = self.s.m.i32(w);
        let full = self.s.m.cmp(e, pred::EQ, count, kw);
        let first = self.s.m.cmp(e, pred::EQ, rank, zero);
        let sixteen = self.s.m.i32(16);
        let high = self.s.m.bin(e, Bin::Shl, count, sixteen);
        let take = self.s.m.select(e, full, kw, high);
        let add = self.s.m.select(e, first, take, zero);
        let ptr = self.s.m.element(e, lds, k);
        let old = self.s.m.atomic(e, Rmw::Add, ptr, add);
        let found = self.s.op(e, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[old]);
        let low_mask = self.s.m.i32(0xffff);
        let low = self.s.m.bin(e, Bin::And, found, low_mask);
        let past = self.s.m.bin(e, Bin::LShr, found, sixteen);
        let blocks = self.s.m.i32(group / w * w);
        let tail = self.s.m.bin(e, Bin::Add, blocks, past);
        let base = self.s.m.select(e, full, low, tail);
        self.s.flags |= flags::WAVE_OPS;
        self.wave_base = Some(base);
        self.wave_rank = Some(rank);
        Some(base)
    }

    /// The console thread index of this thread in the group: `wave_base` plus the host lane
    /// (host waves of 32), else the wave's first thread index rounded down plus the lane.
    fn console_thread(&mut self) -> V {
        let (e, i32t) = (self.s.entry, self.s.t.i32);
        if let Some(base) = self.wave_base() {
            let rank = self.wave_rank.expect("made with the base");
            return self.s.m.bin(e, Bin::Add, base, rank);
        }
        let lane = self.s.op(e, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let flat = self.s.op(e, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
        let first = self.s.op(e, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[flat]);
        let wave = self.s.wave_size.unwrap_or(32);
        let mask = self.s.m.i32(!(wave - 1));
        let base = self.s.m.bin(e, Bin::And, first, mask);
        self.s.m.bin(e, Bin::Add, base, lane)
    }

    /// This thread's console lane (0..63): its relabelled thread index (`thread_id`), whose host
    /// wave holds a 32-aligned run of console lanes. Without `exchange`: the host lane.
    fn console_lane(&mut self) -> V {
        if self.exchange.is_none() || self.local_native32 {
            return self.lane_index();
        }
        if let Some(v) = self.clane {
            return v;
        }
        let (e, i32t) = (self.s.entry, self.s.t.i32);
        let f = self.console_thread();
        let _ = i32t;
        let k63 = self.s.m.i32(63);
        let cl = self.s.m.bin(e, Bin::And, f, k63);
        self.s.flags |= flags::WAVE_OPS;
        self.clane = Some(cl);
        cl
    }

    /// With console waves meeting on their own: the ballots of the lane masks `inst` reads as
    /// numbers, and "some lane" of the SCC it reads, exchanged before its own code is lowered.
    /// Their meetings start new blocks ([`Self::meet`]), and an instruction's code goes on in
    /// the block it began in; made here, its code finds them made. What fails here fails
    /// again, and is told, where the instruction reads it.
    fn exchange_first(&mut self, inst: &Inst) {
        let needs = NEEDS.with_borrow(|n| n.clone());
        let st = self.x.st;
        let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
        let ops: Vec<Operand> = match &inst.fields {
            Fields::Sop { src, .. } => src.clone(),
            Fields::Valu(v) => v.src.clone(),
            _ => Vec::new(),
        };
        for op in ops {
            let Operand::Scalar { code, .. } = op else { continue };
            if code == NULL {
                continue;
            }
            for c in [code, code + 1] {
                if let Some(v) = inst.read(Reg::S(c)).filter(|&v| is_mask(v)) {
                    let lo = st.highs.get(&v).copied().unwrap_or(v);
                    if !self.ballots.contains_key(&lo) {
                        let _ = self.mask_dword(v);
                    }
                }
            }
        }
        if let Some(v) = inst.read(Reg::Scc)
            && st.scc_some.contains_key(&v)
            && matches!(self.vals.get(&v), None | Some(Val::Missing(_)))
            && let Ok(x) = self.scc_some(v)
        {
            self.vals.insert(v, Val::Bit(x));
        }
        NEEDS.with_borrow_mut(|n| *n = needs);
    }

    /// The two host waves of this thread's console wave meet: what either wrote to LDS
    /// before is seen by both after. A group barrier with an LDS fence; with
    /// [`with_pair_meetings`], the console wave's own meeting: the first lane of each host
    /// wave counts it in on the console wave's LDS counter (two a meeting), and the wave reads
    /// the counter (one load every lane shares, behind a fence so that it is read again)
    /// until it reaches the next even number, at most [`MEETING_POLLS`] times. (The first
    /// form counted each of the 64 lanes in with an atomic and polled with an atomic per lane:
    /// 11.9 ms a frame for `CS_DefragHeap_ComputeRelocations` alone, run 184458.) The code
    /// after it is in a new block ([`Self::cur`]).
    fn meet(&mut self) {
        if self.pairs.is_none() {
            let c = self.cur;
            self.group_sync(c);
            return;
        }
        let (i1t, i32t, void) = (self.s.t.i1, self.s.t.i32, self.s.t.void);
        let fence = self.s.m.i32(8);
        let head = self.cur;
        self.s.op(head, "barrier", Attr::NoDuplicate, void, 80, &[fence]);
        if super::group_sync() == 0 {
            return;
        }
        let index = self.meeting_index();
        let lds = self.s.lds();
        let ptr = self.s.m.element(head, lds, index);
        let (zero, one) = (self.s.m.i32(0), self.s.m.i32(1));
        // (one lane of the host wave counts it in; every lane learns what it found)
        let first = self.s.op(head, "waveIsFirstLane", Attr::NoUnwind, i1t, 110, &[]);
        self.s.flags |= flags::WAVE_OPS;
        let at = self.begin_guarded(Some(first));
        let old = self.s.m.atomic(self.cur, Rmw::Add, ptr, one);
        let none = self.s.m.undef(i32t);
        let old = self.end_guarded(at, &[(old, none)])[0];
        let c = self.cur;
        let old = self.s.op(c, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[old]);
        let (even, two) = (self.s.m.i32(!1u32), self.s.m.i32(2));
        let base = self.s.m.bin(c, Bin::And, old, even);
        let target = self.s.m.bin(c, Bin::Add, base, two);
        let (wait, done) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::Br(wait));
        let n = self.s.m.phi(wait, i32t);
        self.s.op(wait, "barrier", Attr::NoDuplicate, void, 80, &[fence]);
        let now = self.s.m.load(wait, ptr);
        let now = self.s.op(wait, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[now]);
        let short = self.s.m.bin(wait, Bin::Sub, now, target);
        let early = self.s.m.cmp(wait, pred::SLT, short, zero);
        let n1 = self.s.m.bin(wait, Bin::Add, n, one);
        let limit = self.s.m.i32(MEETING_POLLS);
        let more = self.s.m.cmp(wait, pred::IULT, n1, limit);
        let again = self.s.m.bin(wait, Bin::And, early, more);
        self.s.m.terminate(wait, Term::CondBr(again, wait, done));
        self.s.m.set_phi(n, vec![(zero, c), (n1, wait)]);
        self.cur = done;
        self.s.op(done, "barrier", Attr::NoDuplicate, void, 80, &[fence]);
    }

    /// With `pairs`: the LDS dword of this console wave's meeting counter (made in the entry
    /// block).
    fn meeting_index(&mut self) -> V {
        if let Some(v) = self.meeting {
            return v;
        }
        let first = self.pairs.expect("console waves meeting on their own");
        let e = self.s.entry;
        let thread = self.console_thread();
        let six = self.s.m.i32(6);
        let wave = self.s.m.bin(e, Bin::LShr, thread, six);
        let base = self.s.m.i32(first);
        let v = self.s.m.bin(e, Bin::Add, base, wave);
        self.meeting = Some(v);
        v
    }

    /// With `pairs`: the first dword of this console wave's exchange buffer for the next
    /// meeting. Each console wave has two buffers of four dwords past the counters (the lower
    /// half's two, then the upper half's), taken in turn by the count of meetings: a half
    /// writes one only after the meeting that the other half's reads of it came before, so an
    /// exchange is one meeting. (Both halves meet as often; between two of its meetings a half
    /// finds the counter at twice its meetings, or one more.)
    fn exchange_dword(&mut self) -> V {
        let c = self.cur;
        let counter = self.meeting_index();
        let lds = self.s.lds();
        let ptr = self.s.m.element(c, lds, counter);
        let now = self.s.m.load(c, ptr);
        let i32t = self.s.t.i32;
        let now = self.s.op(c, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[now]);
        self.s.flags |= flags::WAVE_OPS;
        let (one, two) = (self.s.m.i32(1), self.s.m.i32(2));
        let met = self.s.m.bin(c, Bin::LShr, now, one);
        let buffer = self.s.m.bin(c, Bin::And, met, one);
        let at = self.s.m.bin(c, Bin::Shl, buffer, two);
        let base = match self.pair_base {
            Some(v) => v,
            None => {
                let (e, waves) = (self.s.entry, self.pair_waves);
                let thread = self.console_thread();
                let (six, three) = (self.s.m.i32(6), self.s.m.i32(3));
                let wave = self.s.m.bin(e, Bin::LShr, thread, six);
                let eight = self.s.m.bin(e, Bin::Shl, wave, three);
                let first = self.s.m.i32(self.pairs.expect("pairs") + waves);
                let v = self.s.m.bin(e, Bin::Add, first, eight);
                self.pair_base = Some(v);
                v
            }
        };
        self.s.m.bin(c, Bin::Add, base, at)
    }

    /// With `pairs`: each host wave gives the values `mine` (each the same in all its lanes,
    /// two at most) for its half; all get (lower half's, upper half's) of each, after one
    /// meeting.
    fn exchange_pairs(&mut self, mine: &[V]) -> Vec<(V, V)> {
        debug_assert!(mine.len() <= 2);
        let at = self.exchange_dword();
        let c = self.cur;
        let cl = self.console_lane();
        let (five, one) = (self.s.m.i32(5), self.s.m.i32(1));
        let half = self.s.m.bin(c, Bin::LShr, cl, five);
        let half = self.s.m.bin(c, Bin::Shl, half, one);
        let own = self.s.m.bin(c, Bin::Add, at, half);
        let lds = self.s.lds();
        for (w, &x) in mine.iter().enumerate() {
            let k = self.s.m.i32(w as u32);
            let dword = self.s.m.bin(c, Bin::Add, own, k);
            let ptr = self.s.m.element(c, lds, dword);
            self.s.m.store(c, ptr, x);
        }
        self.meet();
        let c = self.cur;
        let two = self.s.m.i32(2);
        (0..mine.len())
            .map(|w| {
                let k = self.s.m.i32(w as u32);
                let lo = self.s.m.bin(c, Bin::Add, at, k);
                let hi = self.s.m.bin(c, Bin::Add, lo, two);
                let (p0, p1) = (self.s.m.element(c, lds, lo), self.s.m.element(c, lds, hi));
                (self.s.m.load(c, p0), self.s.m.load(c, p1))
            })
            .collect()
    }

    /// A group barrier with an LDS fence in `block`.
    fn group_sync(&mut self, block: usize) {
        let mode = self.s.m.i32(meeting_mode());
        let void = self.s.t.void;
        self.s.op(block, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
    }

    /// `exchange`: each host wave gives `mine` (the same in all its lanes) for its half; both get
    /// (lower half's, upper half's). A group with no upper half gets 0 for it. The halves
    /// meet ([`Self::meet`]): the results are in [`Self::cur`], which may be a new block;
    /// with console waves meeting on their own, only where the code is being lowered
    /// (`at` is [`Self::cur`]).
    fn exchange_halves(&mut self, at: usize, mine: V) -> Result<(V, V), Why> {
        let Some((slot, small, _)) = self.exchange.as_ref().map(|(a, b, _)| (*a, *b, ())) else {
            let z = self.s.m.i32(0);
            return Ok((mine, z));
        };
        if small {
            let z = self.s.m.i32(0);
            return Ok((mine, z));
        }
        if self.local_native32 {
            return Ok((mine, self.s.m.i32(0)));
        }
        if self.local {
            // each host wave on its own: its half holds `mine`, the other nothing
            let cl = self.console_lane();
            let (k32, z) = (self.s.m.i32(32), self.s.m.i32(0));
            let upper = self.s.m.cmp(at, pred::IUGE, cl, k32);
            let lo = self.s.m.select(at, upper, z, mine);
            let hi = self.s.m.select(at, upper, mine, z);
            return Ok((lo, hi));
        }
        if self.pairs.is_some() {
            if at != self.cur {
                // (the meeting would split a block lowered already)
                return Err("a lane mask exchanged after its block, in a group of several console waves");
            }
            return Ok(self.exchange_pairs(&[mine])[0]);
        }
        // the pair of dwords of this thread's console wave: its half's, then both
        let pair = self.exchange_pair(slot);
        let cl = self.console_lane();
        let five = self.s.m.i32(5);
        let half = self.s.m.bin(at, Bin::LShr, cl, five);
        let index = self.s.m.bin(at, Bin::Add, pair, half);
        let lds = self.s.lds();
        let ptr = self.s.m.element(at, lds, index);
        self.s.m.store(at, ptr, mine);
        self.group_sync(at);
        let one = self.s.m.i32(1);
        let k1 = self.s.m.bin(at, Bin::Add, pair, one);
        let p0 = self.s.m.element(at, lds, pair);
        let p1 = self.s.m.element(at, lds, k1);
        let lo = self.s.m.load(at, p0);
        let hi = self.s.m.load(at, p1);
        // the slots are written again only after every thread read them
        self.group_sync(at);
        Ok((lo, hi))
    }

    /// Batched two-word exchange (Opt W2): exchanges `(a, b)` between the two
    /// 32-lane halves of a console wave in a single synchronization round
    /// (cutting 4 group barriers down to 2, or 1 `exchange_pairs` meeting).
    fn exchange_halves_pair(&mut self, at: usize, a: V, b: V) -> Result<((V, V), (V, V)), Why> {
        if self.pairs.is_some() {
            if at != self.cur {
                return Err("a lane mask exchanged after its block, in a group of several console waves");
            }
            let both = self.exchange_pairs(&[a, b]);
            return Ok((both[0], both[1]));
        }
        let Some((slot, small, _)) = self.exchange.as_ref().map(|(s, sm, _)| (*s, *sm, ())) else {
            let z = self.s.m.i32(0);
            return Ok(((a, z), (b, z)));
        };
        if small || self.local || self.exchange_stride < 4 {
            let ra = self.exchange_halves(at, a)?;
            let at2 = if self.pairs.is_some() { self.cur } else { at };
            let rb = self.exchange_halves(at2, b)?;
            return Ok((ra, rb));
        }
        let pair = self.exchange_pair(slot);
        let cl = self.console_lane();
        let five = self.s.m.i32(5);
        let half = self.s.m.bin(at, Bin::LShr, cl, five);
        let two = self.s.m.i32(2);
        let idx_a = self.s.m.bin(at, Bin::Add, pair, half);
        let idx_b = self.s.m.bin(at, Bin::Add, idx_a, two);
        let lds = self.s.lds();
        let pa = self.s.m.element(at, lds, idx_a);
        let pb = self.s.m.element(at, lds, idx_b);
        self.s.m.store(at, pa, a);
        self.s.m.store(at, pb, b);
        self.group_sync(at);
        let one = self.s.m.i32(1);
        let three = self.s.m.i32(3);
        let k1 = self.s.m.bin(at, Bin::Add, pair, one);
        let k2 = self.s.m.bin(at, Bin::Add, pair, two);
        let k3 = self.s.m.bin(at, Bin::Add, pair, three);
        let p0 = self.s.m.element(at, lds, pair);
        let p1 = self.s.m.element(at, lds, k1);
        let p2 = self.s.m.element(at, lds, k2);
        let p3 = self.s.m.element(at, lds, k3);
        let lo_a = self.s.m.load(at, p0);
        let hi_a = self.s.m.load(at, p1);
        let lo_b = self.s.m.load(at, p2);
        let hi_b = self.s.m.load(at, p3);
        self.group_sync(at);
        Ok(((lo_a, hi_a), (lo_b, hi_b)))
    }

    /// The first of the exchange dwords of this thread's console wave (made in the entry
    /// block): a group of several console waves has `exchange_stride` dwords (`2` or `4`) for each.
    fn exchange_pair(&mut self, slot: u32) -> V {
        if let Some(v) = self.pair {
            return v;
        }
        let e = self.s.entry;
        let thread = self.console_thread();
        let six = self.s.m.i32(6);
        let wave = self.s.m.bin(e, Bin::LShr, thread, six);
        let shift = self.s.m.i32(if self.exchange_stride == 4 { 2 } else { 1 });
        let off = self.s.m.bin(e, Bin::Shl, wave, shift);
        let base = self.s.m.i32(slot);
        let v = self.s.m.bin(e, Bin::Add, base, off);
        self.pair = Some(v);
        v
    }

    /// The console's decision of the branch closing IR block `b`, which the wave takes
    /// together ([`Structured::wide`]): `when` is the lane's own bit, and the branch is taken
    /// when some lane's `when` holds (`execnz`, `vccnz`, SCC of a mask operation set) or
    /// when every lane's does (`execz`, `vccz`, that SCC clear), [`Structured::wave_any`].
    /// Each host wave asks its lanes and the halves exchange the answers, so both go the
    /// same way and can meet again inside the branch.
    /// SCC of a mask operation as data ([`Structured::scc_some`]): whether some lane of the
    /// console wave has its bit of the result, asked where the operation stands. The lanes
    /// that are elsewhere have no bit (the result is ANDed with EXEC or is EXEC), so with
    /// the console's waves the host wave's answer is the console's; two host waves of 32
    /// exchange theirs, which needs every lane there.
    fn scc_some(&mut self, scc: Value) -> Result<V, Why> {
        let &m = self.x.st.scc_some.get(&scc).ok_or(LANE_MASK)?;
        // (not for a console wave cut into host waves that do not exchange)
        if !self.console_lanes || self.local || self.exchange.is_none() && self.halves.is_some() {
            return Err(LANE_MASK);
        }
        let made = self.def_block.get(&scc).copied();
        let at = match made {
            None => self.s.entry,
            Some(b) if b == self.cur_ir => self.cur,
            Some(b) => self.tail[b].ok_or("a lane mask written after its use")?,
        };
        let bit = self.boolean(m, at)?;
        let (i1t, i32t) = (self.s.t.i1, self.s.t.i32);
        let some = self.s.op(at, "waveAnyTrue", Attr::NoUnwind, i1t, 113, &[bit]);
        self.s.flags |= flags::WAVE_OPS;
        if !self.exchange.as_ref().is_some_and(|e| !e.1) {
            return Ok(some);
        }
        if !made.is_none_or(|b| self.all_lanes(b)) {
            need(made.unwrap_or(0));
            return Err(DIVERGENT_MASK_EXCHANGE);
        }
        let some = self.s.m.cast(at, Cast::ZExt, some, i32t);
        let (lo, hi) = self.exchange_halves(at, some)?;
        // (the halves met: on in a new block)
        let at = if self.pairs.is_some() { self.cur } else { at };
        let both = self.s.m.bin(at, Bin::Or, lo, hi);
        let z = self.s.m.i32(0);
        Ok(self.s.m.cmp(at, pred::NE, both, z))
    }

    fn wave_wide(&mut self, b: usize, when: Bool) -> Result<V, Why> {
        const WHY: Why = "a wave-wide branch where not every lane runs";
        let any = self.x.st.wave_any.get(b).copied().flatten().ok_or("a wave-wide branch on a scalar condition")?;
        if self.x.st.host_wide.contains(&b) {
            // A loop's branch each host wave takes for itself: the host wave's own answer.
            // Its lanes then leave the loop together and are one wave behind it. A host wave
            // whose lanes are all done goes on while the other half of its console wave
            // still loops: the console would run the loop's code with those lanes off, which
            // changes nothing of theirs.
            let c = self.cur;
            let mine = self.boolean(when, c)?;
            let i1t = self.s.t.i1;
            self.s.flags |= flags::WAVE_OPS;
            let (name, code) = if any { ("waveAnyTrue", 113) } else { ("waveAllTrue", 114) };
            return Ok(self.s.op(c, name, Attr::NoUnwind, i1t, code, &[mine]));
        }
        if !self.local && self.exchange.is_none() && self.halves.is_none() && self.console_lanes && self.mask_data == MaskData::Console {
            // The host's waves are the console's: the wave's own answer. The lanes that are
            // elsewhere have no bit set, as on the console, so "some lane" needs no one but
            // the lanes here, and "every lane's bit is clear" is true of the others anyway.
            let c = self.cur;
            let mine = self.boolean(when, c)?;
            let i1t = self.s.t.i1;
            self.s.flags |= flags::WAVE_OPS;
            let (name, code) = if any { ("waveAnyTrue", 113) } else { ("waveAllTrue", 114) };
            return Ok(self.s.op(c, name, Attr::NoUnwind, i1t, code, &[mine]));
        }
        if self.local || !self.exchange.as_ref().is_some_and(|e| !e.1) {
            return Err(WHY);
        }
        if !self.all_lanes(b) {
            need(b);
            return Err(WHY);
        }
        let c = self.cur;
        let mine = self.boolean(when, c)?;
        // what the halves exchange is "some lane speaks against" either way (for `any`:
        // some lane's `when` holds; else: some lane's does not), so a half with no lane says
        // nothing
        let set = if any {
            mine
        } else {
            let t = self.s.m.bool(true);
            self.s.m.bin(c, Bin::Xor, mine, t)
        };
        let (i1t, i32t) = (self.s.t.i1, self.s.t.i32);
        let some = self.s.op(c, "waveAnyTrue", Attr::NoUnwind, i1t, 113, &[set]);
        self.s.flags |= flags::WAVE_OPS;
        let some = self.s.m.cast(c, Cast::ZExt, some, i32t);
        let (lo, hi) = self.exchange_halves(c, some)?;
        let c = self.cur;
        let both = self.s.m.bin(c, Bin::Or, lo, hi);
        let z = self.s.m.i32(0);
        Ok(self.s.m.cmp(c, if any { pred::NE } else { pred::EQ }, both, z))
    }

    /// Whether every lane runs IR block `b` (always true without `exchange`).
    fn all_lanes(&self, b: usize) -> bool {
        self.exchange.as_ref().is_none_or(|(_, _, all)| all.get(b).copied().unwrap_or(false))
    }

    /// This lane's bit of the mask `lo`, `hi` (wave64).
    fn lane_bit(&mut self, at: usize, lo: V, hi: Option<V>) -> V {
        self.s.flags |= flags::WAVE_OPS;
        let lane = if self.exchange.is_some() {
            self.console_lane()
        } else {
            self.s.op(at, "waveGetLaneIndex", Attr::ReadOnly, self.s.t.i32, 111, &[])
        };
        let (k31, k32, one, z) = (
            self.s.m.i32(31),
            self.s.m.i32(32),
            self.s.m.i32(1),
            self.s.m.i32(0),
        );
        let word = match hi {
            Some(hi) => {
                let low = self.s.m.cmp(at, pred::IULT, lane, k32);
                self.s.m.select(at, low, lo, hi)
            }
            None => lo,
        };
        let sh = self.s.m.bin(at, Bin::And, lane, k31);
        let t = self.s.m.bin(at, Bin::LShr, word, sh);
        let t = self.s.m.bin(at, Bin::And, t, one);
        self.s.m.cmp(at, pred::NE, t, z)
    }

    /// The value of the high dword of the wave64 register pair whose low
    /// dword holds `lo` (none in wave32).
    fn pair_high(&self, lo: Value) -> Option<Value> {
        if !self.x.native.wave64 {
            return None;
        }
        let p = self.x.p;
        let pick = |reg: Reg| match reg {
            Reg::S(c) => Some(Reg::S(c + 1)),
            _ => None,
        };
        if let Some(&(reg, _)) = p.inputs.iter().find(|i| i.1 == lo) {
            let h = pick(reg)?;
            return p.inputs.iter().find(|i| i.0 == h).map(|i| i.1);
        }
        if let Some(&(b, i)) = self.phi_at.get(&lo) {
            let h = pick(p.blocks[b].phis[i].reg)?;
            return p.blocks[b]
                .phis
                .iter()
                .find(|q| q.reg == h)
                .map(|q| q.value);
        }
        let b = *self.def_block.get(&lo)?;
        let inst = p.blocks[b]
            .insts
            .iter()
            .find(|i| i.writes.iter().any(|w| w.1 == lo))?;
        let &(reg, _) = inst.writes.iter().find(|w| w.1 == lo)?;
        inst.write(pick(reg)?)
    }

    fn guard(&mut self, b: usize, i: usize) -> Result<Option<V>, Why> {
        match self.x.st.guards[b][i] {
            None => Ok(None),
            Some(g) => Ok(Some(self.boolean(g, self.cur)?)),
        }
    }

    // ---- results ----

    fn set(&mut self, v: Option<Value>, val: Val) {
        if let Some(v) = v {
            self.vals.insert(v, val);
        }
    }

    /// Writes VGPR `reg` (or the SGPR of a lane read), under `guard`.
    fn write(&mut self, inst: &Inst, reg: Reg, x: V, guard: Option<V>) {
        let x = match (Self::sdwa_dst(inst), reg) {
            (Some((sel, unused)), Reg::V(_)) => self.place_bits(inst, reg, x, sel, unused),
            _ => x,
        };
        self.write_placed(inst, reg, x, guard);
    }

    /// [`Self::write`] of a dword already placed (SDWA applied).
    fn write_placed(&mut self, inst: &Inst, reg: Reg, x: V, guard: Option<V>) {
        let Some(new) = inst.write(reg) else { return };
        let x = match (guard, reg) {
            (Some(g), Reg::V(_)) => {
                let old = match inst.read(reg).map(|o| self.i32_of(o)) {
                    Some(Ok(o)) => o,
                    // The validator refuses reads of undef.
                    _ => self.s.m.i32(0),
                };
                let v = self.s.m.select(self.cur, g, x, old);
                self.s.m.tag(v, Tag::Guard);
                v
            }
            _ => x,
        };
        self.vals.insert(new, Val::I32(x));
    }

    /// The SDWA destination selection: a byte or word, and what the other
    /// bits get (0 zeros, 1 the sign above the field, 2 the old bits).
    fn sdwa_dst(inst: &Inst) -> Option<(u8, u8)> {
        let Fields::Valu(v) = &inst.fields else {
            return None;
        };
        let s = v.sdwa?;
        (s.dst_sel < 6).then_some((s.dst_sel, s.dst_unused))
    }

    /// The low byte or word of `x` placed at `sel` in VGPR `reg`.
    fn place_bits(&mut self, inst: &Inst, reg: Reg, x: V, sel: u8, unused: u8) -> V {
        let c = self.cur;
        let (width, at) = if sel < 4 {
            (8u32, 8 * u32::from(sel))
        } else {
            (16, 16 * u32::from(sel - 4))
        };
        let left = self.s.m.i32(32 - width);
        let t = self.s.m.bin(c, Bin::Shl, x, left);
        let right = self.s.m.i32(32 - width - at);
        if unused == 1 {
            // Bits below the field shift in as zeros.
            return self.s.m.bin(c, Bin::AShr, t, right);
        }
        let field = self.s.m.bin(c, Bin::LShr, t, right);
        if unused != 2 {
            return field;
        }
        let old = match inst.read(reg).map(|o| self.i32_of(o)) {
            Some(Ok(o)) => o,
            _ => self.s.m.i32(0),
        };
        let keep = self.s.m.i32(!((((1u64 << width) - 1) as u32) << at));
        let old = self.s.m.bin(c, Bin::And, old, keep);
        self.s.m.bin(c, Bin::Or, old, field)
    }

    fn write_f(&mut self, inst: &Inst, f: V, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let mut f = f;
        match v.omod {
            0 => {}
            k => {
                let factor = [1.0f32, 2.0, 4.0, 0.5][usize::from(k)];
                let c = self.s.m.f32(factor.to_bits());
                f = self.s.m.bin(self.cur, Bin::Mul, f, c);
            }
        }
        if v.clamp {
            f = self.unary(7, f);
        }
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a float result outside a VGPR");
        };
        let x = self.as_int(f);
        self.write(inst, Reg::V(reg), x, guard);
        if guard.is_none()
            && Self::sdwa_dst(inst).is_none()
            && let Some(new) = inst.write(Reg::V(reg))
        {
            self.floats.insert(new, f);
        }
        Ok(())
    }

    fn write_i(&mut self, inst: &Inst, x: V, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        if v.clamp || v.omod != 0 {
            return Err("integer output modifiers");
        }
        match v.dst {
            Some(Operand::Vector { reg, .. }) => self.write(inst, Reg::V(reg), x, guard),
            Some(Operand::Scalar { code, .. }) => self.write(inst, Reg::S(code), x, None),
            _ => return Err("a result without a register"),
        }
        Ok(())
    }

    /// Starts code only the lanes where `guard` holds run (a store under a
    /// lane guard): returns where it started and the join block.
    fn begin_guarded(&mut self, guard: Option<V>) -> Option<(usize, usize)> {
        let g = guard?;
        let (then, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(self.cur, Term::CondBr(g, then, join));
        let head = self.cur;
        self.cur = then;
        Some((head, join))
    }

    /// Ends guarded code; each (value inside, value outside) becomes a phi.
    fn end_guarded(&mut self, at: Option<(usize, usize)>, values: &[(V, V)]) -> Vec<V> {
        let Some((head, join)) = at else {
            return values.iter().map(|v| v.0).collect();
        };
        let then = self.cur;
        self.s.m.terminate(then, Term::Br(join));
        self.cur = join;
        values
            .iter()
            .map(|&(inside, outside)| {
                let ty = self.s.m.type_of(inside);
                let phi = self.s.m.phi(join, ty);
                self.s.m.set_phi(phi, vec![(inside, then), (outside, head)]);
                phi
            })
            .collect()
    }

    /// Code that depends on the lane layout: wave operations, and in compute
    /// the console's wave size (lanes are thread ids in group order there).
    /// Pixel lanes match only within a quad.
    fn cross_lane(&mut self, quad: bool) -> Result<(), Why> {
        if self.s.mesh.is_some() {
            // shortcut: no wave size for mesh shaders in SM 6.6, so host
            // lanes cannot follow the console's; emulate through group-shared
            // memory if mesh programs turn out to need these.
            return Err("a cross-lane operation in a mesh shader");
        }
        if self.s.threads.is_none() && !(quad && self.s.pixel) {
            return Err("a cross-lane operation outside compute");
        }
        debug_assert!(self.s.threads.is_none() || self.console_lanes);
        self.s.flags |= flags::WAVE_OPS;
        Ok(())
    }

    /// Component `c` of the thread id in the group. With console lanes, the
    /// thread is relabelled so that its host lane is its console lane: the
    /// flat id is the wave's first lane's, rounded down to the wave size,
    /// plus the lane index. (A bijection while each host wave holds a
    /// wave-aligned run of flat ids, as the console's waves do.)
    fn thread_id(&mut self, c: u8) -> Val {
        if !self.console_lanes || self.local_native32 {
            return self.compute_id("threadIdInGroup.i32", 95, c);
        }
        let [x, y, _] = self.s.threads.expect("compute");
        let e = self.s.entry;
        let i32t = self.s.t.i32;
        if self.halves.is_some() || self.ticket.is_some() {
            let f = self.console_thread();
            self.s.flags |= flags::WAVE_OPS;
            let (xk, yk, xy) = (self.s.m.i32(x), self.s.m.i32(y), self.s.m.i32(x * y));
            return Val::I32(match c {
                0 => self.s.m.bin(e, Bin::URem, f, xk),
                1 => {
                    let t = self.s.m.bin(e, Bin::UDiv, f, xk);
                    self.s.m.bin(e, Bin::URem, t, yk)
                }
                _ => self.s.m.bin(e, Bin::UDiv, f, xy),
            });
        }
        let flat = self.s.op(
            e,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            i32t,
            96,
            &[],
        );
        let first = self.s.op(
            e,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            i32t,
            118,
            &[flat],
        );
        let wave = self.s.wave_size.expect("set with console lanes");
        let mask = self.s.m.i32(!(wave - 1));
        let base = self.s.m.bin(e, Bin::And, first, mask);
        let lane = self.lane_index();
        let f = self.s.m.bin(e, Bin::Add, base, lane);
        self.s.flags |= flags::WAVE_OPS;
        let (xk, yk, xy) = (self.s.m.i32(x), self.s.m.i32(y), self.s.m.i32(x * y));
        Val::I32(match c {
            0 => self.s.m.bin(e, Bin::URem, f, xk),
            1 => {
                let t = self.s.m.bin(e, Bin::UDiv, f, xk);
                self.s.m.bin(e, Bin::URem, t, yk)
            }
            _ => self.s.m.bin(e, Bin::UDiv, f, xy),
        })
    }

    /// Mesh: the counts and the primitives no lane exports. The console's
    /// counts come from one lane's allocation request, which DXIL cannot
    /// express (one call, dominating every output write).
    // shortcut: the counts are the declared maxima and each lane first culls
    // its primitive (all indices 0, zero area), so primitives past the
    // program's count are culled and vertices past it unused; this costs
    // the host the unused vertex and primitive slots. Pass the program's own
    // counts if that shows in frame time.
    fn mesh_prologue(&mut self, mut mesh: super::shader::Mesh) -> Result<(), Why> {
        let threads = self.s.threads.expect("mesh")[0];
        if mesh.topology != 2 {
            return Err("a mesh shader not drawing triangles");
        }
        if threads > 128 || mesh.max_vertices > 256 || mesh.max_primitives > 256 {
            return Err("a mesh shader beyond the host's limits");
        }
        // D3D12 caps the outputs of the declared maxima at 32 KiB. Lane n
        // writes only vertex n and primitive n, so maxima past the lanes are
        // never reached: they come down to the lane count when the outputs
        // do not fit.
        use super::container::{MESH_OUTPUT_LIMIT, mesh_output_bytes};
        let (outputs, prims) = (&self.s.outputs, &self.s.prims);
        let fits = |m: super::shader::Mesh| {
            mesh_output_bytes(outputs, prims, m.max_vertices, m.max_primitives) <= MESH_OUTPUT_LIMIT
        };
        if !fits(mesh) {
            mesh.max_vertices = mesh.max_vertices.min(threads);
            mesh.max_primitives = mesh.max_primitives.min(threads);
            // shortcut: outputs past the cap even at the lane count are
            // still emitted with the lower maxima (drivers take them);
            // refuse them here if one hangs.
            // Experiment (`VICTORY_MESH_OUTPUT_STRICT=1`): they are refused.
            if !fits(mesh) && std::env::var_os("VICTORY_MESH_OUTPUT_STRICT").is_some() {
                return Err("a mesh shader whose outputs pass the host's 32 KiB");
            }
            self.s.mesh = Some(mesh);
        }
        let e = self.s.entry;
        let void = self.s.t.void;
        let (v, p) = (
            self.s.m.i32(mesh.max_vertices),
            self.s.m.i32(mesh.max_primitives),
        );
        self.s
            .op(e, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[v, p]);
        let flat = self.mesh_thread();
        let z = self.s.m.i32(0);
        // Every primitive of the declared count starts culled, also those
        // past the lanes (a count of 256 with 128 lanes): lane n culls
        // primitives n, n + lanes, ... The host draws all it was promised,
        // and one never written has whatever indices its memory held: long
        // triangles over the whole target, each pixel of them shaded.
        let passes = mesh.max_primitives.div_ceil(threads.max(1));
        for pass in 0..passes {
            let index = if pass == 0 {
                flat
            } else {
                let past = self.s.m.i32(pass * threads);
                self.s.m.bin(self.cur, Bin::Add, flat, past)
            };
            let guard = ((pass + 1) * threads > mesh.max_primitives)
                .then(|| self.s.m.cmp(self.cur, pred::IULT, index, p));
            let at = self.begin_guarded(guard);
            self.s.op(
                self.cur,
                "emitIndices",
                Attr::NoUnwind,
                void,
                169,
                &[index, z, z, z],
            );
            self.end_guarded(at, &[]);
        }
        Ok(())
    }

    /// Mesh: the thread's index in the group, which is its vertex and
    /// primitive index.
    fn mesh_thread(&mut self) -> V {
        if let Some(f) = self.flat {
            return f;
        }
        let e = self.s.entry;
        let f = self.s.op(
            e,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            self.s.t.i32,
            96,
            &[],
        );
        self.flat = Some(f);
        f
    }

    /// The console wave size.
    fn wave(&self) -> u32 {
        if self.x.native.wave64 { 64 } else { 32 }
    }

    fn lane_index(&mut self) -> V {
        if self.s.mesh.is_some() {
            // The console's lane: mesh code reads no other lanes, so host
            // waves need not match the console's.
            let f = self.mesh_thread();
            let m = self.s.m.i32(self.wave() - 1);
            return self.s.m.bin(self.s.entry, Bin::And, f, m);
        }
        self.s.op(
            self.cur,
            "waveGetLaneIndex",
            Attr::ReadOnly,
            self.s.t.i32,
            111,
            &[],
        )
    }

    /// `x` of lane `src` (in this lane's quad) through quad reads, whose
    /// lane must be a constant.
    fn quad_pick(&mut self, x: V, src: V) -> V {
        self.s.flags |= flags::WAVE_OPS;
        let c = self.cur;
        let three = self.s.m.i32(3);
        let q = self.s.m.bin(c, Bin::And, src, three);
        let mut r = x;
        for n in 0..4 {
            let kn = self.s.m.i32(n);
            let read = self.s.op(
                c,
                "quadReadLaneAt.i32",
                Attr::NoUnwind,
                self.s.t.i32,
                122,
                &[x, kn],
            );
            let is = self.s.m.cmp(c, pred::EQ, q, kn);
            r = self.s.m.select(c, is, read, r);
        }
        r
    }

    /// Whether a quad-local read takes its lane with the host's quad
    /// operations: in a pixel program always. Lanes of a quad the primitive
    /// does not cover, or that were discarded, are helpers on the host;
    /// wave reads leave those out (AMD gives 0 from them), quad reads are
    /// what reaches them.
    fn helpers_read(&self, quad: bool) -> bool {
        quad && self.s.pixel
    }

    /// `x` of the lane of this lane's quad that `lanes` names for each of
    /// the quad's four, by the host's quad operations.
    fn quad_read(&mut self, x: V, lanes: [u8; 4]) -> V {
        self.s.flags |= flags::WAVE_OPS;
        let c = self.cur;
        let i32t = self.s.t.i32;
        if lanes == [0, 1, 2, 3] {
            return x;
        }
        // One lane for all.
        if lanes.iter().all(|&l| l == lanes[0]) {
            let n = self.s.m.i32(lanes[0].into());
            return self.s.op(
                c,
                "quadReadLaneAt.i32",
                Attr::NoUnwind,
                i32t,
                122,
                &[x, n],
            );
        }
        // Else each lane's own, its neighbour across in x (1) or y (2), or
        // the diagonal one (3).
        let across = |i: usize| i as u8 ^ lanes[i];
        let mut r = None;
        for by in 0..4u8 {
            if !(0..4).any(|i| across(i) == by) {
                continue;
            }
            let read = if by == 0 {
                x
            } else {
                // QuadReadAcrossX, Y, Diagonal.
                let kind = self.s.m.i8(by - 1);
                self.s
                    .op(c, "quadOp.i32", Attr::NoUnwind, i32t, 123, &[x, kind])
            };
            r = Some(match r {
                None => read,
                Some(r) => {
                    let mut here = self.s.m.bool(false);
                    let lane = self.lane_index();
                    let three = self.s.m.i32(3);
                    let at = self.s.m.bin(c, Bin::And, lane, three);
                    for i in (0..4).filter(|&i| across(i) == by) {
                        let k = self.s.m.i32(i as u32);
                        let is = self.s.m.cmp(c, pred::EQ, at, k);
                        here = self.s.m.bin(c, Bin::Or, here, is);
                    }
                    self.s.m.select(c, here, read, r)
                }
            });
        }
        r.unwrap_or(x)
    }

    /// `x` in the first lane of this host wave where `guard` holds, and whether it has such a
    /// lane: the console reads the first lane of EXEC, and a lane that got here with EXEC clear
    /// (a guard, not a branch) is not one. With none, `x` of the wave's first lane here.
    ///
    /// A helper lane of a pixel shader takes its own value: the console's whole-quad mode has
    /// helper lanes in EXEC, so a waterfall loop serves them too, and the host's wave operations
    /// leave them out. Once only helper lanes are left in such a loop none of them ever matched:
    /// they ran to the iteration limit, and left with no sample for their quad's derivatives,
    /// along every triangle's edges (upstream #908, the fix of #1733 for this tree's form).
    fn first_lane(&mut self, x: V, guard: Option<V>) -> (V, V) {
        let (first, any) = self.first_live_lane(x, guard);
        if !self.s.pixel || !super::helper_own() {
            return (first, any);
        }
        let helper = self.helper_lane();
        let c = self.cur;
        let yes = self.s.m.bool(true);
        (self.s.m.select(c, helper, x, first), self.s.m.select(c, helper, yes, any))
    }

    /// Whether this lane of a pixel shader is a helper lane.
    fn helper_lane(&mut self) -> V {
        let i1t = self.s.t.i1;
        self.s.op(self.cur, "isHelperLane.i1", Attr::ReadOnly, i1t, 221, &[])
    }

    fn first_live_lane(&mut self, x: V, guard: Option<V>) -> (V, V) {
        let c = self.cur;
        let i32t = self.s.t.i32;
        self.s.flags |= flags::WAVE_OPS;
        let first = self.s.op(c, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[x]);
        let Some(g) = guard else {
            return (first, self.s.m.bool(true));
        };
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let r = self.s.op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[g]);
        let (lo, hi) = (self.s.m.extract(c, r, 0), self.s.m.extract(c, r, 1));
        let (z, k32) = (self.s.m.i32(0), self.s.m.i32(32));
        // FirstbitLo (dx.op 32): the lowest set bit
        let flo = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[lo]);
        let fhi = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[hi]);
        let fhi = self.s.m.bin(c, Bin::Add, fhi, k32);
        let in_lo = self.s.m.cmp(c, pred::NE, lo, z);
        let in_hi = self.s.m.cmp(c, pred::NE, hi, z);
        let any = self.s.m.bin(c, Bin::Or, in_lo, in_hi);
        let lane = self.s.m.select(c, in_lo, flo, fhi);
        // no lane in EXEC: read this lane (one that is here); the read is not used
        let me = self.s.op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let lane = self.s.m.select(c, any, lane, me);
        let at = self.read_lane(x, lane);
        (self.s.m.select(c, any, at, first), any)
    }

    fn read_lane(&mut self, x: V, lane: V) -> V {
        self.s.op(
            self.cur,
            "waveReadLaneAt.i32",
            Attr::NoUnwind,
            self.s.t.i32,
            117,
            &[x, lane],
        )
    }

    /// The float value of a register value.
    fn float_of(&mut self, v: Value) -> Result<V, Why> {
        if let Some(&f) = self.floats.get(&v) {
            return Ok(f);
        }
        let x = self.i32_of(v)?;
        Ok(self.as_float(x))
    }

    /// The values of VGPRs `reg..reg + n` as `inst` reads them.
    fn vgprs(&mut self, inst: &Inst, op: &Operand, n: u8) -> Result<Vec<V>, Why> {
        let Operand::Vector { reg, .. } = *op else {
            return Err("a vector operand");
        };
        (0..n)
            .map(|k| {
                let v = inst.read(Reg::V(reg + k)).ok_or("an unread operand")?;
                self.i32_of(v)
            })
            .collect()
    }

}

mod buffer;
mod descriptors;
mod ds_salu;
mod export;
use export::interp_mode;
mod image;
mod memory;
mod valu;
mod write_tag;
#[cfg(test)]
mod tests;
