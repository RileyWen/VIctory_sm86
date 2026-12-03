//! What goes up to copies in the card's memory goes up as it was when its
//! submission was prepared (`VICTORY_SEND_OWN`, on by default; `0`: as
//! before).
//!
//! The sends were copies out of the copies' CPU sides, which the card makes
//! when it comes to the submission. By then later submissions are prepared
//! (two frames of them with `VICTORY_RELAY`), and their refreshes have
//! written the same CPU sides: the earlier submission's shaders then read a
//! later one's bytes. For what the title's CPU writes that is as on the
//! console (it does not write what the card still reads). But the title's
//! own buffer copies are commands in its lists, and those are done by us
//! when a submission is prepared: "a value to a buffer, a draw that reads
//! it" in one submission and the same with another value in the next is
//! ordinary, and both draws read the second value.
//!
//! So each submission's bytes are taken out of the CPU sides into memory of
//! the submission's own when they are taken from the dirty lists, and the
//! card copies them from there. Runs of a few words, which a refresh that
//! sends only what changed makes many of, go as pairs of offset and value,
//! stored by one dispatch per copy; the others as a copy each.

use super::*;
use crate::shadow::Shadow;

pub(crate) fn own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_OWN").is_none_or(|v| v != "0"))
}

/// Runs up to this many bytes go as pairs.
const SHORT: usize = 256;

/// Max byte gap to coalesce between consecutive dirty runs of a CPU-only
/// (never shader-written) buffer copy (`VICTORY_SEND_MERGE_GAP`, default `256`;
/// `0` disables coalescing). Collapses fragmented 4–16B scatter writes into
/// denser runs/copies without touching any buffer that shaders may write.
fn merge_gap() -> usize {
    static GAP: OnceLock<usize> = OnceLock::new();
    *GAP.get_or_init(|| {
        std::env::var("VICTORY_SEND_MERGE_GAP")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(256)
    })
}

/// Coalesces consecutive sorted dirty ranges `(a, b)` separated by at most
/// `gap` bytes into `out`. Only safe on copies where `!shadow.ever_written()`.
pub(super) fn coalesce_dirty_runs(
    ranges: &[(usize, usize)],
    gap: usize,
    out: &mut Vec<(usize, usize)>,
) {
    out.clear();
    for &(a, b) in ranges {
        if a >= b {
            continue;
        }
        match out.last_mut() {
            Some(last) if a >= last.0 && a <= last.1.saturating_add(gap) => {
                last.1 = last.1.max(b);
            }
            _ => out.push((a, b)),
        }
    }
}

/// Whether a run of `len` bytes at offset `at` of a copy goes as pairs.
fn short(at: usize, len: usize) -> bool {
    len <= SHORT && at % 4 == 0 && len % 4 == 0
}

/// Whether a run of `len` bytes at offset `at` of a copy in the card's memory
/// is no copy command of its own, but pairs of one dispatch.
pub(crate) fn goes_as_words(at: usize, len: usize) -> bool {
    own() && short(at, len)
}

/// Whether the title's bytes that go in under flights' writes
/// (`Shadow::merge_under_writes`) go in by whole words
/// (`VICTORY_UNDER_WORDS=0`: by the bytes that changed, as before).
///
/// By bytes nearly every run (a float's three low bytes) was a copy command
/// of its own, and a submission with more than 4,096 of them stood until the
/// flights had landed: 4 to 14 ms of a steady frame (session play-1125-0203:
/// "more changed runs than a submission sends up"), for some 20 KB. Whole
/// words are pairs of one dispatch, and are not counted.
///
/// A word is taken to be the title's or the shaders', not shared: where the
/// title changed a byte of a word of which a flight's shader writes another
/// byte, that byte is as it was before the flight. The landing rests on the
/// same ([`crate::shadow::exact_back`]).
pub(crate) fn words_under() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| own() && std::env::var_os("VICTORY_UNDER_WORDS").is_none_or(|v| v != "0"))
}

const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2(at + id.x * 8u);
    card.Store(p.x, p.y);
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = compile(SCATTER, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
        // SAFETY: the code lives through the calls; the root signature is
        // inside it.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .ok()?;
            name(&pso, || "victory: changed words sent to the card".into());
            Some(Pass { root, pso })
        }
    })
    .as_ref()
}

/// Memory a submission's sends come from, mapped.
pub(super) struct Memory {
    buffer: ID3D12Resource,
    data: usize,
    gpu: u64,
    size: u64,
}

// SAFETY: a D3D12 object (free-threaded) and its mapping, with one owner.
unsafe impl Send for Memory {}

/// What submissions that have run gave back.
static SPARE: Mutex<Vec<Memory>> = Mutex::new(Vec::new());

/// At most this much is kept (of the card's memory, with [`on_card`]).
fn kept() -> u64 {
    if on_card() { 256 << 20 } else { 768 << 20 }
}

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`VICTORY_SEND_BAR=1`): the copies on the card's drawing queue, which
/// nothing overlaps, then cross no bus. In a captured frame they took 5.4 ms of
/// the card's 30 (342 copies), and take 0.4 this way; but filling it takes the
/// submitting thread 8-9 ms a frame instead of 3 (73-93 MB, run card-3 against
/// card-1), so it is a loss while the card waits for that thread: off by
/// default.
fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_BAR").is_some_and(|v| v == "1"))
}

fn memory(host: &Host, size: u64) -> Option<Memory> {
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let fit = spare.iter().enumerate().filter(|(_, m)| m.size >= size).min_by_key(|(_, m)| m.size).map(|(i, _)| i);
        if let Some(i) = fit {
            return Some(spare.swap_remove(i));
        }
    }
    // By doubles, so that the next of about this size finds it: what
    // submissions send differs from frame to frame.
    let size = size.max(8 << 20).next_power_of_two();
    let mapped = if on_card() { host.mapped_card_buffer(size, false) } else { None };
    let (buffer, data) = match mapped {
        Some(made) => made,
        None => host.upload_buffer(size)?,
    };
    name(&buffer, || "bytes a submission sends up".into());
    // SAFETY: live upload buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    Some(Memory {
        buffer,
        data: data as usize,
        gpu,
        size,
    })
}

/// The submission has run.
pub(super) fn give_back(memory: Memory) {
    let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    spare.push(memory);
    spare.sort_by_key(|m| std::cmp::Reverse(m.size));
    while spare.iter().map(|m| m.size).sum::<u64>() > kept() {
        spare.remove(0);
    }
}

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// One copy's sends: ranges copied (offset in the copy, in the memory,
/// bytes), and its pairs (where in the memory, how many).
struct Copy {
    runs: Vec<(usize, u64, usize)>,
    pairs: (u64, u32),
}

/// Where a submission's bytes are taken to.
pub(super) struct Own {
    memory: Memory,
    copies: Vec<Copy>,
}

/// Runs whose pairs are one piece of work (smaller chunks let submissions with
/// 1k-2k short runs fan out WC scatter packing across `wide` workers).
const RUNS_AT_A_TIME: usize = 512;

/// Number of `[offset, word]` pairs staged in L1 cache before flushing to
/// Write-Combined upload memory (`256 * 8 = 2 KiB`, 32 cache lines).
const WC_STAGE_PAIRS: usize = 256;

#[repr(align(64))]
struct WcStage([[u32; 2]; WC_STAGE_PAIRS]);

/// Packs `(offset, word)` pairs from `from` for each `(a, b)` in `short_runs`
/// into an L1-resident staging buffer and flushes in 2 KiB sequential bursts
/// to Write-Combined upload memory at `dst`.
///
/// # Safety
/// Every `(a, b)` must lie within readable memory starting at `from` with
/// `a % 4 == 0` and `(b - a) % 4 == 0`, and `dst` must have writable room for
/// `sum((b - a) / 4)` `[u32; 2]` pairs.
unsafe fn pack_pairs_wc(from: usize, short_runs: &[(usize, usize)], mut dst: *mut [u32; 2]) {
    let mut stage = WcStage([[0, 0]; WC_STAGE_PAIRS]);
    let mut filled = 0usize;
    for &(a, b) in short_runs {
        let mut offset = a;
        while offset < b {
            // SAFETY: caller guarantees `from + offset` is readable for 4 bytes.
            let word = unsafe { ((from + offset) as *const u32).read_unaligned() };
            stage.0[filled] = [offset as u32, word];
            filled += 1;
            if filled == WC_STAGE_PAIRS {
                // SAFETY: caller guarantees `dst` has room for all pairs.
                unsafe {
                    std::ptr::copy_nonoverlapping(stage.0.as_ptr(), dst, WC_STAGE_PAIRS);
                    dst = dst.add(WC_STAGE_PAIRS);
                }
                filled = 0;
            }
            offset += 4;
        }
    }
    if filled > 0 {
        // SAFETY: caller guarantees `dst` has room for remaining `filled` pairs.
        unsafe { std::ptr::copy_nonoverlapping(stage.0.as_ptr(), dst, filled) };
    }
}

/// Takes what `dirty` sends up out of the CPU sides (including pre-packed
/// `[offset, u32]` scatter pairs emitted directly during AVX2 diff passes).
pub(super) fn take(host: &Host, dirty: &[crate::shadow::CardDirtyEntry]) -> Option<Own> {
    thread_local! {
        static SCRATCH: std::cell::Cell<(
            Vec<(usize, usize)>,
            Vec<(usize, usize, usize, u64)>,
            Vec<(usize, usize)>,
        )> = const { std::cell::Cell::new((Vec::new(), Vec::new(), Vec::new())) };
    }
    let began = std::time::Instant::now();
    pass(host)?;
    // Runs of whole words of the copy: only those are pairs. (A byte beside
    // them in a word may be the card's.)
    let (mut short_runs_pool, mut pending_work, mut merged_ranges) = SCRATCH.take();
    short_runs_pool.clear();
    pending_work.clear();
    let gap = merge_gap();
    let mut at = 0u64;
    let mut copies = Vec::with_capacity(dirty.len());
    let mut prepacked_moves: Vec<(usize, u64, usize)> = Vec::new();
    let mut total_move_bytes = 0u64;
    let mut total_move_runs = 0u64;
    let mut total_words = 0u64;
    for entry in dirty {
        let shadow = &entry.shadow;
        let ranges = &entry.ranges;
        let pre_pairs = &entry.pairs;
        let mut runs = Vec::new();
        let short_start = short_runs_pool.len();
        let mut legacy_words = 0usize;
        let effective: &[(usize, usize)] = if gap > 0 && ranges.len() > 1 && !shadow.ever_written() {
            coalesce_dirty_runs(ranges, gap, &mut merged_ranges);
            &merged_ranges
        } else {
            ranges
        };
        for &(a, b) in effective {
            let len = b - a;
            if short(a, len) {
                short_runs_pool.push((a, b));
                legacy_words += len / 4;
            } else {
                runs.push((a, at, len));
                total_move_bytes += len as u64;
                at += (len as u64).next_multiple_of(16);
            }
        }
        let pre_words = pre_pairs.len();
        let words = pre_words + legacy_words;
        total_move_runs += runs.len() as u64;
        total_words += words as u64;
        let pairs_at = at;
        copies.push(Copy { runs, pairs: (pairs_at, words as u32) });
        if pre_words > 0 {
            // Contiguous pre-packed `[u32; 2]` stream copied directly into WC upload memory.
            prepacked_moves.push((pre_pairs.as_ptr() as usize, pairs_at, pre_words * 8));
        }
        if legacy_words > 0 {
            let from = shadow.card_data() as usize;
            let short_end = short_runs_pool.len();
            let mut chunk_off = pairs_at + pre_words as u64 * 8;
            let mut pos = short_start;
            while pos < short_end {
                let end = (pos + RUNS_AT_A_TIME).min(short_end);
                let chunk_words: usize = short_runs_pool[pos..end].iter().map(|&(a, b)| (b - a) / 4).sum();
                if chunk_words > 0 {
                    pending_work.push((from, pos, end, chunk_off));
                    chunk_off += chunk_words as u64 * 8;
                }
                pos = end;
            }
        }
        if words > 0 {
            at += (words as u64 * 8).next_multiple_of(16);
        }
    }
    if at == 0 {
        SCRATCH.set((short_runs_pool, pending_work, merged_ranges));
        return None;
    }
    let Some(memory) = memory(host, at) else {
        SCRATCH.set((short_runs_pool, pending_work, merged_ranges));
        return None;
    };
    let mut moves: Vec<(usize, usize, usize)> =
        Vec::with_capacity(total_move_runs as usize + prepacked_moves.len());
    for (entry, copy) in dirty.iter().zip(&copies) {
        if !copy.runs.is_empty() {
            let from = entry.shadow.card_data() as usize;
            moves.extend(copy.runs.iter().map(|&(a, to, n)| (from + a, memory.data + to as usize, n)));
        }
    }
    for (src, to, n) in prepacked_moves {
        moves.push((src, memory.data + to as usize, n));
    }
    // Run scatter-pair packing and bulk upload copies in a single `wide`
    // dispatch wave (they write strictly disjoint ranges of `memory.data`) so
    // the submitting thread pays one barrier instead of two. Keep
    // `short_runs_pool` alive on the stack across synchronous `copy_all_with`
    // so its heap capacity stays warm in `SCRATCH` instead of moving into an
    // `Arc` and reallocating from zero on every submission.
    let mut pack_jobs: Vec<Box<dyn FnOnce() + Send>> = Vec::with_capacity(pending_work.len());
    if !pending_work.is_empty() {
        let base_dst = memory.data;
        if pending_work.len() == 1 && moves.is_empty() {
            let (from, pos, end, off) = pending_work[0];
            let to = (base_dst + off as usize) as *mut [u32; 2];
            // SAFETY: inside the copy's mapping and `memory.data` (disjoint).
            unsafe { pack_pairs_wc(from, &short_runs_pool[pos..end], to) };
        } else {
            let runs_ptr = short_runs_pool.as_ptr() as usize;
            let runs_len = short_runs_pool.len();
            for &(from, pos, end, off) in &pending_work {
                debug_assert!(pos <= end && end <= runs_len);
                pack_jobs.push(Box::new(move || {
                    let to = (base_dst + off as usize) as *mut [u32; 2];
                    // SAFETY: `short_runs_pool` stays live and immutable on
                    // the caller's stack until `copy_all_with` joins all
                    // workers; `from` and `to` point into disjoint live regions.
                    unsafe {
                        let runs = std::slice::from_raw_parts(
                            (runs_ptr as *const (usize, usize)).add(pos),
                            end - pos,
                        );
                        pack_pairs_wc(from, runs, to);
                    }
                }));
            }
        }
    }
    STATS[0].fetch_add(total_move_bytes, Ordering::Relaxed);
    STATS[1].fetch_add(total_move_runs, Ordering::Relaxed);
    STATS[2].fetch_add(total_words, Ordering::Relaxed);
    if !moves.is_empty() || !pack_jobs.is_empty() {
        crate::shadow::copy_all_with(moves, pack_jobs);
    }
    SCRATCH.set((short_runs_pool, pending_work, merged_ranges));
    STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    Some(Own { memory, copies })
}

impl Own {
    /// Records the sends into `list`; the copies that `looked` says are in
    /// `COPY_DEST`, the others in the common state. Those with a "before" are
    /// left readable by compute shaders.
    ///
    /// # Safety
    /// An open list of ours, whose compute state is set anew behind this.
    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[crate::shadow::CardDirtyEntry],
        looked: impl Fn(&Shadow) -> bool,
        skip_hash: impl Fn(&Shadow) -> bool,
    ) {
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        let (mut first, mut last) = (Vec::new(), Vec::new());
        for (entry, copy) in dirty.iter().zip(&self.copies) {
            let shadow = &entry.shadow;
            for &(a, from, n) in &copy.runs {
                // SAFETY: the caller's; live buffers, ranges inside them.
                unsafe { list.CopyBufferRegion(&shadow.buffer, a as u64, &self.memory.buffer, from, n as u64) };
            }
            let mut state = (looked(shadow) || !copy.runs.is_empty()).then_some(dest);
            if copy.pairs.1 > 0 {
                if let Some(was) = state {
                    first.push(transition(&shadow.buffer, was, write));
                }
                state = Some(write);
            }
            let hashed = shadow.card_before_gpu().is_some() && !skip_hash(shadow);
            if let Some(was) = state
                && hashed
                && (!copy.runs.is_empty() || copy.pairs.1 > 0)
            {
                last.push(transition(&shadow.buffer, was, read));
            }
        }
        // SAFETY: the caller's; live objects.
        unsafe {
            if !first.is_empty() {
                list.ResourceBarrier(&first);
            }
            if let Some(pass) = pass(host)
                && self.copies.iter().any(|c| c.pairs.1 > 0)
            {
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(&pass.pso);
                list.SetComputeRootShaderResourceView(1, self.memory.gpu);
                for (entry, copy) in dirty.iter().zip(&self.copies).filter(|(_, c)| c.pairs.1 > 0) {
                    let shadow = &entry.shadow;
                    list.SetComputeRootUnorderedAccessView(2, shadow.buffer_gpu());
                    const MOST: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                    let (at, words) = copy.pairs;
                    let mut done = 0;
                    while done < words {
                        let n = (words - done).min(MOST);
                        let constants = [at as u32 + done * 8, n];
                        list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                        list.Dispatch(n.div_ceil(64), 1, 1);
                        done += n;
                    }
                }
            }
            if !last.is_empty() {
                list.ResourceBarrier(&last);
            }
        }
    }

    /// The memory, to be kept until the submission has run.
    pub(super) fn memory(self) -> Memory {
        self.memory
    }
}

#[cfg(test)]
mod wc_stage_tests {
    use super::pack_pairs_wc;

    #[test]
    fn pack_pairs_wc_matches_scalar_across_stage_boundaries() {
        let words: Vec<u32> = (0..1024u32).map(|i| i.wrapping_mul(0x9E37_79B9) ^ 0xA5A5_5A5A).collect();
        let src_bytes: &[u8] = unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), words.len() * 4) };
        let from = src_bytes.as_ptr() as usize;

        for total_words in [0usize, 1, 7, 255, 256, 257, 512, 600] {
            // Split into mixed short runs of 1..=16 words with gaps.
            let mut runs = Vec::new();
            let mut expected = Vec::with_capacity(total_words);
            let mut w_idx = 0usize;
            let mut count = 0usize;
            let mut step = 1usize;
            while count < total_words {
                let take = step.min(total_words - count);
                let a = w_idx * 4;
                let b = (w_idx + take) * 4;
                runs.push((a, b));
                for k in 0..take {
                    expected.push([((w_idx + k) * 4) as u32, words[w_idx + k]]);
                }
                w_idx += take + 1; // leave a 4-byte gap
                count += take;
                step = (step % 13) + 1;
            }
            let mut out = vec![[0u32; 2]; total_words];
            unsafe { pack_pairs_wc(from, &runs, out.as_mut_ptr()) };
            assert_eq!(out, expected, "mismatch for total_words={total_words}");
        }
    }

    #[test]
    fn coalesce_dirty_runs_merges_small_gaps_only() {
        let mut out = Vec::new();
        let input = [(0, 4), (8, 12), (44, 48), (120, 136), (140, 144)];
        super::coalesce_dirty_runs(&input, 32, &mut out);
        // 0..4 + 8..12 (gap 4 <= 32) + 44..48 (gap 32 <= 32) -> 0..48;
        // 120..136 + 140..144 (gap 4 <= 32) -> 120..144.
        assert_eq!(out, vec![(0, 48), (120, 144)]);

        super::coalesce_dirty_runs(&input, 0, &mut out);
        assert_eq!(out, input);
    }
}
