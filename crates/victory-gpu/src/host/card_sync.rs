use super::*;

/// What the host keeps for copies in the card's own memory
/// ([`crate::shadow::cards`]): three lists of ours and the compare.
pub(super) struct CardWork {
    /// Before a submission's lists: what changed on the copies' CPU side
    /// goes to their card side. Those not in use: a plan takes one and
    /// gives it back when its submission has run (`Host::card_done`), so
    /// that submissions sent ahead ([`late`]) each have their own.
    /// `(prelude, already_open)`: `card_done` pre-resets idle lists off the
    /// submitting thread so `card_before` skips `allocator.Reset()` + `list.Reset()`.
    pub(super) sync: Vec<(Prelude, bool)>,
    /// After them, in the same submission: the compare of the declared
    /// ranges with their bytes from before. As `sync`.
    pub(super) check: Vec<(Prelude, bool)>,
    /// After it ran: the pieces that differ come down.
    pub(super) fetch: Prelude,
    pub(super) root: ID3D12RootSignature,
    pub(super) pso: ID3D12PipelineState,
    /// One dword per piece compared, odd where the piece differs: PC
    /// memory, mapped (buffer, mapping, bytes).
    pub(super) differs: (ID3D12Resource, usize, u64),
    /// Cached GPU virtual address of `differs.0`.
    pub(super) differs_gpu: u64,
    /// Where the pieces that differ are fetched to: PC memory, mapped.
    pub(super) fetched: Option<(ID3D12Resource, usize, u64)>,
    /// The dwords of `differs` taken by plans whose results were not read
    /// yet.
    pub(super) taken: u32,
    /// Plans made and not done with (`Host::card_done`).
    pub(super) out: u32,
}

// SAFETY: D3D12 objects (free-threaded) and persistent mappings, used only
// under the submission lock.
unsafe impl Send for CardWork {}

pub(super) static CARD_WORK: Mutex<Option<CardWork>> = Mutex::new(None);

/// Whether `relay_land` batches `release_tables` across all landed flights
/// under a single `SHADER_HEAPS` + `HostHeap` lock cycle
/// (`VICTORY_LAND_BATCH_RELEASE=0` restores per-list release).
fn land_batch_release() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_BATCH_RELEASE").is_none_or(|v| v != "0"))
}

/// The compare of a declared range of a copy in the card's memory with
/// its bytes from before, one group per 64 KiB piece (cut at multiples of
/// 64 KiB of title memory, as `Shadow::card_piece` cuts them): `differs`
/// gets a dword per piece, odd where a byte differs. The offsets are widened
/// to 16 bytes; buffers are multiples of 64 KiB, and a piece flagged for a
/// byte just outside the range costs a fetch that finds nothing.
///
/// A piece's 64 threads walk it side by side, each every 64th 16 bytes, and
/// one of them hashes their 64 hashes: 64 steps after one another. One thread
/// walked the piece before, 4,096 steps; the passes took 24.8 ms of a frame's
/// 82 on the card (capture replay1, 405 of them), most of it waiting for
/// those steps.
pub(crate) const CARD_COMPARE: &str = r#"
#define RS "RootConstants(num32BitConstants=6, b0), SRV(t0), UAV(u0), UAV(u1)"
cbuffer Span : register(b0) {
    uint first;    // the first piece
    uint skew;     // where the copy starts in its piece 0
    uint size;     // the copy's buffer, in bytes (a multiple of 64 KiB)
    uint pieces;
    uint out_at;   // the first piece's dword in `differs`, in bytes
    uint compare;  // 0: the hashes are stored; else compared with those stored (2: and then stored)
};
ByteAddressBuffer now : register(t0);
// 16 bytes per piece of the copy: the hash of its bytes when they were
// last sent up (or hashed whole, the first time).
RWByteAddressBuffer hashes : register(u0);
RWByteAddressBuffer differs : register(u1);
groupshared uint4 parts[64];
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_GroupID, uint thread : SV_GroupIndex) {
    uint piece = first + id.x;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu) + thread;
    uint at = lo + thread * 16u;
    // Eight loads at once: one after the other, each waits for memory.
    [loop]
    for (; at + 7168u < hi; at += 8192u) {
        uint4 v0 = now.Load4(at + 0u);
        uint4 v1 = now.Load4(at + 1024u);
        uint4 v2 = now.Load4(at + 2048u);
        uint4 v3 = now.Load4(at + 3072u);
        uint4 v4 = now.Load4(at + 4096u);
        uint4 v5 = now.Load4(at + 5120u);
        uint4 v6 = now.Load4(at + 6144u);
        uint4 v7 = now.Load4(at + 7168u);
        h = (h ^ v0) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v1) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v2) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v3) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v4) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v5) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v6) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v7) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    [loop]
    for (; at < hi; at += 1024u) {
        h = (h ^ now.Load4(at)) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    parts[thread] = h;
    GroupMemoryBarrierWithGroupSync();
    if (thread != 0u) return;
    h = parts[0];
    [loop]
    for (uint i = 1u; i < 64u; ++i) {
        h = (h ^ parts[i]) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    if (compare != 0u) {
        // The flag, and above it 31 bits of the hash (`torn`).
        uint folded = h.x ^ (h.y * 3u) ^ (h.z * 5u) ^ (h.w * 7u);
        differs.Store(out_at + id.x * 4u, (folded << 1u) | (any(h != hashes.Load4(piece * 16u)) ? 1u : 0u));
        // With the copy-back on its own thread: the next compare of the
        // piece finds what is written from here on.
        if (compare == 2u) hashes.Store4(piece * 16u, h);
    } else {
        hashes.Store4(piece * 16u, h);
    }
}
"#;

/// The hash [`CARD_COMPARE`] gives of a piece with its flag.
#[cfg(test)]
pub(crate) fn piece_hash(bytes: &[u8]) -> u32 {
    torn::hash(bytes)
}

/// One pass of [`CARD_COMPARE`] over a span's pieces, into `differs` from
/// dword `at` on (`mode` as the shader's `compare`): a group per piece, in
/// parts a dispatch can hold.
///
/// # Safety
/// The list is open with the compare's root signature, pipeline and buffers
/// set, and the pieces lie in the buffer.
pub(super) unsafe fn card_pass(list: &ID3D12GraphicsCommandList, span: &crate::shadow::CardSpan, size: u32, at: u32, mode: u32) {
    const MOST: u32 = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
    let mut done = 0;
    while done < span.pieces {
        let n = (span.pieces - done).min(MOST);
        let constants = [span.first + done, span.skew, size, n, (at + done) * 4, mode];
        // SAFETY: the caller's.
        unsafe {
            list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
            list.Dispatch(n, 1, 1);
        }
        done += n;
    }
}

/// Whether the pieces hashed again after ranges were sent up to a copy in
/// the card's memory are hashed in runs of pieces that touch, each piece
/// once (`VICTORY_CARD_REHASH_RUNS=1`; off by default), and not in a pass
/// per range sent up.
///
/// These passes are ours, they run on the card before every submission's
/// lists: a pass takes the time of one piece however few its pieces are.
/// Run 102 sent up 514 ranges a frame: 514 such passes. The same pieces are hashed either way;
/// a piece hashed when it need not be, or not hashed when it should, costs
/// a fetch that finds nothing and loses no shader write.
pub(super) fn rehash_runs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_REHASH_RUNS").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line, of our own passes over copies in the
/// card's memory: hash passes after ranges were sent up, the pieces they
/// hashed, and compare passes after the lists.
pub(super) static CARD_PASSES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Sub-stage nanosecond split inside `Host::card_before`:
/// `[0]=card_dirty, [1]=send::take, [2]=sync_record+exec, [3]=plan+check`.
pub(super) static CARD_BEFORE_NS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether what shaders wrote to copies in the card's memory is merged
/// into title memory on several threads (`VICTORY_WIDE_MERGE=1`; off by
/// default). The pieces the card's compare found differing come down in
/// one fetch and were then merged one after the other on the thread that
/// settles: about 630 pieces and 40 MB a frame (run 104), each compared
/// with the copy's CPU side byte by byte and put into title memory through
/// the kernel. A piece is its own bytes of its copy and of title memory,
/// so eight threads take an eighth of them each. (Not with [`relay`], whose
/// landings do not come here: `crate::land` has threads of its own.)
pub(super) fn wide_merge() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_MERGE").is_some_and(|v| v == "1"))
}

/// One declared range of a copy in the card's memory, in a submission.
pub(super) struct CardRange {
    pub(super) shadow: std::sync::Arc<crate::shadow::Shadow>,
    /// As declared (title addresses), for the statistics.
    pub(super) declared: (usize, usize),
    pub(super) span: crate::shadow::CardSpan,
    /// Its first piece's dword in the compare's results.
    pub(super) at: u32,
    /// Whether the card compares it; else every piece is fetched (unless `tagged`).
    pub(super) compared: bool,
    /// Base piece index in `write_tag` (`0` = not tagged; non-zero when
    /// shader write-tagging covers this range).
    pub(super) tag_base: u32,
    /// Looked at by `crate::picked`, and not declared: what is found changed
    /// there was written through a view nobody declared. Not landed.
    pub(super) picked: bool,
}

impl CardPlan {
    /// Whether `tag_slot` was written by either a write-tagged shader in this
    /// submission (`DIRTY_TAGS[tag_slot] >= tag_min_stamp`) or a non-shader
    /// GPU buffer copy (`card_steps` / `place_copy`) recorded in this submission.
    #[inline]
    pub(super) fn is_tag_dirty(&self, tags: &[u32], tag_slot: u32) -> bool {
        tags.get(tag_slot as usize).is_some_and(|&s| s >= self.tag_min_stamp)
            || (!self.card_copied.is_empty() && self.card_copied.binary_search(&tag_slot).is_ok())
    }

    /// `crate::picked` is told where what it looked at changed, by the
    /// compare's results (or `DIRTY_TAGS` when write-tagging replaces compare).
    pub(super) fn picked_found(&self, differs: &[u32], tags: &[u32]) {
        for r in self.ranges.iter().filter(|r| r.picked) {
            let changed = (0..r.span.pieces).find(|p| {
                if r.compared {
                    differs.get((r.at + p) as usize).is_some_and(|&d| torn::flagged(d))
                } else if r.tag_base != 0 && self.tag_min_stamp != 0 {
                    self.is_tag_dirty(tags, r.tag_base + r.span.first + p)
                } else {
                    false
                }
            });
            if let Some(p) = changed {
                crate::picked::found(&r.shadow, r.shadow.card_piece(&r.span, p).0);
            }
        }
    }
}

/// Whether untagged shaders in a joined submission are isolated to only the
/// `Shadow` buffers declared as `Step::GpuWrite` on untagged lists (plus any
/// conservatively tracked `picked` ranges), instead of forcing legacy
/// `card_pass` comparison for every buffer in the entire submission.
/// Set `VICTORY_WRITE_TAG_ISOLATE=0` to restore submission-wide fallback.
pub(super) fn isolate_untagged_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_WRITE_TAG_ISOLATE").map(|v| v != "0").unwrap_or(true))
}

/// Collects the set of `Shadow` pointer identities that may be written by an
/// untagged shader in `runs`. When `isolate` is false, only reports whether
/// any list in `runs` had an untagged write without scanning deferred steps.
fn collect_untagged_shadows(
    runs: &[&HostList],
    picked_written: &[crate::picked::Range],
    looked: &[&crate::picked::Range],
    isolate: bool,
) -> (bool, Option<std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>>) {
    use std::sync::Arc;
    let mut any_untagged = false;
    let mut set: Option<std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>> = None;
    for &list in runs {
        if !list.has_untagged_write() {
            continue;
        }
        any_untagged = true;
        if !isolate {
            return (true, None);
        }
        let deferred = list.deferred();
        let untagged = set.get_or_insert_with(Default::default);
        for step in &deferred.copies {
            if let Step::GpuWrite(shadow, _, _) = step {
                untagged.insert(Arc::as_ptr(shadow) as usize);
            }
        }
    }
    if any_untagged && isolate {
        if !picked_written.is_empty() || !looked.is_empty() {
            let untagged = set.get_or_insert_with(Default::default);
            for (shadow, _, _) in picked_written {
                untagged.insert(Arc::as_ptr(shadow) as usize);
            }
            for (shadow, _, _) in looked {
                untagged.insert(Arc::as_ptr(shadow) as usize);
            }
        }
    }
    (any_untagged, set)
}

#[inline]
fn range_tag_decision(skip_compare: bool, tag_min_stamp: u32, raw_tag_base: u32, is_untagged: bool) -> (u32, bool) {
    let tag_base = if tag_min_stamp != 0 && !is_untagged { raw_tag_base } else { 0 };
    let use_tag_only = skip_compare && tag_base != 0;
    (tag_base, use_tag_only)
}

/// What a submission does for copies in the card's memory.
pub(super) struct CardPlan {
    pub(super) ranges: Vec<CardRange>,
    /// The compare, run after the submission's lists.
    pub(super) check: Option<ID3D12CommandList>,
    /// The copies whose card side was brought up to date, alive until the
    /// submission has run.
    pub(super) _synced: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    /// The lists of ours the plan recorded (whether the compare, the
    /// list), given back by `Host::card_done`.
    pub(super) lists: Vec<(bool, Prelude)>,
    /// With [`relay`]: the number of the send to copies in the card's memory
    /// that the submission ran behind ([`QUEUE_ORDER`]).
    pub(super) sent_as: u64,
    /// With [`write_tag`]: minimum `HostList::write_tag_stamp` across all
    /// lists in this submission (`0` when write-tagging is inactive or any
    /// list recorded an untagged shader).
    pub(super) tag_min_stamp: u32,
    /// Sorted, deduplicated `DIRTY_TAGS` slot indices dirtied by non-shader
    /// GPU buffer copies (`card_steps` / `place_copy`) in this submission.
    pub(super) card_copied: Vec<u32>,
    /// With [`upcheck`]: the look at what it sent up.
    pub(super) looks: Option<upcheck::Looks>,
    /// With [`send`]: the memory its sends come from.
    pub(super) sends: Option<send::Memory>,
}

impl Host {
    /// Whether the host has what copies in the card's memory need (three
    /// lists and the compare); made at the first ask. A copy goes to the
    /// card's memory only if it has.
    pub(crate) fn card_ready(&self) -> bool {
        static READY: OnceLock<bool> = OnceLock::new();
        *READY.get_or_init(|| match self.make_card_work() {
            Ok(work) => {
                *CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()) = Some(work);
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no host copies in the card's memory: the compare could not be made");
                false
            }
        })
    }

    pub(super) fn make_card_work(&self) -> windows::core::Result<CardWork> {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: the source and names live through the call; the out
        // pointer is ours.
        unsafe {
            D3DCompile(
                CARD_COMPARE.as_ptr().cast(),
                CARD_COMPARE.len(),
                windows::core::s!("card compare"),
                None,
                None,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
                0,
                0,
                &mut code,
                None,
            )?;
        }
        let code = code.ok_or_else(windows::core::Error::empty)?;
        let list = || self.make_prelude().ok_or_else(windows::core::Error::empty);
        // A megabyte of results: 262,144 pieces, 16 GB of declared ranges
        // in one submission.
        const RESULTS: u64 = 1 << 20;
        let (differs, data) = self.shared_buffer(RESULTS).ok_or_else(windows::core::Error::empty)?;
        name(&differs, || "card compare results".into());
        // SAFETY: the blob's own bytes; the root signature is inside the
        // shader.
        unsafe {
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let root: ID3D12RootSignature = self.device.CreateRootSignature(0, bytes)?;
            let pso: ID3D12PipelineState = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })?;
            #[cfg(feature = "diagnostics")]
            name(&pso, || crate::replay::play::COMPARE.into());
            let differs_gpu = differs.GetGPUVirtualAddress();
            Ok(CardWork {
                sync: vec![(list()?, false)],
                check: vec![(list()?, false)],
                fetch: list()?,
                root,
                pso,
                differs: (differs, data as usize, RESULTS),
                differs_gpu,
                fetched: None,
                taken: 0,
                out: 0,
            })
        }
    }

    /// Before a submission's lists run, for copies in the card's memory
    /// ([`crate::shadow::cards`]): what changed on their CPU side since
    /// the last submission goes to their card side (a list of ours, run
    /// now; the submission's lists follow it on the queue), and the ranges
    /// this submission's shaders may write get a compare to run after its
    /// lists. `None` if there is nothing to do.
    ///
    /// `flown`: the submission is sent ahead with [`relay`]. Its compare
    /// then stores the hashes it makes (see [`flagged_pieces`] and
    /// `relay`).
    /// `picked`: ranges that may be written too, and ranges to look at
    /// (`crate::picked`).
    pub(super) fn card_before(&self, runs: &[&HostList], declared: &[Declared], picked: &crate::picked::Ranges, flown: bool) -> Option<CardPlan> {
        use std::sync::Arc;
        if !crate::shadow::cards() {
            return None;
        }
        // The ranges this submission's shaders may write, per copy.
        let declared: Vec<Declared> = declared.iter().filter(|(shadow, _)| shadow.carded()).cloned().collect();
        let declared = if crate::picked::lands() { crate::picked::with(declared, &picked.written) } else { declared };
        // (Of a copy with a declared range here, that says it.)
        let looked: Vec<&crate::picked::Range> =
            picked.looked.iter().filter(|l| !declared.iter().any(|(s, _)| Arc::ptr_eq(s, &l.0))).collect();
        // With the relay: the order of the queue is held from here until
        // what is taken is on the queue, and the taking is numbered.
        let mut order = relay().then(|| QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        let sent_as = match order.as_mut() {
            Some(order) => {
                **order += 1;
                **order
            }
            None => 0,
        };
        let t_dirty = std::time::Instant::now();
        let gathering = crate::timeline::span("copies in the card's memory: what changed");
        let mut dirty = crate::shadow::card_dirty(sent_as);
        gathering.end();
        CARD_BEFORE_NS[0].fetch_add(t_dirty.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if declared.is_empty() && dirty.is_empty() && looked.is_empty() {
            return None;
        }
        let isolate = isolate_untagged_writes();
        let (any_untagged, untagged_shadows) = collect_untagged_shadows(
            runs,
            if crate::picked::lands() { &picked.written } else { &[] },
            &looked,
            isolate,
        );
        let shadow_is_untagged = |shadow: &crate::shadow::Shadow| -> bool {
            if !any_untagged {
                return false;
            }
            if !isolate {
                return true;
            }
            untagged_shadows
                .as_ref()
                .is_some_and(|set| set.contains(&(std::ptr::from_ref(shadow) as usize)))
        };
        let can_tag = write_tag::active()
            && !upcheck::on()
            && !torn::on()
            && (isolate || !any_untagged);
        let tag_min_stamp = if can_tag {
            runs.iter().map(|l| l.write_tag_stamp()).filter(|&s| s != 0).min().unwrap_or(0)
        } else {
            0
        };
        let skip_compare = write_tag::replaces_compare() && tag_min_stamp != 0;
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let work = work.as_mut()?;
        // A copy whose shader writes are declared for the first time gets
        // its bytes from before, whole. Lazily allocate `whole` and `dirty_ptrs`
        // since steady-state frames rarely create a new `before` buffer.
        let mut whole: Option<std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>> = None;
        let mut dirty_ptrs: Option<std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>> = None;
        for shadow in declared.iter().map(|d| &d.0).chain(looked.iter().map(|l| &l.0)) {
            if skip_compare && shadow.tag_base() != 0 && !shadow_is_untagged(shadow) {
                continue;
            }
            if shadow.card_make_before(|size| {
                let before = self.uav_buffer(crate::shadow::card_hash_bytes(size))?;
                name(&before, || "title buffer on the card, hashes of its pieces".into());
                Some(before)
            }) {
                let ptr = Arc::as_ptr(shadow) as usize;
                whole.get_or_insert_with(Default::default).insert(ptr);
                let ptrs = dirty_ptrs.get_or_insert_with(|| dirty.iter().map(|e| Arc::as_ptr(&e.shadow) as usize).collect());
                if ptrs.insert(ptr) {
                    dirty.push(crate::shadow::CardDirtyEntry {
                        shadow: shadow.clone(),
                        ranges: Vec::new(),
                        pairs: Vec::new(),
                    });
                }
            }
        }
        let mut used: Vec<(bool, Prelude)> = Vec::new();
        let mut looks = None;
        // The bytes as they are now, whatever later submissions put there.
        let t_take = std::time::Instant::now();
        let taking = crate::timeline::span("copies in the card's memory: taken");
        let own = if send::own() { send::take(self, &dirty) } else { None };
        taking.end();
        CARD_BEFORE_NS[1].fetch_add(t_take.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let t_rec = std::time::Instant::now();
        if !dirty.is_empty() {
            let Some((sync, sync_open)) = work.sync.pop().or_else(|| self.make_prelude().map(|p| (p, false))) else {
                fail(format_args!("no host list to bring host copies in the card's memory up to date"));
            };
            let _recording = crate::timeline::span("copies in the card's memory: the list");
            let (allocator, list) = &sync;
            // SAFETY: the list's last run finished (it ran ahead of a
            // submission that was waited for, and came back after that);
            // live buffers, and the ranges lie in them.
            let recorded = unsafe {
                (|| -> windows::core::Result<()> {
                    if !sync_open {
                        allocator.Reset()?;
                        list.Reset(allocator, None)?;
                    }
                    if upcheck::on() {
                        looks = upcheck::record(self, list, &dirty);
                    }
                    // Every copy first, then one barrier call, then every
                    // pass: a wait between each copy and its pass had the
                    // card do them one after the other.
                    let mut sent = Vec::new();
                    let mut transitioned: std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>> = Default::default();
                    if let Some(own) = &own {
                        own.record(
                            self,
                            list,
                            &dirty,
                            |shadow| looks.as_ref().is_some_and(|l| l.hold(shadow)),
                            |shadow| skip_compare && shadow.tag_base() != 0 && !shadow_is_untagged(shadow),
                        );
                    }
                    for entry in &dirty {
                        let shadow = &entry.shadow;
                        let ranges = &entry.ranges;
                        if own.is_none() {
                            let Some((staging, before, _)) = shadow.card_sides() else {
                                continue;
                            };
                            for &(a, b) in ranges {
                                list.CopyBufferRegion(&shadow.buffer, a as u64, staging, a as u64, (b - a) as u64);
                            }
                            for &[off, _] in &entry.pairs {
                                list.CopyBufferRegion(&shadow.buffer, u64::from(off), staging, u64::from(off), 4);
                            }
                            if before.is_some()
                                && (!ranges.is_empty() || !entry.pairs.is_empty())
                                && transitioned.insert(shadow.buffer.as_raw() as usize)
                            {
                                sent.push(transition(
                                    &shadow.buffer,
                                    D3D12_RESOURCE_STATE_COPY_DEST,
                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                ));
                            }
                        } else if !shadow.carded() {
                            continue;
                        }
                        let bytes: u64 = ranges.iter().map(|&(a, b)| (b - a) as u64).sum::<u64>()
                            + (entry.pairs.len() as u64 * 4);
                        crate::shadow::CARD_STATS[0].fetch_add(bytes, Ordering::Relaxed);
                        crate::shadow::CARD_STATS[1].fetch_add(
                            ranges.len() as u64 + u64::from(!entry.pairs.is_empty()),
                            Ordering::Relaxed,
                        );
                        #[cfg(feature = "diagnostics")]
                        traffic::moved(
                            traffic::UP,
                            shadow.span(),
                            ranges.iter().copied().chain(
                                entry.pairs.iter().map(|&[off, _]| (off as usize, off as usize + 4)),
                            ),
                        );
                    }
                    if !sent.is_empty() {
                        list.ResourceBarrier(&sent);
                    }
                    let mut hash_bound = false;
                    let joins = rehash_runs() || own.is_some();
                    let mut raw_runs: Vec<crate::shadow::CardSpan> = Vec::new();
                    for entry in &dirty {
                        let shadow = &entry.shadow;
                        let ranges = &entry.ranges;
                        if skip_compare && shadow.tag_base() != 0 && !shadow_is_untagged(shadow) {
                            continue;
                        }
                        let (Some(before_gpu), size) = (shadow.card_before_gpu(), shadow.card_hash_size()) else {
                            continue;
                        };
                        if !hash_bound {
                            list.SetComputeRootSignature(&work.root);
                            list.SetPipelineState(&work.pso);
                            list.SetComputeRootUnorderedAccessView(3, work.differs_gpu);
                            hash_bound = true;
                        }
                        // No twin (it cost the card the copy's size again,
                        // 399 MB in run 75): `before` holds a 128-bit hash
                        // of each 64 KiB piece. The pieces just sent up are
                        // hashed again, all of them the first time; the
                        // compare after the lists hashes the declared
                        // pieces and flags those whose hash is another.
                        list.SetComputeRootShaderResourceView(1, shadow.buffer_gpu());
                        list.SetComputeRootUnorderedAccessView(2, before_gpu);
                        raw_runs.clear();
                        if whole.as_ref().is_some_and(|w| w.contains(&(Arc::as_ptr(shadow) as usize))) {
                            raw_runs.push(shadow.card_run(0, usize::MAX));
                        } else {
                            // (In order: the next of the same piece, of the
                            // tens of thousands there are, says nothing.)
                            for run in ranges.iter().map(|&(a, b)| shadow.card_run(a, b)) {
                                match raw_runs.last_mut() {
                                    Some(last) if joins && (last.first, last.pieces) == (run.first, run.pieces) => last.to = last.to.max(run.to),
                                    _ => raw_runs.push(run),
                                }
                            }
                            for &[off, _] in &entry.pairs {
                                let a = off as usize;
                                let run = shadow.card_run(a, a + 4);
                                match raw_runs.last_mut() {
                                    Some(last) if joins && (last.first, last.pieces) == (run.first, run.pieces) => last.to = last.to.max(run.to),
                                    _ => raw_runs.push(run),
                                }
                            }
                        }
                        // The same pieces in fewer passes (`rehash_runs`).
                        let runs = if joins && raw_runs.len() > 1 {
                            crate::shadow::joined_piece_runs(std::mem::take(&mut raw_runs))
                        } else {
                            std::mem::take(&mut raw_runs)
                        };
                        CARD_PASSES[0].fetch_add(runs.len() as u64, Ordering::Relaxed);
                        CARD_PASSES[1].fetch_add(runs.iter().map(|r| u64::from(r.pieces)).sum::<u64>(), Ordering::Relaxed);
                        for run in &runs {
                            card_pass(list, run, size as u32, 0, 0);
                        }
                        raw_runs = runs;
                    }
                    list.Close()?;
                    ensure_mapped_on(&self.device, &self.queue);
                    self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                    Ok(())
                })()
            };
            if let Err(e) = recorded {
                fail(format_args!("host copies in the card's memory could not be brought up to date ({e})"));
            }
            used.push((false, sync));
            CARD_BEFORE_NS[2].fetch_add(t_rec.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        drop(order);
        let t_plan = std::time::Instant::now();
        let mut card_copied = Vec::new();
        if tag_min_stamp != 0 {
            for list in runs {
                let d = list.deferred();
                for &(first_slot, count) in &d.card_copied_pieces {
                    card_copied.extend(first_slot..first_slot + count);
                }
            }
            if card_copied.len() > 1 {
                card_copied.sort_unstable();
                card_copied.dedup();
            }
        }
        let mut plan = CardPlan {
            ranges: Vec::new(),
            check: None,
            _synced: dirty.into_iter().map(|e| e.shadow).collect(),
            lists: used,
            sent_as,
            tag_min_stamp,
            card_copied,
            looks,
            sends: own.map(send::Own::memory),
        };
        // Each byte once, as the copy-back joins the declared ranges. The
        // results go behind those of plans still in the air.
        thread_local! {
            static RANGE_SCRATCH: std::cell::Cell<(Vec<(usize, usize)>, Vec<(usize, usize)>)> =
                const { std::cell::Cell::new((Vec::new(), Vec::new())) };
        }
        let (mut sorted, mut spans) = RANGE_SCRATCH.take();
        let mut at = work.taken;
        for (shadow, ranges) in &declared {
            sorted.clear();
            sorted.extend_from_slice(ranges);
            sorted.sort_unstable();
            spans.clear();
            for &(from, to) in &sorted {
                match spans.last_mut() {
                    Some(last) if from <= last.1 => last.1 = last.1.max(to),
                    _ => spans.push((from, to)),
                }
            }
            let is_untagged = shadow_is_untagged(shadow);
            let (tag_base, use_tag_only) = range_tag_decision(skip_compare, tag_min_stamp, shadow.tag_base(), is_untagged);
            let twin = shadow.card_before_gpu().is_some();
            for &(from, to) in &spans {
                let Some(span) = shadow.card_span(from, to) else {
                    continue;
                };
                if use_tag_only {
                    write_tag::STATS[3].fetch_add(1, Ordering::Relaxed);
                } else if write_tag::replaces_compare() && twin {
                    let bucket = if is_untagged {
                        4
                    } else if shadow.tag_base() == 0 {
                        5
                    } else {
                        6
                    };
                    write_tag::STATS[bucket].fetch_add(1, Ordering::Relaxed);
                }
                let compared = !use_tag_only && twin && u64::from(at + span.pieces) * 4 <= work.differs.2;
                plan.ranges.push(CardRange {
                    shadow: shadow.clone(),
                    declared: (from, to),
                    span,
                    at,
                    compared,
                    tag_base,
                    picked: false,
                });
                if compared {
                    at += span.pieces;
                }
            }
        }
        RANGE_SCRATCH.set((sorted, spans));
        for (shadow, from, len) in looked {
            let is_untagged = shadow_is_untagged(shadow);
            let (tag_base, use_tag_only) = range_tag_decision(skip_compare, tag_min_stamp, shadow.tag_base(), is_untagged);
            let twin = shadow.card_before_gpu().is_some();
            if let Some(span) = shadow.card_span(*from, from + len) {
                if use_tag_only {
                    write_tag::STATS[3].fetch_add(1, Ordering::Relaxed);
                    plan.ranges.push(CardRange {
                        shadow: shadow.clone(),
                        declared: (*from, from + len),
                        span,
                        at,
                        compared: false,
                        tag_base,
                        picked: true,
                    });
                } else if twin && u64::from(at + span.pieces) * 4 <= work.differs.2 {
                    if write_tag::replaces_compare() {
                        let bucket = if is_untagged {
                            4
                        } else if shadow.tag_base() == 0 {
                            5
                        } else {
                            6
                        };
                        write_tag::STATS[bucket].fetch_add(1, Ordering::Relaxed);
                    }
                    plan.ranges.push(CardRange {
                        shadow: shadow.clone(),
                        declared: (*from, from + len),
                        span,
                        at,
                        compared: true,
                        tag_base,
                        picked: true,
                    });
                    at += span.pieces;
                }
            }
        }
        work.taken = at;
        if plan.ranges.iter().any(|r| r.compared) {
            let Some((check, check_open)) = work.check.pop().or_else(|| self.make_prelude().map(|p| (p, false))) else {
                fail(format_args!("no host list for the compare of host copies in the card's memory"));
            };
            let (allocator, list) = &check;
            // SAFETY: the list's last run finished (its submission was
            // waited for, and it came back after that); live buffers; the
            // compare's own root signature.
            let recorded = unsafe {
                (|| -> windows::core::Result<ID3D12CommandList> {
                    if !check_open {
                        allocator.Reset()?;
                        list.Reset(allocator, None)?;
                    }
                    // What the submission's shaders wrote, first.
                    list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(None),
                            }),
                        },
                    }]);
                    list.SetComputeRootSignature(&work.root);
                    list.SetPipelineState(&work.pso);
                    list.SetComputeRootUnorderedAccessView(3, work.differs_gpu);
                    let mut last_bound = (0u64, 0u64);
                    for r in plan.ranges.iter().filter(|r| r.compared) {
                        let (Some(before_gpu), size) = (r.shadow.card_before_gpu(), r.shadow.card_hash_size()) else {
                            continue;
                        };
                        let buf_gpu = r.shadow.buffer_gpu();
                        if (buf_gpu, before_gpu) != last_bound {
                            list.SetComputeRootShaderResourceView(1, buf_gpu);
                            list.SetComputeRootUnorderedAccessView(2, before_gpu);
                            last_bound = (buf_gpu, before_gpu);
                        }
                        // (What is only looked at keeps its hashes: what
                        // changed there is the next declared range's to land.)
                        card_pass(list, &r.span, size as u32, r.at, if flown && !r.picked { 2 } else { 1 });
                        CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
                    }
                    list.Close()?;
                    list.cast()
                })()
            };
            match recorded {
                Ok(list) => plan.check = Some(list),
                Err(e) => fail(format_args!("the compare of host copies in the card's memory could not be recorded ({e})")),
            }
            plan.lists.push((true, check));
        }
        work.out += 1;
        CARD_BEFORE_NS[3].fetch_add(t_plan.elapsed().as_nanos() as u64, Ordering::Relaxed);
        Some(plan)
    }

    /// With [`relay`]: whether the compare's result area is half taken by
    /// plans in the air. It starts from the beginning only when no plan is
    /// out, so the caller lets the flights land first.
    pub(super) fn card_results_low(&self) -> bool {
        CARD_WORK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|work| u64::from(work.taken) * 8 > work.differs.2)
    }

    /// The plan's submission has run and its results were read
    /// Fast pre-fence half of [`Host::card_done`]: returns send memory and reads
    /// optional `upcheck` looks without resetting D3D12 command lists or taking
    /// `CARD_WORK` yet. The caller finishes all collected plans after fences
    /// signal via [`Host::card_done_batch`].
    pub(super) fn card_done_fast(&self, plan: CardPlan, lists_out: &mut Vec<(bool, Prelude)>) {
        if let Some(looks) = plan.looks {
            looks.read();
        }
        if let Some(memory) = plan.sends {
            send::give_back(memory);
        }
        lists_out.extend(plan.lists);
    }

    /// Batched post-fence half of [`Host::card_done`]: pre-resets all idle
    /// sync/check command lists outside `CARD_WORK`, then acquires `CARD_WORK`
    /// once for the entire landing batch.
    pub(super) fn card_done_batch(&self, plans_done: u32, lists: Vec<(bool, Prelude)>) {
        let mut reset_lists: Vec<(bool, Prelude, bool)> = Vec::with_capacity(lists.len());
        for (check, prelude) in lists {
            // SAFETY: every flight referencing these preludes has already landed.
            let opened = unsafe {
                prelude.0.Reset().and_then(|()| prelude.1.Reset(&prelude.0, None)).is_ok()
            };
            reset_lists.push((check, prelude, opened));
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        for (check, list, opened) in reset_lists {
            if check {
                work.check.push((list, opened));
            } else {
                work.sync.push((list, opened));
            }
        }
        work.out = work.out.saturating_sub(plans_done);
        if !relay() || work.out == 0 {
            work.taken = 0;
        }
    }

    /// ([`Host::card_back`]): its lists are free for the next plan. Called
    /// when nothing of ours is on the card, so the compare's results start
    /// from the beginning again.
    pub(super) fn card_done(&self, plan: CardPlan) {
        let mut lists = Vec::with_capacity(plan.lists.len());
        self.card_done_fast(plan, &mut lists);
        self.card_done_batch(1, lists);
    }

    /// The relay's own list, fence, event for [`Host::relay_card_back`].
    pub(super) fn make_relay_fetch(&self) -> Option<RelayFetch> {
        // SAFETY: plain object creation.
        let copying = relay_copy().then(|| unsafe {
            (|| -> windows::core::Result<(Prelude, ID3D12CommandQueue)> {
                let allocator: ID3D12CommandAllocator = self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
                let list: ID3D12GraphicsCommandList =
                    self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
                list.Close()?;
                let queue: ID3D12CommandQueue = self.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_COPY,
                    Priority: D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0,
                    ..Default::default()
                })?;
                Ok(((allocator, list), queue))
            })()
        });
        let (list, queue) = match copying {
            Some(Ok((list, queue))) => (list, Some(queue)),
            Some(Err(e)) => {
                tracing::warn!(error = %e, "no copy queue: what shaders wrote to the card's memory is fetched on the drawing queue");
                (self.make_prelude()?, None)
            }
            None => (self.make_prelude()?, None),
        };
        // SAFETY: plain objects of our own.
        unsafe {
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let event = CreateEventW(None, false, false, None).ok()?;
            Some(RelayFetch {
                list,
                queue,
                fence,
                event,
                sent: 0,
                buffer: None,
                suspects: torn::Suspects::default(),
                had: crate::land::Had::default(),
            })
        }
    }

    /// [`relay`], on the thread that lands flights: for the plans of the
    /// flights being landed (the card has run them), the pieces their
    /// compares flagged are fetched, once each, with a list and a wait of
    /// this thread's own, and what shaders wrote in them goes into title
    /// memory (`Shadow::card_merge_relay`). As [`Host::card_back`], but:
    /// no submission lock; a piece flagged under one range of a plan is
    /// fetched under all ([`flagged_pieces`]); the fetch runs behind
    /// whatever was sent meanwhile, so it may bring a later flight's
    /// bytes, which that flight's landing then finds merged already; and
    /// nothing is sent back up. `plans` come with the value signalled behind
    /// their flight. `meanwhile` is called while the fetch is on its way, if
    /// there is one.
    pub(super) fn relay_card_back(&self, plans: &[(&CardPlan, u64)], fetch: &mut Option<RelayFetch>, meanwhile: &mut dyn FnMut()) {
        use crate::land;
        let gathering = std::time::Instant::now();
        let differs = {
            let work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            work.as_ref().map(|work| (work.differs.1, (work.differs.2 / 4) as usize))
        };
        let mut pieces: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        if let (Some(fetch), Some(first)) = (fetch.as_mut(), plans.iter().map(|p| p.1).min()) {
            fetch.had.landing(first);
        }
        // SAFETY: the mapping of the results. The compares (and shader write-tags)
        // of these plans have run, and their dwords are given to no other plan
        // before these are done with (`card_done`).
        let differs = differs.map(|(differs, dwords)| unsafe { std::slice::from_raw_parts(differs as *const u32, dwords) });
        let tags: &[u32] = if write_tag::active() {
            // SAFETY: flights have completed on the GPU.
            unsafe { write_tag::tags_slice(self) }
        } else {
            &[]
        };
        if let Some(differs) = differs {
            // Pieces caught while a later flight was at them (`torn`).
            let suspects = fetch.as_ref().map(|f| &f.suspects);
            let mut seen = std::collections::HashSet::new();
            let check_mode = write_tag::mode() == write_tag::Mode::Check;
            for &(plan, behind) in plans {
                plan.picked_found(differs, tags);
                let flags: Vec<(usize, u32, bool)> = plan
                    .ranges
                    .iter()
                    .filter(|r| !r.picked)
                    .flat_map(|r| {
                        let min_stamp = plan.tag_min_stamp;
                        let tag_base = r.tag_base;
                        (0..r.span.pieces).map(move |p| {
                            let tag_hit = if tag_base != 0 && min_stamp != 0 {
                                write_tag::STATS[0].fetch_add(1, Ordering::Relaxed);
                                let hit = plan.is_tag_dirty(tags, tag_base + r.span.first + p);
                                if hit {
                                    write_tag::STATS[1].fetch_add(1, Ordering::Relaxed);
                                }
                                Some(hit)
                            } else {
                                None
                            };
                            let flagged = if r.compared {
                                let cmp = differs.get((r.at + p) as usize).is_none_or(|&d| torn::flagged(d));
                                if check_mode && cmp && tag_hit == Some(false) {
                                    let n = write_tag::STATS[2].fetch_add(1, Ordering::Relaxed) + 1;
                                    if n <= 32 || n.is_power_of_two() {
                                        let got = tags.get((tag_base + r.span.first + p) as usize).copied().unwrap_or(0);
                                        tracing::warn!(
                                            mismatches = n,
                                            copy = r.shadow.id(),
                                            span = ?r.shadow.span(),
                                            piece = r.span.first + p,
                                            tag_slot = tag_base + r.span.first + p,
                                            got_stamp = got,
                                            min_stamp,
                                            "VICTORY_WRITE_TAG=check mismatch: card_pass flagged piece not tagged by shader"
                                        );
                                    }
                                }
                                cmp
                            } else if let Some(hit) = tag_hit {
                                hit
                            } else {
                                true
                            };
                            let wanted = suspects.map_or(flagged, |s| s.wanted((r.shadow.id(), r.span.first + p), flagged));
                            (std::sync::Arc::as_ptr(&r.shadow) as usize, r.span.first + p, wanted)
                        })
                    })
                    .collect();
                let fetched = flagged_pieces(&flags);
                for r in plan.ranges.iter().filter(|r| !r.picked) {
                    let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                    if upcheck::on() {
                        upcheck::declared(r.shadow.id(), r.span.from as usize, r.span.to as usize);
                    }
                    for p in 0..r.span.pieces {
                        if fetched.binary_search(&(copy, r.span.first + p)).is_err() {
                            continue;
                        }
                        let (lo, hi) = r.shadow.card_piece(&r.span, p);
                        if lo < hi && !seen.contains(&(copy, lo, hi)) {
                            let key = (r.shadow.id(), r.shadow.span().0 as usize + lo, hi - lo);
                            if fetch.as_ref().is_some_and(|f| f.had.holds(behind, key)) {
                                land::count(land::stat::HAD, 1);
                                land::count(land::stat::HAD_BYTES, (hi - lo) as u64);
                                if land::skip_on() {
                                    continue;
                                }
                            }
                            if upcheck::on() {
                                upcheck::fetched(r.shadow.id(), lo);
                            }
                            seen.insert((copy, lo, hi));
                            pieces.push((r.shadow.clone(), lo, hi, total));
                            total += (hi - lo) as u64;
                        }
                    }
                    crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
                }
            }
        }
        if land::on() {
            // In the order they are landed, each byte of a copy once.
            let keys: Vec<land::Piece> =
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.id(), shadow.span().0 as usize + lo, hi - lo)).collect();
            total = 0;
            pieces = land::ordered(&keys)
                .into_iter()
                .map(|(i, title, len)| {
                    let shadow = &pieces[i].0;
                    let lo = title - shadow.span().0 as usize;
                    let at = total;
                    total += len as u64;
                    (shadow.clone(), lo, lo + len, at)
                })
                .collect();
        }
        land::spent(land::stat::GATHER, gathering);
        if fetch.is_none() {
            *fetch = self.make_relay_fetch();
        }
        // On the copy queue a later flight may be at a piece while it is
        // fetched: the pieces come down whole, to be hashed.
        let check = (torn::on() && fetch.as_ref().is_some_and(|f| f.queue.is_some()))
            .then(|| torn::Check::new(plans.iter().map(|p| p.0), differs.unwrap_or_default(), &mut pieces));
        if let Some(check) = &check {
            total = check.total;
        }
        #[cfg(feature = "diagnostics")]
        for (shadow, lo, hi, _) in &pieces {
            traffic::moved(traffic::FETCHED, shadow.span(), std::iter::once((*lo, *hi)));
        }
        // The sends these flights ran behind, all a fetch on the copy queue
        // is known to have run behind.
        let behind = plans.iter().map(|p| p.0.sent_as).max().unwrap_or(0);
        if pieces.is_empty() {
            // Nothing to fetch: every send so far is older than the next
            // fetch, if that goes to the queue the sends went to.
            let after = match fetch.as_ref().is_some_and(|f| f.queue.is_some()) {
                true => behind,
                false => *QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()),
            };
            crate::shadow::relay_fetched(after);
            return;
        }
        let Some(f) = fetch.as_mut() else {
            fail(format_args!("no list, fence or event to fetch what shaders wrote to the card's memory (VICTORY_RELAY=1)"));
        };
        if f.buffer.as_ref().is_none_or(|b| b.2 < total) {
            let size = total.next_multiple_of(16 << 20);
            f.buffer = self.shared_buffer(size).map(|(buffer, data)| (buffer, data as usize, size));
        }
        let Some((buffer, data, _)) = f.buffer.clone() else {
            fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes, VICTORY_RELAY=1)"));
        };
        f.sent += 1;
        let ((allocator, list), fence, event, sent) = (f.list.clone(), f.fence.clone(), f.event, f.sent);
        let copy_queue = f.queue.clone();
        let waiting = std::time::Instant::now();
        // The flights the fetch runs behind: those in the line by now have
        // been given to the queue. On the copy queue, those landed here.
        let ahead = match copy_queue {
            Some(_) => 0,
            None => line().target,
        };
        // SAFETY: the list's last run was waited for by this thread; live
        // buffers (the copies are held by the plans); the fence and the
        // event are this thread's.
        let ran = unsafe {
            (|| -> windows::core::Result<u64> {
                allocator.Reset()?;
                list.Reset(&allocator, None)?;
                for (shadow, lo, hi, at) in check.as_ref().map_or(&pieces, |c| &c.copies) {
                    list.CopyBufferRegion(&buffer, *at, &shadow.buffer, *lo as u64, (*hi - *lo) as u64);
                }
                list.Close()?;
                let lists = [Some(list.cast::<ID3D12CommandList>()?)];
                let _fetching = crate::timeline::span("landing: fetching pieces");
                if let Some(queue) = &copy_queue {
                    ensure_mapped_on(&self.device, queue);
                    queue.ExecuteCommandLists(&lists);
                    queue.Signal(&fence, sent)?;
                    meanwhile();
                    fence.SetEventOnCompletion(sent, event)?;
                    #[cfg(feature = "diagnostics")]
                    let _card = crate::timeline::card_wait(None);
                    WaitForSingleObject(event, INFINITE);
                    return Ok(behind);
                }
                // In the order of the queue: the sends of title bytes so
                // far are ahead of this fetch, every later one behind it.
                let order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                ensure_mapped_on(&self.device, &self.queue);
                self.queue.ExecuteCommandLists(&lists);
                let after = *order;
                drop(order);
                self.card_sent();
                self.queue.Signal(&fence, sent)?;
                meanwhile();
                fence.SetEventOnCompletion(sent, event)?;
                #[cfg(feature = "diagnostics")]
                let _card = crate::timeline::card_wait(None);
                WaitForSingleObject(event, INFINITE);
                Ok(after)
            })()
        };
        let after = match ran {
            Ok(after) => after,
            Err(e) => fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e}, VICTORY_RELAY=1)")),
        };
        let us = waiting.elapsed().as_micros() as u64;
        RELAY_STATS[3].fetch_add(us, Ordering::Relaxed);
        {
            use crate::shadow::CARD_STATS;
            CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
            CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
            CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
            CARD_STATS[6].fetch_add(us, Ordering::Relaxed);
        }
        let merging = std::time::Instant::now();
        let _merging = crate::timeline::span("landing: merging fetched pieces");
        let mut written = 0;
        if land::on() {
            let titles: Vec<(usize, usize)> =
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.span().0 as usize + lo, hi - lo)).collect();
            let jobs = land::jobs(&titles);
            let put = std::sync::atomic::AtomicU64::new(0);
            land::each(jobs.len(), &|j| {
                let working = std::time::Instant::now();
                if let Some(check) = &check {
                    for i in jobs[j].clone() {
                        // SAFETY: as below.
                        unsafe { check.look(i, data) };
                    }
                }
                let mut notes = land::Notes::default();
                for run in pieces[jobs[j].clone()].chunk_by(|a, b| std::sync::Arc::ptr_eq(&a.0, &b.0)) {
                    let addressed: Vec<(usize, usize, usize)> =
                        run.iter().map(|(_, lo, hi, at)| (*lo, *hi, data + *at as usize)).collect();
                    // SAFETY: the mapping of the fetched bytes, `total` of
                    // them; the copy into it has run, and the next waits
                    // for this call.
                    put.fetch_add(unsafe { run[0].0.land_card(&addressed, after, &mut notes) }, Ordering::Relaxed);
                }
                notes.flush();
                land::spent(land::stat::CARD_ALL, working);
            });
            land::count(land::stat::JOBS, jobs.len() as u64);
            written = put.into_inner();
        } else {
            let mut title = Vec::new();
            for (i, (shadow, lo, hi, at)) in pieces.iter().enumerate() {
                if let Some(check) = &check {
                    // SAFETY: as below.
                    unsafe { check.look(i, data) };
                }
                // SAFETY: the mapping of the fetched bytes, `total` of them;
                // the copy into it has run.
                let gpu = unsafe { std::slice::from_raw_parts((data + *at as usize) as *const u8, hi - lo) };
                let merged = shadow.card_merge_relay(*lo, gpu, after, &mut title);
                shadow.walls_merged(gpu.len(), merged);
                written += merged as u64;
            }
        }
        land::spent(land::stat::CARD, merging);
        COPY_BACK[1].fetch_add(written, Ordering::Relaxed);
        if let Some(f) = fetch.as_mut() {
            if let Some(check) = &check {
                check.done(&mut f.suspects);
            }
            f.had.fetched(
                ahead,
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.id(), shadow.span().0 as usize + lo, hi - lo)),
            );
        }
        // Sends up to `after` are of no use to any later merge.
        crate::shadow::relay_fetched(after);
    }

    /// [`relay`], on the thread that lands flights: `items` are the first
    /// things of the line, flights the card has run and what follows them.
    /// What their shaders wrote goes into title memory (copies in the
    /// card's memory first, then the others, each byte once whichever
    /// flights declared it); then every flight's ranges are done with;
    /// then, in the line's order, each flight's read-backs, its
    /// bottom-of-pipe writes and the fence signals behind it. Title memory
    /// is complete before the title is told anything.
    pub(super) fn relay_land(&self, items: Vec<Late>, fetch: &mut Option<RelayFetch>) {
        let landing = std::time::Instant::now();
        let mut stage = crate::timeline::span("landing: what is to be looked through");
        {
            let flights: Vec<&Flight> = items
                .iter()
                .filter_map(|l| match l {
                    Late::Run(flight) => Some(flight),
                    _ => None,
                })
                .collect();
            if !flights.is_empty() {
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let runs: Vec<&HostList> = flights.iter().flat_map(|f| f.order.iter().map(|&i| f.lists[i].host())).collect();
                    fail(format_args!(
                        "host GPU device removed after {} submissions sent ahead (VICTORY_RELAY=1) of {} lists{}{}",
                        flights.len(),
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                let plans: Vec<(&CardPlan, u64)> = flights.iter().filter_map(|f| Some((f.card.as_ref()?, f.fence))).collect();
                // (Each byte once: the ranges are joined.)
                let mut back: Vec<Declared> = Vec::new();
                for flight in &flights {
                    for (shadow, ranges) in flight.back.iter().filter(|(shadow, _)| !shadow.carded()) {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => all.extend_from_slice(ranges),
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                let mut hand_back = relay_hand_back(&back);
                stage.next("landing: copies in the card's memory");
                self.relay_card_back(&plans, fetch, &mut || {
                    if crate::land::on() {
                        let _looking = crate::timeline::span("landing: looking through copies, beside the fetch");
                        hand_back.look(crate::land::stat::SCAN_BESIDE);
                    }
                });
                stage.next("landing: copies in the PC's memory");
                hand_back.merge();
                stage.next("landing: ranges done with");
                let finishing = std::time::Instant::now();
                // Only now, and flight by flight: a range another flight
                // in the air declared too stays closed to refreshes.
                for flight in &flights {
                    for (shadow, ranges) in &flight.back {
                        shadow.copy_back_done(ranges);
                    }
                }
                crate::land::spent(crate::land::stat::DONE, finishing);
                COPY_BACK[0].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
                RELAY_STATS[0].fetch_add(1, Ordering::Relaxed);
                RELAY_STATS[1].fetch_add(flights.len() as u64, Ordering::Relaxed);
            }
        }
        // In the order given: what tells the title the card is done.
        // Fence-First ordering: execute read-backs, Late::Write, Late::Signal,
        // dynamic slot return, and FINISHED first so the title unblocks
        // immediately; defer D3D12 prelude/own resets, ReadbackPool returns,
        // and `fresh_tables` teardown to batched single-lock cleanup right after.
        stage.next("landing: read-backs, telling the title");
        let batch_release = land_batch_release();
        let mut last = 0;
        let mut landed: Vec<(Vec<crate::list::Detached>, Vec<usize>)> = Vec::new();
        let mut all_dynamic: Vec<(usize, u64, u32, u32)> = Vec::new();
        let mut reclaim_rb: Vec<present::PooledReadback> = Vec::new();
        let mut pending_card_plans = 0u32;
        let mut pending_card_lists: Vec<(bool, Prelude)> = Vec::new();
        let mut pending_owns: Vec<card_steps::Taken> = Vec::new();
        let mut run_batch: Vec<Flight> = Vec::new();
        let mut telling = std::time::Instant::now();

        let flush_runs = |flights_run: &mut Vec<Flight>,
                          reclaim_rb: &mut Vec<present::PooledReadback>,
                          pending_card_plans: &mut u32,
                          pending_card_lists: &mut Vec<(bool, Prelude)>,
                          pending_owns: &mut Vec<card_steps::Taken>,
                          all_dynamic: &mut Vec<(usize, u64, u32, u32)>,
                          landed: &mut Vec<(Vec<crate::list::Detached>, Vec<usize>)>,
                          last: &mut u64| {
            if flights_run.is_empty() {
                return;
            }
            // 1. Drain texture_backs across this contiguous Late::Run slice and
            //    coalesce exact duplicate `(at, end)` addresses (O(1) usize
            //    compare, zero pixel hashing): keep only the last valid write.
            let t_tb = std::time::Instant::now();
            let mut tex_backs: Vec<crate::texback::Back> = Vec::new();
            for flight in flights_run.iter() {
                for &i in &flight.order {
                    let mut deferred = flight.lists[i].host().deferred();
                    if !deferred.texture_backs.is_empty() {
                        tex_backs.append(&mut deferred.texture_backs);
                    }
                }
            }
            if tex_backs.len() > 1 {
                let mut keep = vec![false; tex_backs.len()];
                let mut seen_ranges: Vec<(usize, usize)> = Vec::with_capacity(tex_backs.len());
                for idx in (0..tex_backs.len()).rev() {
                    if !tex_backs[idx].is_valid() {
                        continue;
                    }
                    let r = tex_backs[idx].range();
                    if !seen_ranges.contains(&r) {
                        seen_ranges.push(r);
                        keep[idx] = true;
                    }
                }
                let mut coalesced = 0u64;
                for (back, keep_it) in tex_backs.into_iter().zip(keep) {
                    if keep_it {
                        crate::texback::land_with_reclaim(back, reclaim_rb);
                    } else {
                        if back.is_valid() {
                            coalesced += 1;
                        }
                        reclaim_rb.push(back.into_buffer());
                    }
                }
                if coalesced > 0 {
                    crate::land::count(crate::land::stat::RB_TEXBACK_SKIPPED, coalesced);
                }
            } else if let Some(back) = tex_backs.pop() {
                crate::texback::land_with_reclaim(back, reclaim_rb);
            }
            crate::land::spent(crate::land::stat::RB_TEXBACK, t_tb);

            // 2. Buffer/target read-backs in submission order.
            let t_b = std::time::Instant::now();
            for flight in flights_run.iter() {
                for &i in &flight.order {
                    read_backs_buffers(flight.lists[i].host());
                }
            }
            crate::land::spent(crate::land::stat::RB_BACKS, t_b);

            // 3. Fast pre-fence bookkeeping: return send memory & extract
            //    dynamic descriptor slots; defer heavy resets/teardown.
            for mut flight in flights_run.drain(..) {
                *last = flight.number;
                if let Some(card) = flight.card {
                    self.card_done_fast(card, pending_card_lists);
                    *pending_card_plans += 1;
                }
                if let Some(own) = flight.own {
                    pending_owns.push(own);
                }
                if batch_release {
                    for detached in &mut flight.lists {
                        detached.take_dynamic_only(all_dynamic);
                    }
                } else {
                    for detached in &mut flight.lists {
                        detached.release_tables();
                    }
                }
                landed.push((flight.lists, flight.order));
            }
        };

        for item in items {
            match item {
                Late::Run(flight) => {
                    run_batch.push(flight);
                }
                Late::Write(at, what, bytes) => {
                    if !run_batch.is_empty() {
                        flush_runs(
                            &mut run_batch,
                            &mut reclaim_rb,
                            &mut pending_card_plans,
                            &mut pending_card_lists,
                            &mut pending_owns,
                            &mut all_dynamic,
                            &mut landed,
                            &mut last,
                        );
                        telling = crate::land::spent(crate::land::stat::READ_BACKS, telling);
                    }
                    what.write(at as *mut u8, bytes);
                    telling = crate::land::spent(crate::land::stat::TOLD, telling);
                }
                Late::Signal(fence, value) => {
                    if !run_batch.is_empty() {
                        flush_runs(
                            &mut run_batch,
                            &mut reclaim_rb,
                            &mut pending_card_plans,
                            &mut pending_card_lists,
                            &mut pending_owns,
                            &mut all_dynamic,
                            &mut landed,
                            &mut last,
                        );
                        telling = crate::land::spent(crate::land::stat::READ_BACKS, telling);
                    }
                    crate::fence::set(fence as crate::object::This, value);
                    telling = crate::land::spent(crate::land::stat::TOLD, telling);
                }
            }
        }
        if !run_batch.is_empty() {
            flush_runs(
                &mut run_batch,
                &mut reclaim_rb,
                &mut pending_card_plans,
                &mut pending_card_lists,
                &mut pending_owns,
                &mut all_dynamic,
                &mut landed,
                &mut last,
            );
            telling = crate::land::spent(crate::land::stat::READ_BACKS, telling);
        }
        if !all_dynamic.is_empty() {
            let t_td = std::time::Instant::now();
            crate::descriptor::release_dynamic_batch(&all_dynamic);
            let td_us = t_td.elapsed().as_micros() as u64;
            crate::land::count(crate::land::stat::RB_TD_DYN, td_us);
            crate::land::count(crate::land::stat::RB_TABLES_DONE, td_us);
            telling = crate::land::spent(crate::land::stat::READ_BACKS, telling);
        }
        if last > 0 {
            FINISHED.store(last, Ordering::Release);
            bury(last);
        }
        // Post-fence batched cleanup: title is already unblocked; each pool
        // lock is acquired at most once per landing batch, with all D3D12
        // resets and resource drops running strictly outside locks.
        if !reclaim_rb.is_empty() {
            let t_tb = std::time::Instant::now();
            present::return_read_back_buffers(reclaim_rb);
            crate::land::spent(crate::land::stat::RB_TEXBACK, t_tb);
            telling = crate::land::spent(crate::land::stat::READ_BACKS, telling);
        }
        if pending_card_plans > 0 {
            let t_cd = std::time::Instant::now();
            self.card_done_batch(pending_card_plans, pending_card_lists);
            crate::land::spent(crate::land::stat::RB_CARD_DONE, t_cd);
            telling = crate::land::spent(crate::land::stat::READ_BACKS, telling);
        }
        if !pending_owns.is_empty() {
            let t_ow = std::time::Instant::now();
            card_steps::landed_batch(pending_owns);
            crate::land::spent(crate::land::stat::RB_OWN_LANDED, t_ow);
            telling = crate::land::spent(crate::land::stat::READ_BACKS, telling);
        }
        if batch_release && !landed.is_empty() {
            let t_td = std::time::Instant::now();
            for (lists, _) in &mut landed {
                for detached in lists.iter_mut() {
                    detached.finish_tables_done();
                }
            }
            crate::land::spent(crate::land::stat::RB_TABLES_DONE, t_td);
            telling = crate::land::spent(crate::land::stat::READ_BACKS, telling);
        }
        stage.next("landing: the rest");
        self.log_messages();
        crate::land::spent(crate::land::stat::REST, telling);
        RELAY_STATS[4].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
        {
            let mut line = line();
            let Line {
                line: items,
                written,
                lists,
                settling,
                poke,
                landed: kept,
                in_hand,
                landing,
                ..
            } = &mut *line;
            kept.extend(landed);
            in_hand.clear();
            landing.clear();
            // What is still in the air, from the flights that are.
            written.clear();
            *lists = 0;
            let mut ranges = Vec::new();
            for item in items.iter() {
                if let Late::Run(flight) = item {
                    *lists += flight.order.len().max(1);
                    ranges.extend(flight.back.iter().flat_map(|(_, r)| r.iter().copied()));
                    ranges.extend(flight.texture_back_ranges.iter().copied());
                }
            }
            join_ranges(written, ranges);
            *settling = false;
            // The landed lists are reset, and what queues hold looked at,
            // by the helper thread (they take locks a waiter may hold).
            *poke = true;
        }
        LINE_MOVED.notify_all();
        LINE_LANDED.notify_all();
    }

    /// After a submission ran, for copies in the card's memory: the pieces
    /// of the declared ranges that the compare found differing (all of a
    /// range it did not compare) are fetched, with one more wait for the
    /// card, and what shaders wrote in them goes into title memory.
    /// `submitted` is the last value signalled on the fence. `seen` holds
    /// the pieces fetched already since the card was last waited for
    /// (several submissions settled together name the same ones).
    pub(super) fn card_back(
        &self,
        plan: &CardPlan,
        submitted: &mut u64,
        seen: &mut std::collections::HashSet<(usize, usize, usize)>,
    ) {
        if plan.ranges.is_empty() {
            return;
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        // SAFETY: the mapping of the results, which the compare (it has
        // run) wrote.
        let differs = unsafe { std::slice::from_raw_parts(work.differs.1 as *const u32, (work.differs.2 / 4) as usize) };
        let tags: &[u32] = if write_tag::active() {
            // SAFETY: the submission has completed on the GPU.
            unsafe { write_tag::tags_slice(self) }
        } else {
            &[]
        };
        // The pieces to fetch: the range, the offsets in its copy, and
        // where the bytes come down.
        let mut pieces: Vec<(usize, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        plan.picked_found(differs, tags);
        let check_mode = write_tag::mode() == write_tag::Mode::Check;
        for (i, r) in plan.ranges.iter().enumerate().filter(|(_, r)| !r.picked) {
            for p in 0..r.span.pieces {
                let tag_hit = if r.tag_base != 0 && plan.tag_min_stamp != 0 {
                    write_tag::STATS[0].fetch_add(1, Ordering::Relaxed);
                    let hit = plan.is_tag_dirty(tags, r.tag_base + r.span.first + p);
                    if hit {
                        write_tag::STATS[1].fetch_add(1, Ordering::Relaxed);
                    }
                    Some(hit)
                } else {
                    None
                };
                if r.compared {
                    let cmp = torn::flagged(differs[(r.at + p) as usize]);
                    if check_mode && cmp && tag_hit == Some(false) {
                        write_tag::STATS[2].fetch_add(1, Ordering::Relaxed);
                    }
                    if !cmp {
                        continue;
                    }
                } else if tag_hit == Some(false) {
                    continue;
                }
                let (lo, hi) = r.shadow.card_piece(&r.span, p);
                if lo < hi && seen.insert((std::sync::Arc::as_ptr(&r.shadow) as usize, lo, hi)) {
                    pieces.push((i, lo, hi, total));
                    total += (hi - lo) as u64;
                }
            }
            crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
        }
        let mut written = vec![0usize; plan.ranges.len()];
        if !pieces.is_empty() {
            if work.fetched.as_ref().is_none_or(|f| f.2 < total) {
                let size = total.next_multiple_of(16 << 20);
                work.fetched = self.shared_buffer(size).map(|(buffer, data)| (buffer, data as usize, size));
            }
            let Some((fetched, data, _)) = &work.fetched else {
                fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes)"));
            };
            let waiting = std::time::Instant::now();
            let (allocator, list) = &work.fetch;
            // SAFETY: the list's last run was waited for; live buffers; the
            // fence and event are ours, under the submission lock.
            let ran = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    for &(i, lo, hi, at) in &pieces {
                        list.CopyBufferRegion(fetched, at, &plan.ranges[i].shadow.buffer, lo as u64, (hi - lo) as u64);
                    }
                    list.Close()?;
                    ensure_mapped_on(&self.device, &self.queue);
                    self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                    self.card_sent();
                    *submitted += 1;
                    self.queue.Signal(&self.fence, *submitted)?;
                    self.fence.SetEventOnCompletion(*submitted, self.event)?;
                    let was_working = working(false);
                    WaitForSingleObject(self.event, INFINITE);
                    stood(waiting);
                    working(was_working);
                    Ok(())
                })()
            };
            if let Err(e) = ran {
                fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e})"));
            }
            {
                use crate::shadow::CARD_STATS;
                CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
                CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
                CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
                CARD_STATS[6].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            if wide_merge() && pieces.len() >= 8 {
                // The pieces are apart from one another (each its own bytes
                // of its copy and of title memory): several at a time.
                let fetched = *data;
                let counts: std::sync::Arc<Vec<std::sync::atomic::AtomicUsize>> =
                    std::sync::Arc::new((0..plan.ranges.len()).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect());
                let each = pieces.len().div_ceil(8);
                let jobs: Vec<Box<dyn FnOnce() + Send>> = pieces
                    .chunks(each)
                    .map(|chunk| {
                        let chunk: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, usize, u64)> =
                            chunk.iter().map(|&(i, lo, hi, at)| (plan.ranges[i].shadow.clone(), i, lo, hi, at)).collect();
                        let counts = counts.clone();
                        Box::new(move || {
                            let mut title = Vec::new();
                            for (shadow, i, lo, hi, at) in chunk {
                                // SAFETY: the mapping of the fetched bytes;
                                // the copy into it has run, and the caller
                                // waits for this job.
                                let gpu = unsafe { std::slice::from_raw_parts((fetched + at as usize) as *const u8, hi - lo) };
                                let merged = shadow.card_merge(lo, gpu, &mut title);
                                shadow.walls_merged(gpu.len(), merged);
                                counts[i].fetch_add(merged, Ordering::Relaxed);
                            }
                        }) as Box<dyn FnOnce() + Send>
                    })
                    .collect();
                crate::shadow::wide_run(jobs);
                for (written, count) in written.iter_mut().zip(counts.iter()) {
                    *written += count.load(Ordering::Relaxed);
                }
            } else {
                let mut title = Vec::new();
                for &(i, lo, hi, at) in &pieces {
                    // SAFETY: the mapping of the fetched bytes, `total` of
                    // them; the copy into it has run.
                    let gpu = unsafe { std::slice::from_raw_parts((*data + at as usize) as *const u8, hi - lo) };
                    let merged = plan.ranges[i].shadow.card_merge(lo, gpu, &mut title);
                    plan.ranges[i].shadow.walls_merged(gpu.len(), merged);
                    written[i] += merged;
                }
            }
        }
        for (r, written) in plan.ranges.iter().zip(written) {
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            let (from, to) = r.declared;
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
            let _ = (from, to);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::range_tag_decision;

    #[test]
    fn per_buffer_untagged_isolation_preserves_tagged_buffers() {
        // Tagged buffer in a submission that also contains an untagged list:
        // `is_untagged = false` keeps `tag_base` and skips legacy `card_pass`.
        assert_eq!(range_tag_decision(true, 42, 128, false), (128, true));
        // Buffer written by an untagged list falls back to legacy `card_pass`.
        assert_eq!(range_tag_decision(true, 42, 128, true), (0, false));
        // Buffer without an allocated tag slot cannot use tag-only path.
        assert_eq!(range_tag_decision(true, 42, 0, false), (0, false));
        // Check mode (`skip_compare = false`) still keeps `tag_base` for cross-checking.
        assert_eq!(range_tag_decision(false, 42, 128, false), (128, false));
        assert_eq!(range_tag_decision(false, 42, 128, true), (0, false));
        // Disabled write-tagging (`tag_min_stamp = 0`) zeroes `tag_base`.
        assert_eq!(range_tag_decision(false, 0, 128, false), (0, false));
    }
}
