use super::*;

/// Whether the parts of a page that the kernel names are kept, and a refresh
/// copies those (`VICTORY_PAGE_PARTS=0`: the 64 KiB page, as before).
///
/// The kernel says which 4 KiB pages were written, and a copy took the 64 KiB
/// around each: 29 MB a frame written so were most of 114 MB copied, and as
/// much sent up and hashed again on the card (session play-1125-0203, run
/// cpu-2). What is checked is as before, a page.
pub(super) fn parts_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PAGE_PARTS").is_none_or(|v| v != "0"))
}

/// 64 × 64 KiB pages = 4 MiB per two-level journal chunk.
/// Each chunk fits its `present`/`has_parts`/`sub_max` header in a single cache
/// line and its `written: [u64; 64]` table in 512 bytes, keeping lookups and
/// writes strictly O(1) regardless of session length or total pages ever touched.
pub(super) const CHUNK_SHIFT: usize = 6;
pub(super) const CHUNK_PAGES: usize = 1 << CHUNK_SHIFT;
const CHUNK_MASK: usize = CHUNK_PAGES - 1;

/// Bitmask covering `[lo, hi)` inside a 64-page chunk (`0 <= lo < hi <= 64`).
#[inline]
fn chunk_range_mask(lo: usize, hi: usize) -> u64 {
    debug_assert!(lo < hi && hi <= CHUNK_PAGES);
    let width = hi - lo;
    if width >= CHUNK_PAGES {
        u64::MAX
    } else {
        ((1u64 << width) - 1) << lo
    }
}

pub(super) struct JournalChunk {
    /// Maximum asking of any page in this 4 MiB chunk (O(1) whole-chunk skip).
    pub(super) max_asking: u64,
    /// Per-1 MiB sub-block watermark (16 × 64 KiB pages each, zero hash aliasing).
    pub(super) sub_max: [u64; 4],
    /// Bit `idx` is set iff `written[idx] != 0`.
    pub(super) present: u64,
    /// Bit `idx` is set iff `parts` holds fine-grained 4 KiB timestamps for `idx`.
    pub(super) has_parts: u64,
    /// Latest write asking per 64 KiB page (`0` = never written).
    pub(super) written: [u64; CHUNK_PAGES],
    /// Lazily allocated 4 KiB part timestamps for pages written in part.
    pub(super) parts: Option<Box<[[u64; PARTS]; CHUNK_PAGES]>>,
}

impl JournalChunk {
    fn new() -> Self {
        Self {
            max_asking: 0,
            sub_max: [0; 4],
            present: 0,
            has_parts: 0,
            written: [0; CHUNK_PAGES],
            parts: None,
        }
    }

    /// The parts of local page `idx` written by an asking after `taken`.
    #[inline]
    pub(super) fn parts_since(&self, idx: usize, taken: u64) -> u16 {
        if (self.has_parts >> idx) & 1 == 0 {
            return WHOLE;
        }
        let Some(table) = self.parts.as_deref() else {
            return WHOLE;
        };
        let mut mask = 0u16;
        for (k, &at) in table[idx].iter().enumerate() {
            if at > taken {
                mask |= 1u16 << k;
            }
        }
        mask
    }
}

impl Journal {
    /// Creates an empty chunked journal (used in tests).
    #[cfg(test)]
    pub(super) fn new() -> Self {
        Self {
            chunks: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
            bucket_max: [0; Self::BUCKETS],
            ahead: Vec::new(),
            ahead_asked: 0,
            kept: false,
        }
    }

    /// Page `page` was found written by asking `now`: the parts in `parts`
    /// (a bit each). The asking that found it written before (0: none).
    /// Strictly O(1): direct chunk array write with zero tree rebalancing or
    /// global sorted-vector merges.
    pub(super) fn note(&mut self, page: usize, parts: u16, now: u64) -> u64 {
        let bucket = (page >> Journal::BUCKET_SHIFT) & (Journal::BUCKETS - 1);
        if now > self.bucket_max[bucket] {
            self.bucket_max[bucket] = now;
        }
        let cid = page >> CHUNK_SHIFT;
        let idx = page & CHUNK_MASK;
        let bit = 1u64 << idx;
        let chunk = self.chunks.entry(cid).or_insert_with(|| Box::new(JournalChunk::new()));
        let before = chunk.written[idx];
        chunk.written[idx] = now;
        chunk.present |= bit;
        if now > chunk.max_asking {
            chunk.max_asking = now;
        }
        let sub = idx >> 4;
        if now > chunk.sub_max[sub] {
            chunk.sub_max[sub] = now;
        }
        if parts == WHOLE || !parts_on() {
            chunk.has_parts &= !bit;
            return before;
        }
        let table = chunk
            .parts
            .get_or_insert_with(|| Box::new([[0u64; PARTS]; CHUNK_PAGES]));
        let all = &mut table[idx];
        if chunk.has_parts & bit == 0 {
            *all = [before; PARTS];
            chunk.has_parts |= bit;
        }
        for (k, at) in all.iter_mut().enumerate() {
            if parts >> k & 1 != 0 {
                *at = now;
            }
        }
        before
    }

    /// Collects `(page, write)` entries in `first..last` into `out` in page order.
    #[inline]
    pub(super) fn range_into(&self, first: usize, last: usize, out: &mut Vec<(usize, u64)>) {
        out.clear();
        if first >= last || self.chunks.is_empty() {
            return;
        }
        let c_first = first >> CHUNK_SHIFT;
        let c_last = (last - 1) >> CHUNK_SHIFT;
        let span = c_last - c_first;
        // Guard against huge sparse virtual spans (e.g. artificial whole-space queries).
        if span >= 2048 && self.chunks.len() < span / 4 {
            let mut matching: Vec<usize> = self
                .chunks
                .keys()
                .copied()
                .filter(|&cid| cid >= c_first && cid <= c_last)
                .collect();
            matching.sort_unstable();
            for cid in matching {
                let Some(chunk) = self.chunks.get(&cid) else { continue };
                let lo = if cid == c_first { first & CHUNK_MASK } else { 0 };
                let hi = if cid == c_last { ((last - 1) & CHUNK_MASK) + 1 } else { CHUNK_PAGES };
                let mut bits = chunk.present & chunk_range_mask(lo, hi);
                let base_page = cid << CHUNK_SHIFT;
                while bits != 0 {
                    let idx = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    out.push((base_page + idx, chunk.written[idx]));
                }
            }
            return;
        }
        for cid in c_first..=c_last {
            let Some(chunk) = self.chunks.get(&cid) else { continue };
            let lo = if cid == c_first { first & CHUNK_MASK } else { 0 };
            let hi = if cid == c_last { ((last - 1) & CHUNK_MASK) + 1 } else { CHUNK_PAGES };
            let mut bits = chunk.present & chunk_range_mask(lo, hi);
            let base_page = cid << CHUNK_SHIFT;
            while bits != 0 {
                let idx = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                out.push((base_page + idx, chunk.written[idx]));
            }
        }
    }

    /// Collects `(page, write)` entries in `first..last` in page order.
    #[inline]
    pub(super) fn range_vec(&self, first: usize, last: usize) -> Vec<(usize, u64)> {
        let mut out = Vec::new();
        self.range_into(first, last, &mut out);
        out
    }

    /// The parts of `page` written by an asking after `taken`.
    #[inline]
    pub(super) fn parts_since(&self, page: usize, taken: u64) -> u16 {
        let cid = page >> CHUNK_SHIFT;
        let idx = page & CHUNK_MASK;
        match self.chunks.get(&cid) {
            Some(chunk) => chunk.parts_since(idx, taken),
            None => WHOLE,
        }
    }

    #[cfg(test)]
    pub(super) fn written_at(&self, page: usize) -> Option<u64> {
        let chunk = self.chunks.get(&(page >> CHUNK_SHIFT))?;
        let w = chunk.written[page & CHUNK_MASK];
        (w != 0).then_some(w)
    }
}


/// Zero-allocation query of the parts of each page written after `taken`
/// (a bit per 4 KiB), reusing `out`.
pub(crate) fn parts_written_into(pages: &[(usize, u64)], out: &mut Vec<u16>) {
    out.clear();
    if pages.is_empty() {
        return;
    }
    let j = journal();
    out.reserve(pages.len());
    for &(page, taken) in pages {
        out.push(j.parts_since(page, taken));
    }
}

/// Numbers the askings; 0 is "never". Counted up with the journal held
/// (shared will do: what notes an answer holds it alone).
pub(super) static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(super) fn next_asking() -> u64 {
    ASKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
}

/// A title-memory range whose changed pages another subsystem needs to read.
pub(crate) struct Tracked {
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) seen: Mutex<BTreeMap<usize, u64>>,
}

/// Tracks a runtime GPU-memory range, including physical-page views when
/// `views` is true. Other process memory is not tracked.
pub(crate) fn track(start: usize, len: usize, views: bool) -> Option<Tracked> {
    let end = start.checked_add(len)?;
    if len == 0 || writes(start, end, views).is_none() {
        return None;
    }
    Some(Tracked {
        start,
        end,
        seen: Mutex::default(),
    })
}

pub(super) struct Journal {
    /// Two-level O(1) chunked page table (`page >> CHUNK_SHIFT` -> 4 MiB chunk).
    /// Eliminates `BTreeMap` pointer-chasing and unbounded `written_flat` O(W)
    /// merges as long sessions explore the map.
    pub(super) chunks: std::collections::HashMap<usize, Box<JournalChunk>, std::hash::BuildHasherDefault<PageHash>>,
    /// L2-resident coarse watermark per 1 MiB address bucket (16 × 64 KiB
    /// pages): `bucket_max[(page >> 4) & 16383]` covers 16 GiB without modulo
    /// aliasing and holds an upper bound on the latest write asking of any
    /// page in that bucket.
    pub(super) bucket_max: [u64; Self::BUCKETS],
    /// Page ranges asked ahead for a submission's refreshes ([`ask_ahead`])
    /// and the asking that did: `writes` answers for a range inside one
    /// from the journal, without another kernel call.
    pub(super) ahead: Vec<(usize, usize)>,
    pub(super) ahead_asked: u64,
    /// The ahead asking stands for a whole submission ([`ask_once`]): no
    /// other ahead asking is made, and `ahead` stays, until
    /// [`ask_once_end`].
    pub(super) kept: bool,
}

impl Journal {
    pub(super) const BUCKET_SHIFT: usize = 4; // 16 * 64 KiB = 1 MiB per bucket
    pub(super) const BUCKETS: usize = 16384; // 16 GiB span (128 KiB L2 resident)
}

/// Read by many threads at once (a submission's refreshes run on several),
/// written only to note an answer: the kernel is asked, and view memory
/// guarded, with the range held in [`ASKING`] and not under this lock. Under
/// one lock for all of it those threads ran one at a time: 22 of 96 looks at
/// the submitting thread, and one in six of those at the six threads beside
/// it, found it waiting for that lock (run pooloff1).
pub(super) static JOURNAL: RwLock<Journal> = RwLock::new(Journal {
    chunks: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
    bucket_max: [0; Journal::BUCKETS],
    ahead: Vec::new(),
    ahead_asked: 0,
    kept: false,
});

/// Lock-free mirror of `JOURNAL.kept` so per-flush `ask_ahead` / `ask_ahead_done`
/// callers can skip allocating range vectors and taking `JOURNAL` locks when a
/// submission-wide `ask_once` already stands.
pub(super) static KEPT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a submission-wide [`ask_once`] asking currently stands.
#[inline]
pub(crate) fn is_kept() -> bool {
    KEPT.load(std::sync::atomic::Ordering::Acquire)
}

pub(super) fn journal() -> std::sync::RwLockReadGuard<'static, Journal> {
    if let Ok(j) = JOURNAL.try_read() {
        return j;
    }
    waited(1, || JOURNAL.read().unwrap_or_else(|e| e.into_inner()))
}

pub(super) fn journal_mut() -> std::sync::RwLockWriteGuard<'static, Journal> {
    if let Ok(j) = JOURNAL.try_write() {
        return j;
    }
    waited(2, || JOURNAL.write().unwrap_or_else(|e| e.into_inner()))
}

/// Since the last line: waits and nanoseconds of waiting, of all threads, for
/// the ranges held ([`ASKING`]), the journal to read it, the journal to note
/// in it, and the guards (faults of the title's among them).
#[cfg(feature = "diagnostics")]
pub(super) static WAITS: [[std::sync::atomic::AtomicU64; 2]; 4] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 4];

#[cfg(feature = "diagnostics")]
pub(super) fn waited<T>(what: usize, f: impl FnOnce() -> T) -> T {
    use std::sync::atomic::Ordering::Relaxed;
    let began = std::time::Instant::now();
    let got = f();
    WAITS[what][0].fetch_add(1, Relaxed);
    WAITS[what][1].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
    got
}

#[cfg(not(feature = "diagnostics"))]
pub(super) fn waited<T>(_: usize, f: impl FnOnce() -> T) -> T {
    f()
}

/// [`WAITS`], taken, for the log: per frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn lock_waits(frames: f64) -> String {
    let of = |what: usize| {
        let [n, ns] = [0, 1].map(|i| WAITS[what][i].swap(0, std::sync::atomic::Ordering::Relaxed));
        format!("{:.0} {:.2} ms", n as f64 / frames, ns as f64 / 1e6 / frames)
    };
    let [locked, waiting, holding, unlocked, opening, fell] =
        std::array::from_fn(|i| FAULTS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    format!(
        "ranges held {}, journal read {}, journal noted in {}, guards {}; write faults opened under the guards' lock {locked:.0} \
         ({:.2} ms waiting for it, {:.2} ms holding it), without it {unlocked:.0} ({:.2} ms), going the locked way after all \
         {fell:.0} (VICTORY_FAULT_UNLOCKED)",
        of(0),
        of(1),
        of(2),
        of(3),
        waiting / 1e6,
        holding / 1e6,
        opening / 1e6
    )
}

/// The page ranges some thread is asking about: asking forgets what it
/// answers, so until the answer is in the journal no other thread may ask
/// about any of the same pages (it would be told they were not written).
/// Taken before the journal's lock, never under it.
pub(super) static ASKING: (Mutex<Vec<(usize, usize)>>, Condvar) = (Mutex::new(Vec::new()), Condvar::new());

/// Pages `[first, last)` held in [`ASKING`] until dropped.
pub(super) struct Asking(pub(super) usize, usize);

impl Asking {
    pub(super) fn hold(first: usize, last: usize) -> Asking {
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        if held.iter().any(|&(a, b)| a < last && first < b) {
            held = waited(0, || {
                let mut held = held;
                while held.iter().any(|&(a, b)| a < last && first < b) {
                    held = ASKING.1.wait(held).unwrap_or_else(|e| e.into_inner());
                }
                held
            });
        }
        held.push((first, last));
        Asking(first, last)
    }

    /// Everything: an asking for a whole submission.
    pub(super) fn hold_all() -> Asking {
        Asking::hold(0, usize::MAX)
    }
}

impl Drop for Asking {
    fn drop(&mut self) {
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = held.iter().position(|&r| r == (self.0, self.1)) {
            held.swap_remove(i);
        }
        drop(held);
        ASKING.1.notify_all();
    }
}

thread_local! {
    /// Room for the kernel's answer (Cell-based so it is re-entrancy safe).
    pub(super) static FOUND: std::cell::Cell<Vec<usize>> = const { std::cell::Cell::new(Vec::new()) };
}

/// The pages of `[first, last)` the kernel says were written since it was
/// Phase A X-ray: `[0]=ask_once_calls, [1]=ask_once_groups, [2]=gww_calls, [3]=gww_ns, [4]=gww_dirty_4k`.
pub(crate) static XRAY_KERNEL: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// last asked, in order, each once, with their written parts; `None` if the range is not write-watched
/// memory of one reservation. The caller holds the range ([`Asking`]).
pub(super) fn kernel_written(first: usize, last: usize) -> Option<Vec<(usize, u16)>> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let mut found = FOUND.take();
    let mut count = (last - first) * PAGE / KERNEL_PAGE;
    if found.len() < count {
        found.resize(count, 0);
    }
    let mut granularity = 0;
    let started = std::time::Instant::now();
    // SAFETY: the answer buffer holds `count` entries.
    let failed = unsafe {
        GetWriteWatch(
            WRITE_WATCH_FLAG_RESET,
            (first * PAGE) as *const _,
            (last - first) * PAGE,
            found.as_mut_ptr().cast(),
            &mut count,
            &mut granularity,
        )
    } != 0;
    let elapsed_ns = started.elapsed().as_nanos() as u64;
    XRAY_KERNEL[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    XRAY_KERNEL[3].fetch_add(elapsed_ns, std::sync::atomic::Ordering::Relaxed);
    if !failed {
        XRAY_KERNEL[4].fetch_add(count as u64, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(feature = "diagnostics")]
    {
        tally(10, u64::from(failed));
        tally(11, elapsed_ns);
    }
    if failed {
        FOUND.set(found);
        return None;
    }
    #[cfg(feature = "diagnostics")]
    {
        tally(12, count as u64);
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        add(C::WatchUs, elapsed_ns / 1000);
        slow(elapsed_ns / 1000);
        tally(0, 1);
        tally(1, ((last - first) * (PAGE >> 10)) as u64);
    }
    let mut pages: Vec<(usize, u16)> = Vec::new();
    for &at in &found[..count] {
        let (page, part) = (at / PAGE, 1u16 << (at % PAGE / KERNEL_PAGE));
        match pages.last_mut() {
            Some((last, parts)) if *last == page => *parts |= part,
            _ => pages.push((page, part)),
        }
    }
    FOUND.set(found);
    Some(pages)
}

/// Default gap for coalescing write-watch ranges into one kernel call:
/// walking the pages between them costs less than another kernel call (a
/// call that resets written pages costs 30-70 microseconds whatever the
/// range). Overridable via `VICTORY_WATCH_GAP_KB` (64 KiB..=64 MiB).
pub(super) const AHEAD_GAP: usize = (16 << 20) / PAGE;
/// The most one asking covers (its answer needs 8 bytes per 4 KiB page).
pub(super) const AHEAD_MAX: usize = (1 << 30) / PAGE;

pub(super) fn ahead_gap_from_kb(kb: Option<usize>) -> usize {
    match kb {
        None => AHEAD_GAP,
        Some(kb) => ((kb.clamp(64, 65536) << 10) / PAGE).max(1),
    }
}

pub(super) fn ahead_gap() -> usize {
    static GAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *GAP.get_or_init(|| {
        let kb = std::env::var("VICTORY_WATCH_GAP_KB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok());
        ahead_gap_from_kb(kb)
    })
}

/// Asks the kernel about many ranges `(start, end)` at once, before the
/// [`writes`] of each: ranges close together are one asking, and `writes`
/// then answers from the journal until [`ask_ahead_done`]. The world's
/// submissions refresh thousands of host copies (6,664 askings a frame,
/// 456 ms, in run 14). Ranges that are not write-watched, or lie alone, are
/// left to `writes`.
pub(crate) fn ask_ahead(ranges: &[(usize, usize)]) {
    // The submission's one asking stands ([`ask_once`]): skip scanning,
    // allocating, and sorting when `ask_once` already covers this submission.
    if is_kept() {
        return;
    }
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        // Not view memory known by its bits: the kernel would refuse the
        // asking (and, asked together with others, theirs).
        .filter(|r| r.0 < r.1 && !published(r.0, r.1))
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .collect();
    if pieces.len() < 2 {
        return;
    }
    pieces.sort_unstable();
    if journal().kept {
        return;
    }
    let _all = Asking::hold_all();
    let (mut asked, mut written) = (Vec::new(), Vec::new());
    let gap = ahead_gap();
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len()
            && pieces[k].0 <= last + gap
            && last.max(pieces[k].1) - first <= AHEAD_MAX
        {
            last = last.max(pieces[k].1);
            k += 1;
        }
        ask_run(&pieces[i..k], &mut asked, &mut written);
        i = k;
    }
    sort_ahead(&mut asked);
    note_hot(&written);
    let mut j = journal_mut();
    j.ahead_asked = next_asking();
    j.ahead = asked;
    let now = j.ahead_asked;
    for (page, parts) in written {
        j.note(page, parts, now);
    }
}

/// Normalizes `ahead` into sorted, disjoint page ranges so lookups run in O(log n).
pub(super) fn sort_ahead(ahead: &mut Vec<(usize, usize)>) {
    if ahead.len() < 2 {
        return;
    }
    ahead.sort_unstable();
    let mut write = 0;
    for i in 1..ahead.len() {
        let (a, b) = ahead[i];
        if a <= ahead[write].1 {
            ahead[write].1 = ahead[write].1.max(b);
        } else {
            write += 1;
            ahead[write] = (a, b);
        }
    }
    ahead.truncate(write + 1);
}

#[inline]
pub(super) fn ahead_holds(ahead: &[(usize, usize)], first: usize, last: usize) -> bool {
    let idx = ahead.partition_point(|&(a, _)| a <= first);
    idx > 0 && ahead[idx - 1].1 >= last
}

/// Since the last frame line: the kernel askings that took a millisecond
/// or more, their microseconds, and the longest asking's. An asking walks
/// page tables, some ten microseconds for most ranges; in run 75 the 2,644
/// askings of a frame took 219 ms in the lines where the pass over the
/// heap's views ran long, 25-50 ms in the others. These numbers say
/// whether a few askings wait for something or all of them are slow.
#[cfg(feature = "diagnostics")]
pub(super) static SLOW: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
pub(super) fn slow(us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if us >= 1000 {
        SLOW[0].fetch_add(1, Relaxed);
        SLOW[1].fetch_add(us, Relaxed);
    }
    SLOW[2].fetch_max(us, Relaxed);
}

/// [`SLOW`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn slow_asks() -> [u64; 3] {
    [0, 1, 2].map(|i| SLOW[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Whether a thread asks, between a submission's askings, about the memory
/// they found written (`VICTORY_ASK_EARLY=<ms>` between its rounds; off
/// unless given: in run cpu-2 the submissions' own askings were none the
/// cheaper for its 650 a frame, 12 to 18 ms where 9 were).
///
/// An asking's cost is the pages it finds written and resets, some 1.4
/// microseconds each, and the title writes 7,000 a frame: the first
/// submission that refreshes its 174 MB heap stood 8 to 10 ms in one call
/// (session play-1125-0203). Asked a little at a time while the title
/// records, the same pages are in the journal when the submission comes, and
/// its own asking finds those written since.
///
/// Nothing is seen later than before: a page goes into the journal as found
/// written by an asking of its own number, as from any thread that asks, and
/// the submission still asks for itself. A page the title writes again after
/// such a round faults once more.
pub(super) fn early() -> Option<std::time::Duration> {
    static EVERY: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let ms = match std::env::var("VICTORY_ASK_EARLY") {
            Ok(v) => v.trim().parse::<f64>().unwrap_or(2.0),
            Err(_) => 0.0,
        };
        std::time::Duration::try_from_secs_f64(ms / 1000.0).ok().filter(|d| !d.is_zero())
    })
}

/// The pieces of memory (by [`EARLY_PIECE`] pages) that submissions' askings
/// found written lately: how many pages each, halved every round of 64.
pub(super) static HOT: Mutex<BTreeMap<usize, u32>> = Mutex::new(BTreeMap::new());
/// The pieces asked in a round, at most.
pub(super) const EARLY_MOST: usize = 24;
/// The pages of a piece: 2 MiB.
pub(super) const EARLY_PIECE: usize = (2 << 20) / PAGE;
/// Told when a submission asked.
pub(super) static HOT_MOVED: Condvar = Condvar::new();

/// Since the last frame line: pieces asked early, the microseconds of it.
pub(super) static EARLY: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`EARLY`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn early_asks() -> [u64; 2] {
    [0, 1].map(|i| EARLY[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// A submission's asking found `written` (pages).
pub(super) fn note_hot(written: &[(usize, u16)]) {
    let Some(every) = early() else {
        return;
    };
    let mut hot = HOT.lock().unwrap_or_else(|e| e.into_inner());
    for (page, _) in written {
        let n = hot.entry(page / EARLY_PIECE).or_default();
        *n = (*n + 1).min(1 << 10);
    }
    HOT_MOVED.notify_one();
    drop(hot);
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("victory-ask-early".into()).spawn(move || ask_early(every));
    });
}

pub(super) fn ask_early(every: std::time::Duration) {
    use std::sync::atomic::Ordering::Relaxed;
    // So many rounds without a submission's asking: wait for one.
    const IDLE: u32 = 100;
    let mut round = 0u32;
    let mut idle = 0;
    let mut last = 0u64;
    loop {
        std::thread::sleep(every);
        let pieces: Vec<usize> = {
            let mut hot = HOT.lock().unwrap_or_else(|e| e.into_inner());
            let now = ASKED.load(Relaxed);
            idle = if now == last { idle + 1 } else { 0 };
            while idle > IDLE {
                hot = HOT_MOVED.wait(hot).unwrap_or_else(|e| e.into_inner());
                idle = 0;
            }
            round += 1;
            if round % 64 == 0 {
                hot.retain(|_, n| {
                    *n /= 2;
                    *n > 0
                });
            }
            // The most written: a piece with a few pages is as dear to ask as
            // one with many.
            let mut most: Vec<(u32, usize)> = hot.iter().filter(|h| *h.1 >= 16).map(|(&p, &n)| (n, p)).collect();
            most.sort_unstable_by(|a, b| b.cmp(a));
            most.into_iter().take(EARLY_MOST).map(|(_, p)| p).collect()
        };
        let began = std::time::Instant::now();
        let mut asked = 0;
        for piece in pieces {
            // (A submission's asking stands: what it holds is answered from
            // the journal, and costs nothing here.)
            if published(piece * EARLY_PIECE * PAGE, (piece + 1) * EARLY_PIECE * PAGE) {
                continue;
            }
            asked += 1;
            let _ = writes(piece * EARLY_PIECE * PAGE, (piece + 1) * EARLY_PIECE * PAGE, false);
        }
        EARLY[0].fetch_add(asked, Relaxed);
        EARLY[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        last = ASKED.load(Relaxed);
    }
}

/// The submission's refreshes are done: `writes` asks the kernel again.
pub(crate) fn ask_ahead_done() {
    if is_kept() {
        return;
    }
    let mut j = journal_mut();
    if !j.kept {
        j.ahead.clear();
    }
}

/// Whether a submission asks the kernel once, before its first refresh,
/// about every range its lists refresh (`VICTORY_ASK_ONCE=1`; off by
/// default).
///
/// A submission's refreshes are done in groups, between the title's own
/// buffer copies (each copy flushes the refreshes recorded before it), and
/// every group asked the kernel again: 2,644 askings a frame, 70 a
/// submission. With the switch the journal answers all of them from one
/// asking made when the submission starts.
///
/// What changes: memory the title's other threads write while the
/// submission is being prepared is seen by the next submission's asking,
/// not by this one's later groups. What this submission's lists read was
/// written before they were submitted, so before the asking. Our own
/// writes into title memory while preparing are told to the journal
/// ([`wrote`]) or end the asking ([`ask_once_end`]).
pub(crate) fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default since run 81 (with card buffers: 375-450 ms a frame
    // against 573-647, the picture unchanged over four minutes);
    // `VICTORY_ASK_ONCE=0` asks per range, as before.
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASK_ONCE").is_none_or(|v| v != "0"))
}

/// Whether [`ask_once`] issues disjoint `GetWriteWatch` groups in parallel on
/// the `WIDE` worker pool (`VICTORY_WIDE_WATCH=1`: parallel; off by default
/// because concurrent `GetWriteWatch` calls contend on Windows kernel VAD/PFN
/// locks on 6-core CPUs).
pub(super) fn wide_watch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_WATCH").is_some_and(|v| v == "1"))
}

/// Groups sorted page ranges into strictly disjoint `(start_idx, end_idx)` runs
/// bounded by [`ahead_gap`] and [`AHEAD_MAX`].
#[cfg(test)]
pub(super) fn group_disjoint_pieces(pieces: &[(usize, usize)]) -> Vec<(usize, usize)> {
    group_disjoint_pieces_with_gap(pieces, ahead_gap())
}

#[cfg(test)]
pub(super) fn group_disjoint_pieces_with_gap(pieces: &[(usize, usize)], gap: usize) -> Vec<(usize, usize)> {
    let mut groups = Vec::new();
    group_disjoint_pieces_into(pieces, gap, &mut groups);
    groups
}

#[cfg(test)]
pub(super) fn group_disjoint_pieces_into(
    pieces: &[(usize, usize)],
    gap: usize,
    groups: &mut Vec<(usize, usize)>,
) {
    regions::with_regions(|cache| {
        group_disjoint_pieces_with_regions(pieces, gap, cache, groups);
    });
}

/// Maximum span (256 MiB) for coalescing disjoint pieces across gaps > `AHEAD_GAP`
/// inside the same verified contiguous `MEM_PRIVATE + MEM_COMMIT` region.
pub(super) const WIDE_REGION_MAX: usize = (256 << 20) / PAGE;

pub(super) fn group_disjoint_pieces_with_regions(
    pieces: &[(usize, usize)],
    gap: usize,
    cache: Option<&regions::RegionCache>,
    groups: &mut Vec<(usize, usize)>,
) {
    groups.clear();
    if pieces.is_empty() {
        return;
    }
    let Some(cache) = cache else {
        let mut i = 0;
        while i < pieces.len() {
            let first = pieces[i].0;
            let mut last = pieces[i].1;
            let mut k = i + 1;
            while k < pieces.len()
                && pieces[k].0 <= last + gap
                && last.max(pieces[k].1) - first <= AHEAD_MAX
            {
                last = last.max(pieces[k].1);
                k += 1;
            }
            groups.push((i, k));
            i = k;
        }
        return;
    };

    let entries = cache.entries();
    let wide_on = regions::watch_region_wide_on();
    // Single O(P + R) two-pointer sweep over sorted `pieces` and sorted `entries`.
    let mut start_idx = 0usize;
    let mut i = 0usize;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        while start_idx < entries.len() && entries[start_idx].1.end <= first {
            start_idx += 1;
        }
        let first_reg = (start_idx < entries.len() && entries[start_idx].0 <= first)
            .then(|| entries[start_idx]);
        let mut group_base = first_reg.map(|(_, e)| e.alloc_base);
        let mut scan_idx = start_idx;
        let mut k = i + 1;
        while k < pieces.len() {
            let p_start = pieces[k].0;
            let span_end = last.max(pieces[k].1);
            let end_probe = span_end.saturating_sub(1);
            let within_gap = p_start <= last + gap && span_end - first <= AHEAD_MAX;
            // Fast path: `first_reg` already covers the entire candidate span `[first, span_end)`.
            if let Some((s, e)) = first_reg
                && p_start >= s
                && end_probe < e.end
            {
                if e.alloc_base == 0 {
                    break;
                }
                let same_verified =
                    wide_on && e.verified_watched && span_end - first <= WIDE_REGION_MAX;
                if same_verified || within_gap {
                    last = span_end;
                    k += 1;
                    continue;
                }
                break;
            }
            if !within_gap || group_base == Some(0) {
                break;
            }
            // Sweep entries overlapping `[first, span_end)` monotonically to catch
            // intervening reservation boundaries or uncommitted/unwatchable holes.
            let mut probe = scan_idx;
            let mut candidate_base = group_base;
            let mut ok = true;
            while probe < entries.len() && entries[probe].0 < span_end {
                let (_, ee) = entries[probe];
                if ee.end <= first {
                    probe += 1;
                    continue;
                }
                if ee.alloc_base == 0 {
                    ok = false;
                    break;
                }
                match candidate_base {
                    Some(b) if b != ee.alloc_base => {
                        ok = false;
                        break;
                    }
                    None => candidate_base = Some(ee.alloc_base),
                    _ => {}
                }
                if ee.end <= span_end {
                    probe += 1;
                } else {
                    break;
                }
            }
            if ok {
                group_base = candidate_base;
                scan_idx = probe;
                last = span_end;
                k += 1;
            } else {
                break;
            }
        }
        groups.push((i, k));
        i = k;
    }
}

/// With [`once`]: asks about `ranges` (everything a submission's lists
/// refresh) in a single pass—coalescing nearby ranges, querying disjoint
/// reservations in parallel when `VICTORY_WIDE_WATCH` is enabled, and updating
/// the journal and flat snapshot once—then lets that asking stand until
/// [`ask_once_end`].
pub(crate) fn ask_once(ranges: &[(usize, usize)]) {
    if !once() {
        return;
    }
    XRAY_KERNEL[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    ask_once_end();
    type AskSlots = Vec<Mutex<(Vec<(usize, usize)>, Vec<(usize, u16)>)>>;
    thread_local! {
        static ASK_SCRATCH: std::cell::Cell<(
            Vec<(usize, usize)>,
            Vec<(usize, usize)>,
            Vec<(usize, usize)>,
            Vec<(usize, u16)>,
            AskSlots,
        )> = const {
            std::cell::Cell::new((Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()))
        };
    }
    let fast_batch = {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_SUBMIT_FAST_BATCH").is_none_or(|v| v != "0"))
    };
    let (mut pieces, mut groups, mut ahead, mut written, mut slots_buf) = ASK_SCRATCH.take();
    pieces.clear();
    pieces.extend(
        ranges
            .iter()
            .filter(|r| r.0 < r.1 && !published(r.0, r.1))
            .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE))),
    );
    if pieces.is_empty() {
        ASK_SCRATCH.set((pieces, groups, ahead, written, slots_buf));
        return;
    }
    pieces.sort_unstable();
    pieces.dedup();
    regions::with_regions(|cache| {
        if let Some(c) = cache {
            let entries = c.entries();
            let mut r = 0usize;
            pieces.retain(|&(s, e)| {
                while r < entries.len() && entries[r].1.end <= s {
                    r += 1;
                }
                !(r < entries.len()
                    && entries[r].0 <= s
                    && entries[r].1.alloc_base == 0
                    && entries[r].1.end >= e)
            });
        }
        group_disjoint_pieces_with_regions(&pieces, ahead_gap(), cache, &mut groups);
    });
    if pieces.is_empty() {
        ASK_SCRATCH.set((pieces, groups, ahead, written, slots_buf));
        return;
    }
    XRAY_KERNEL[1].fetch_add(groups.len() as u64, std::sync::atomic::Ordering::Relaxed);

    ahead.clear();
    written.clear();
    let _all = Asking::hold_all();
    let use_wide = wide_watch() && {
        if !fast_batch {
            groups.len() >= 2
        } else if groups.len() >= 3 {
            true
        } else if groups.len() == 2 {
            // Avoid waking the `wide` pool for tiny 2-group queries (< 2 MiB total).
            let total_pages: usize = pieces.iter().map(|&(s, e)| e.saturating_sub(s)).sum();
            total_pages >= 512
        } else {
            false
        }
    };
    if use_wide {
        let group_count = groups.len();
        if slots_buf.len() < group_count {
            slots_buf.resize_with(group_count, || Mutex::new((Vec::new(), Vec::new())));
        }
        let shared = std::sync::Arc::new((std::mem::take(&mut pieces), std::mem::take(&mut groups)));
        let slots = std::sync::Arc::new(std::mem::take(&mut slots_buf));
        let shared_w = shared.clone();
        let slots_w = slots.clone();
        crate::shadow::wide_each_one(group_count, move |g| {
            let (s, e) = shared_w.1[g];
            let mut slot = slots_w[g].lock().unwrap_or_else(|e| e.into_inner());
            let (ref mut a, ref mut w) = *slot;
            a.clear();
            w.clear();
            ask_run_all(&shared_w.0[s..e], a, w);
        });
        for slot in slots.iter().take(group_count) {
            let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
            ahead.append(&mut guard.0);
            written.append(&mut guard.1);
        }
        // Reclaim full vector capacities now that `wide_each_one` has joined.
        if let Ok((p, g)) = std::sync::Arc::try_unwrap(shared) {
            pieces = p;
            groups = g;
        }
        if let Ok(s) = std::sync::Arc::try_unwrap(slots) {
            slots_buf = s;
        }
    } else {
        for &(s, e) in &groups {
            ask_run_all(&pieces[s..e], &mut ahead, &mut written);
        }
    }

    sort_ahead(&mut ahead);
    note_hot(&written);
    {
        let mut j = journal_mut();
        let now = next_asking();
        j.ahead_asked = now;
        for &(page, parts) in &written {
            j.note(page, parts, now);
        }
        let kept = !ahead.is_empty();
        j.kept = kept;
        KEPT.store(kept, std::sync::atomic::Ordering::Release);
        std::mem::swap(&mut j.ahead, &mut ahead);
    }
    ahead.clear();
    written.clear();
    ASK_SCRATCH.set((pieces, groups, ahead, written, slots_buf));
}

/// The submission's one asking stands no longer: its refreshes are done,
/// or title memory was written in a way the journal was not told.
pub(crate) fn ask_once_end() {
    if !is_kept() {
        return;
    }
    let mut j = journal_mut();
    if j.kept {
        j.kept = false;
        KEPT.store(false, std::sync::atomic::Ordering::Release);
        j.ahead.clear();
    }
}

/// We wrote title memory `[at, at + len)` while a submission's one asking
/// stands (the title's buffer copies, done at submission): its pages count
/// as written after that asking, so the refreshes that follow copy them.
pub(crate) fn wrote(at: usize, len: usize) {
    let mut j = journal_mut();
    if !j.kept || len == 0 {
        return;
    }
    let now = next_asking();
    // What is copied from now on counts as copied after these writes (fork
    // PR 410): answers older than the writes in them made every refresh
    // until the next asking copy the pages again.
    j.ahead_asked = now;
    for page in at / PAGE..at.saturating_add(len).div_ceil(PAGE) {
        j.note(page, WHOLE, now);
    }
    for (_, others) in elsewhere(at, len) {
        for other in others {
            j.note(other / PAGE, WHOLE, now);
        }
    }
}

/// The blocks of `[at, at + len)` whose pages the title shows at other
/// addresses too, and there.
pub(super) fn elsewhere(at: usize, len: usize) -> Vec<(usize, Vec<usize>)> {
    if !view_guard() || len == 0 {
        return Vec::new();
    }
    crate::inplace::shown_elsewhere(at / BLOCK * BLOCK, at.saturating_add(len))
}

/// Like [`ask_run`], but also queries singleton pieces (`pieces.len() == 1`) so
/// [`ask_once`] completes every write-watched range in a single pass without a
/// second `ask_rest` sweep.
pub(super) fn ask_run_all(pieces: &[(usize, usize)], asked: &mut Vec<(usize, usize)>, written: &mut Vec<(usize, u16)>) {
    if pieces.is_empty() {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if let Some(pages) = kernel_written(first, last) {
        regions::note_watched_span(first, last);
        written.extend(pages);
        asked.push((first, last));
        return;
    }
    if pieces.len() == 1 {
        regions::note_unwatchable_span(first, last);
        return;
    }
    regions::note_failed_span(first, last);
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run_all(a, asked, written);
    ask_run_all(b, asked, written);
}

/// One kernel asking for `pieces` (page ranges in order); by halves if it
/// fails, as a run across two reservations or into memory that is not
/// write-watched does. A piece alone is left to [`writes`]. Adds what was
/// asked to `asked` and the pages found written to `written`.
pub(super) fn ask_run(pieces: &[(usize, usize)], asked: &mut Vec<(usize, usize)>, written: &mut Vec<(usize, u16)>) {
    if pieces.len() < 2 {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if let Some(pages) = kernel_written(first, last) {
        written.extend(pages);
        asked.push((first, last));
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run(a, asked, written);
    ask_run(b, asked, written);
}

/// What [`writes`] would say of `[start, end)` from the journal alone, if
/// the range lies in one asked ahead ([`ask_ahead`], [`ask_once`]): the
/// pages written since tracking began and the asking that last found each
/// written, with the number of the asking that stands (as [`writes`] gives
/// it). `None` if the kernel would have to be asked.
pub(crate) fn asked(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let j = journal();
    ahead_holds(&j.ahead, first, last)
        .then(|| (j.ahead_asked, j.range_vec(first, last)))
}

/// The pages of `[start, end)` (whole pages) as last written, for pages
/// written since tracking began: `(page number, asking)` in page order, and
/// this asking's number, which is higher than any in the list but those the
/// kernel just reported. `None` if the memory is not write-watched (nor,
/// with `guarded`, view memory, which is then guarded).
pub(crate) fn writes(start: usize, end: usize, guarded: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    let mut out = Vec::new();
    let now = writes_into(start, end, guarded, &mut out)?;
    Some((now, out))
}

/// Zero-allocation version of [`writes`] reusing caller-owned `out`.
pub(crate) fn writes_into(
    start: usize,
    end: usize,
    guarded: bool,
    out: &mut Vec<(usize, u64)>,
) -> Option<u64> {
    // Guarding asks Windows about the pages and protects them: a lazy view
    // is none to it yet. (Not so a view in the books alone, which is
    // guarded there: [`use_soft_views`].)
    if guarded && soft().is_none() {
        materialize(start, end.saturating_sub(start));
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // Asked ahead with the submission's other ranges: the journal has it.
    {
        let j = journal();
        if ahead_holds(&j.ahead, first, last) {
            j.range_into(first, last, out);
            return Some(j.ahead_asked);
        }
    }
    // Read-only since an asking noted it: the bits first, then the journal.
    if guarded && published(start, end) {
        #[cfg(feature = "diagnostics")]
        {
            tally(2, 1);
            crate::faultbook::note(crate::faultbook::What::Known, first, last, 0);
        }
        let j = journal();
        j.range_into(first, last, out);
        return Some(next_asking());
    }
    // Asked, and the answer noted, with the range held: nothing else asks
    // about any of it in between.
    let _range = Asking::hold(first, last);
    {
        let j = journal();
        if ahead_holds(&j.ahead, first, last) {
            j.range_into(first, last, out);
            return Some(j.ahead_asked);
        }
    }
    let mut guards_asked = false;
    // (View memory read-only by our hand, or cached unwatchable region: the kernel would refuse
    // even when `guarded == false`, so skip the failing `GetWriteWatch` + `VirtualQuery` + write lock.)
    let refused = (light() && PROTECTED.any(first, last)) || regions::is_unwatchable_span(first, last);
    let pages = match if refused { None } else { kernel_written(first, last) } {
        Some(pages) => pages,
        None => {
            if !refused {
                regions::note_unwatchable_span(first, last);
            }
            guards_asked = true;
            if !guarded {
                return None;
            }
            #[cfg(feature = "diagnostics")]
            let guarding = std::time::Instant::now();
            let written = guard(first * PAGE, last * PAGE).map(|pages| pages.into_iter().map(|p| (p, WHOLE)).collect::<Vec<_>>());
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                let us = guarding.elapsed().as_micros() as u64;
                add(C::GuardUs, us);
                if written.is_some() {
                    add(C::Watches, 1);
                    add(C::WatchUs, us);
                    slow(us);
                }
            }
            written?
        }
    };
    if pages.is_empty() {
        // Nothing to note: the others may go on reading.
        let j = journal();
        j.range_into(first, last, out);
        return Some(next_asking());
    }
    let now = {
        let mut j = journal_mut();
        let now = next_asking();
        for &(page, parts) in &pages {
            j.note(page, parts, now);
        }
        j.range_into(first, last, out);
        now
    };
    // Noted: what the guards made clean of it is known by its bits from
    // now on. (The range is still held: no other asking of any of it came
    // between.)
    if guards_asked && light() {
        publish(&pages.iter().map(|p| p.0).collect::<Vec<_>>());
    }
    Some(now)
}

/// Slow-path range asking without materializing a caller `(page, write)` vector:
/// used by `Shadow::update_free` when a range was neither covered by `ask_once`
/// nor `published` under the fast single-lock path.
pub(crate) fn ask_range(start: usize, end: usize, guarded: bool) -> Option<u64> {
    if guarded && soft().is_none() {
        materialize(start, end.saturating_sub(start));
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let _range = Asking::hold(first, last);
    {
        let j = journal();
        if ahead_holds(&j.ahead, first, last) {
            return Some(j.ahead_asked);
        }
    }
    if guarded && published(start, end) {
        #[cfg(feature = "diagnostics")]
        {
            tally(2, 1);
            crate::faultbook::note(crate::faultbook::What::Known, first, last, 0);
        }
        return Some(next_asking());
    }
    let mut guards_asked = false;
    let refused = (light() && PROTECTED.any(first, last)) || regions::is_unwatchable_span(first, last);
    let pages = match if refused { None } else { kernel_written(first, last) } {
        Some(pages) => pages,
        None => {
            if !refused {
                regions::note_unwatchable_span(first, last);
            }
            guards_asked = true;
            if !guarded {
                return None;
            }
            #[cfg(feature = "diagnostics")]
            let guarding = std::time::Instant::now();
            let written = guard(first * PAGE, last * PAGE)
                .map(|pages| pages.into_iter().map(|p| (p, WHOLE)).collect::<Vec<_>>());
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                let us = guarding.elapsed().as_micros() as u64;
                add(C::GuardUs, us);
                if written.is_some() {
                    add(C::Watches, 1);
                    add(C::WatchUs, us);
                    slow(us);
                }
            }
            written?
        }
    };
    if pages.is_empty() {
        return Some(next_asking());
    }
    let now = {
        let mut j = journal_mut();
        let now = next_asking();
        for &(page, parts) in &pages {
            j.note(page, parts, now);
        }
        now
    };
    if guards_asked && light() {
        publish(&pages.iter().map(|p| p.0).collect::<Vec<_>>());
    }
    Some(now)
}

/// Shared read-only view of the write-watch [`Journal`] held across a batch of
/// distinct host copies so thousands of `nothing_new` checks take `JOURNAL`
/// once per flush or worker chunk instead of once per buffer copy.
pub(crate) struct JournalView(std::sync::RwLockReadGuard<'static, Journal>);

impl JournalView {
    /// Whether `[start, end)` is covered by guard bits or the current
    /// ahead-asking without needing a kernel call. Callers can check this
    /// before taking per-copy `copied` locks.
    #[inline]
    pub(crate) fn covers(&self, start: usize, end: usize) -> bool {
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        published(start, end) || ahead_holds(&self.0.ahead, first, last)
    }

    /// Kind-specialized [`JournalView::covers`]: kernel-watched buffers check
    /// `ahead_holds` directly (skipping the `PUBLISHED` guard bitmap); guarded
    /// view buffers check `published` first.
    #[inline]
    pub(crate) fn covers_kind(&self, start: usize, end: usize, guarded: bool) -> bool {
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        if guarded {
            published(start, end) || ahead_holds(&self.0.ahead, first, last)
        } else {
            ahead_holds(&self.0.ahead, first, last) || published(start, end)
        }
    }

    /// Returns the active asking number if `[start, end)` is already covered by
    /// `ask_once`/`ask_ahead` or guard `published` bits without needing a kernel
    /// or `guard()` call.
    #[inline]
    pub(crate) fn covered_asking(&self, start: usize, end: usize, guarded: bool) -> Option<u64> {
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        if ahead_holds(&self.0.ahead, first, last) {
            return Some(self.0.ahead_asked);
        }
        if guarded && published(start, end) {
            #[cfg(feature = "diagnostics")]
            {
                tally(2, 1);
                crate::faultbook::note(crate::faultbook::What::Known, first, last, 0);
            }
            return Some(next_asking());
        }
        None
    }

    /// Conservative O(1) bucket watermark check: returns `true` only when every
    /// 1 MiB bucket touched by `[start, end)` has `bucket_max <= since` (i.e.
    /// no page in `[start, end)` was written after asking `since`).
    /// Returns `false` conservatively on bucket collision or huge spans (> 64 MiB).
    #[inline]
    pub(crate) fn bucket_clean_since(&self, start: usize, end: usize, since: u64) -> bool {
        if start >= end || since == 0 {
            return start >= end;
        }
        let first_b = (start / PAGE) >> Journal::BUCKET_SHIFT;
        let last_b = ((end - 1) / PAGE) >> Journal::BUCKET_SHIFT;
        if last_b - first_b >= 64 {
            return false;
        }
        let maxes = &self.0.bucket_max;
        for b in first_b..=last_b {
            if maxes[b & (Journal::BUCKETS - 1)] > since {
                return false;
            }
        }
        true
    }

    /// Exact check under this held `JOURNAL` read lock whether no page in
    /// `[start, end)` was recorded written after asking `since`.
    #[inline]
    pub(crate) fn range_clean_since(&self, start: usize, end: usize, since: u64) -> bool {
        if start >= end {
            return true;
        }
        if since == 0 {
            return false;
        }
        if self.bucket_clean_since(start, end, since) {
            return true;
        }
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        let c_first = first >> CHUNK_SHIFT;
        let c_last = (last - 1) >> CHUNK_SHIFT;
        for cid in c_first..=c_last {
            let Some(chunk) = self.0.chunks.get(&cid) else { continue };
            if chunk.max_asking <= since {
                continue;
            }
            let lo = if cid == c_first { first & CHUNK_MASK } else { 0 };
            let hi = if cid == c_last { ((last - 1) & CHUNK_MASK) + 1 } else { CHUNK_PAGES };
            let mut sub_mask = 0u64;
            for s in (lo >> 4)..=((hi - 1) >> 4) {
                if chunk.sub_max[s] > since {
                    sub_mask |= 0xFFFFu64 << (s * 16);
                }
            }
            let mut bits = chunk.present & chunk_range_mask(lo, hi) & sub_mask;
            while bits != 0 {
                let idx = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if chunk.written[idx] > since {
                    return false;
                }
            }
        }
        true
    }

    /// As [`nothing_new`], reusing this already-held `JOURNAL` read lock.
    #[inline]
    pub(crate) fn nothing_new(
        &self,
        start: usize,
        end: usize,
        base: usize,
        copied: &[u64],
        ranged: u64,
    ) -> bool {
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        let known = published(start, end);
        #[cfg(feature = "diagnostics")]
        if known {
            crate::faultbook::note(crate::faultbook::What::Known, first, last, 1);
        }
        nothing_new_in(&self.0, known, first, last, base, copied, ranged)
    }

    /// Single-pass stale-run collector directly over the chunked journal:
    /// updates `copied` to `now` for wholly-covered stale pages and cuts
    /// already-known dirty pages straight to their dirty 4 KiB parts from the
    /// same L1-hot `JournalChunk` — eliminating `writes_into`, `again_at`,
    /// `parts_written_into`, and the second `JOURNAL` read lock.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn collect_stale_runs(
        &self,
        shadow_start: usize,
        shadow_end: usize,
        from: usize,
        to: usize,
        now: u64,
        copied: &mut [u64],
        ranged: u64,
        all_copied: bool,
        runs: &mut Vec<(usize, usize, bool)>,
    ) {
        self.0.collect_stale_runs_in(
            shadow_start,
            shadow_end,
            from,
            to,
            now,
            copied,
            ranged,
            all_copied,
            runs,
        );
    }
}

impl Journal {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn collect_stale_runs_in(
        &self,
        shadow_start: usize,
        shadow_end: usize,
        from: usize,
        to: usize,
        now: u64,
        copied: &mut [u64],
        ranged: u64,
        all_copied: bool,
        runs: &mut Vec<(usize, usize, bool)>,
    ) {
        runs.clear();
        if from >= to {
            return;
        }
        let base = shadow_start / PAGE;
        let first_page = from / PAGE;
        let last_page = (to - 1) / PAGE;
        let c_first = first_page >> CHUNK_SHIFT;
        let c_last = last_page >> CHUNK_SHIFT;

        #[inline(always)]
        fn push_run(runs: &mut Vec<(usize, usize, bool)>, a: usize, b: usize, known: bool) {
            if a >= b {
                return;
            }
            match runs.last_mut() {
                Some((_, end, k)) if *k == known && *end == a => *end = b,
                _ => runs.push((a, b, known)),
            }
        }

        #[inline(always)]
        fn push_known_parts(
            runs: &mut Vec<(usize, usize, bool)>,
            page: usize,
            from: usize,
            to: usize,
            mut parts: u16,
        ) {
            if parts == WHOLE {
                push_run(runs, (page * PAGE).max(from), ((page + 1) * PAGE).min(to), true);
                return;
            }
            let page_base = page * PAGE;
            while parts != 0 {
                let first_k = parts.trailing_zeros() as usize;
                let count = (parts >> first_k).trailing_ones() as usize;
                let a = (page_base + first_k * KERNEL_PAGE).max(from);
                let b = (page_base + (first_k + count) * KERNEL_PAGE).min(to);
                push_run(runs, a, b, true);
                if first_k + count >= PARTS {
                    break;
                }
                parts &= u16::MAX << (first_k + count);
            }
        }

        let sparse_ok = all_copied || ranged != 0;
        for cid in c_first..=c_last {
            let lo = if cid == c_first { first_page & CHUNK_MASK } else { 0 };
            let hi = if cid == c_last { (last_page & CHUNK_MASK) + 1 } else { CHUNK_PAGES };
            let base_page = cid << CHUNK_SHIFT;
            let chunk = self.chunks.get(&cid).map(Box::as_ref);

            if sparse_ok {
                let Some(ch) = chunk else {
                    continue;
                };
                if ranged != 0 && ch.max_asking <= ranged {
                    continue;
                }
                let sub_mask = if ranged != 0 {
                    let mut m = 0u64;
                    for s in (lo >> 4)..=((hi - 1) >> 4) {
                        if ch.sub_max[s] > ranged {
                            m |= 0xFFFFu64 << (s * 16);
                        }
                    }
                    m
                } else {
                    u64::MAX
                };
                let mut bits = ch.present & chunk_range_mask(lo, hi) & sub_mask;
                while bits != 0 {
                    let idx = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let page = base_page + idx;
                    let write = ch.written[idx];
                    let at = &mut copied[page - base];
                    let taken = (*at).max(ranged);
                    if write > taken {
                        if (page * PAGE).max(shadow_start) >= from
                            && ((page + 1) * PAGE).min(shadow_end) <= to
                        {
                            *at = now;
                        }
                        if taken == 0 {
                            push_run(runs, (page * PAGE).max(from), ((page + 1) * PAGE).min(to), false);
                        } else {
                            let parts = ch.parts_since(idx, taken);
                            push_known_parts(runs, page, from, to, parts);
                        }
                    }
                }
                continue;
            }

            // Cold path: some pages in `[lo, hi)` may never have been copied (`copied == 0`).
            for idx in lo..hi {
                let page = base_page + idx;
                let write = chunk.map_or(0, |ch| ch.written[idx]);
                let at = &mut copied[page - base];
                let taken = *at;
                if taken == 0 {
                    if (page * PAGE).max(shadow_start) >= from
                        && ((page + 1) * PAGE).min(shadow_end) <= to
                    {
                        *at = now;
                    }
                    push_run(runs, (page * PAGE).max(from), ((page + 1) * PAGE).min(to), false);
                } else if write > taken {
                    if (page * PAGE).max(shadow_start) >= from
                        && ((page + 1) * PAGE).min(shadow_end) <= to
                    {
                        *at = now;
                    }
                    let parts = chunk.map_or(WHOLE, |ch| ch.parts_since(idx, taken));
                    push_known_parts(runs, page, from, to, parts);
                }
            }
        }
    }
}

/// Runs `f` with a single shared read lock on the write-watch [`Journal`].
/// Never call [`writes`] or `Shadow::update` inside `f` (they may take a write
/// lock on `JOURNAL`).
#[inline]
pub(crate) fn with_journal<R>(f: impl FnOnce(&JournalView) -> R) -> R {
    let view = JournalView(journal());
    f(&view)
}

#[inline]
pub(super) fn nothing_new_in(j: &Journal, known: bool, first: usize, last: usize, base: usize, copied: &[u64], ranged: u64) -> bool {
    if !known && !ahead_holds(&j.ahead, first, last) {
        return false;
    }
    let Some(taken) = first.checked_sub(base).and_then(|from| copied.get(from..last - base)) else {
        return false;
    };
    if !(ranged != 0 || taken.iter().all(|&at| at != 0)) {
        return false;
    }
    if first >= last || j.chunks.is_empty() {
        return true;
    }
    let c_first = first >> CHUNK_SHIFT;
    let c_last = (last - 1) >> CHUNK_SHIFT;
    for cid in c_first..=c_last {
        let Some(chunk) = j.chunks.get(&cid) else { continue };
        if ranged != 0 && chunk.max_asking <= ranged {
            continue;
        }
        let lo = if cid == c_first { first & CHUNK_MASK } else { 0 };
        let hi = if cid == c_last { ((last - 1) & CHUNK_MASK) + 1 } else { CHUNK_PAGES };
        let mut bits = chunk.present & chunk_range_mask(lo, hi);
        let base_page = cid << CHUNK_SHIFT;
        while bits != 0 {
            let idx = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let page = base_page + idx;
            if chunk.written[idx] > taken[page - first].max(ranged) {
                return false;
            }
        }
    }
    true
}

impl Tracked {
    /// Takes changed pages of `[from, to)`, cut to the tracked range. A
    /// partial page stays changed so a later take can read its other bytes.
    pub(crate) fn take(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return Vec::new();
        }
        let Some((_, pages)) = writes(from, to, true) else {
            return Vec::new();
        };
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        let mut new: Vec<(usize, u64)> = Vec::new();
        for (page, write) in pages {
            let last = seen.get(&page).copied();
            if last.is_some_and(|last| last >= write) || (page * PAGE).max(from) >= ((page + 1) * PAGE).min(to) {
                continue;
            }
            // Keep partial pages dirty: the caller has not taken the rest.
            if (page * PAGE).max(self.start) >= from
                && ((page + 1) * PAGE).min(self.end) <= to
            {
                seen.insert(page, write);
            }
            new.push((page, last.unwrap_or(0)));
        }
        // Of a page taken before, the parts written since, where they are
        // known (`VICTORY_TAKE_PARTS=0`: the page).
        let mut parts = Vec::new();
        if crate::toggled!("VICTORY_TAKE_PARTS") {
            parts_written_into(&new, &mut parts);
        } else {
            parts.resize(new.len(), WHOLE);
        }
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for (&(page, last), &parts) in new.iter().zip(&parts) {
            let mut parts = if last == 0 { WHOLE } else { parts };
            while parts != 0 {
                let first = parts.trailing_zeros() as usize;
                let past = first + (!(parts >> first)).trailing_zeros() as usize;
                parts &= if past >= PARTS { 0 } else { u16::MAX << past };
                let (start, end) = ((page * PAGE + first * KERNEL_PAGE).max(from), (page * PAGE + past.min(PARTS) * KERNEL_PAGE).min(to));
                if start >= end {
                    continue;
                }
                match ranges.last_mut() {
                    Some((_, last)) if *last == start => *last = end,
                    _ => ranges.push((start, end)),
                }
            }
        }
        ranges
    }
}

