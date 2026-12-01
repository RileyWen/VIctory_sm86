use super::*;

/// Bound dynamic raw views to their host buffer. Set VICTORY_RAW_VIEW_CLAMP=0
/// to use the requested range without querying the host width. From
/// fxceless/victory-fork pull request 1266 by lichenlang89 (dd5e8c9e), as
/// carried in CuteBooty/victory-8gb.
pub(super) fn raw_view_clamp() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RAW_VIEW_CLAMP").is_none_or(|v| v != "0"))
}

/// Reusable per-table batch of queued descriptor copies (`ListViews` /
/// `SharedViewPool` -> dynamic heap slots) and replaced COM resources to
/// retire under a single `RETIRED` lock.
///
/// Main descriptors and raw-twin descriptors are collected separately so
/// consecutive destination slots (`first..first+n` and `raw+first..raw+first+n`)
/// collapse into 1–2 contiguous destination ranges in `CopyDescriptors` instead
/// of `2*n` scattered single-descriptor ranges.
#[derive(Default)]
pub(crate) struct TableBatch {
    pub(super) dsts: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
    pub(super) srcs: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
    pub(super) twin_dsts: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
    pub(super) twin_srcs: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
    pub(super) dst_ranges: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
    pub(super) dst_sizes: Vec<u32>,
    pub(super) pinned: Vec<std::sync::Arc<Chunk<SharedHeap>>>,
    pub(super) last_pinned_ptr: usize,
    pub(super) retired: Vec<ID3D12Resource>,
}

thread_local! {
    static SPARE_TABLE_BATCH: std::cell::RefCell<TableBatch> = const {
        std::cell::RefCell::new(TableBatch {
            dsts: Vec::new(),
            srcs: Vec::new(),
            twin_dsts: Vec::new(),
            twin_srcs: Vec::new(),
            dst_ranges: Vec::new(),
            dst_sizes: Vec::new(),
            pinned: Vec::new(),
            last_pinned_ptr: 0,
            retired: Vec::new(),
        })
    };
}

/// Appends contiguous destination runs from `dsts` (stepped by `step` bytes)
/// into `(ranges, sizes)` so `ID3D12Device::CopyDescriptors` processes one
/// contiguous destination span per run instead of one range per descriptor.
pub(super) fn pack_contiguous_dsts(
    dsts: &[D3D12_CPU_DESCRIPTOR_HANDLE],
    step: usize,
    ranges: &mut Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
    sizes: &mut Vec<u32>,
) {
    if dsts.is_empty() {
        return;
    }
    let mut start = dsts[0];
    let mut prev_ptr = start.ptr;
    let mut len = 1u32;
    for &h in &dsts[1..] {
        if step > 0 && h.ptr == prev_ptr.wrapping_add(step) {
            prev_ptr = h.ptr;
            len += 1;
        } else {
            ranges.push(start);
            sizes.push(len);
            start = h;
            prev_ptr = h.ptr;
            len = 1;
        }
    }
    ranges.push(start);
    sizes.push(len);
}

impl TableBatch {
    /// Takes a thread-local reusable batch (never panics on reentrancy).
    pub(crate) fn take() -> Self {
        SPARE_TABLE_BATCH.with(|cell| {
            cell.try_borrow_mut()
                .map(|mut b| std::mem::take(&mut *b))
                .unwrap_or_default()
        })
    }

    /// Pins a shared descriptor heap chunk for the duration of this batch so
    /// its write-once slots cannot be recycled until `flush_table_batch` finishes
    /// `CopyDescriptors`.
    #[inline]
    pub(super) fn pin(&mut self, chunk: &std::sync::Arc<Chunk<SharedHeap>>) {
        let ptr = std::sync::Arc::as_ptr(chunk) as usize;
        if self.last_pinned_ptr == ptr {
            return;
        }
        self.last_pinned_ptr = ptr;
        if !self.pinned.iter().any(|h| std::sync::Arc::ptr_eq(h, chunk)) {
            self.pinned.push(std::sync::Arc::clone(chunk));
        }
    }

    #[inline]
    pub(super) fn clear_pinned(&mut self) {
        self.pinned.clear();
        self.last_pinned_ptr = 0;
    }

    /// Returns a flushed batch to the thread-local cache to retain capacity.
    pub(crate) fn give_back(mut self) {
        self.dsts.clear();
        self.srcs.clear();
        self.twin_dsts.clear();
        self.twin_srcs.clear();
        self.dst_ranges.clear();
        self.dst_sizes.clear();
        self.clear_pinned();
        self.retired.clear();
        let _ = SPARE_TABLE_BATCH.try_with(|cell| {
            if let Ok(mut b) = cell.try_borrow_mut() {
                if self.dsts.capacity() <= 2048
                    && self.twin_dsts.capacity() <= 2048
                    && self.retired.capacity() <= 2048
                    && self.pinned.capacity() <= 64
                {
                    *b = self;
                }
            }
        });
    }
}

/// Compact 1-bit-per-slot allocator for dynamic descriptor ranges.
/// Packs 262,144 slots into 32 KiB (L1d-resident) and scans 64 slots per word.
pub(super) struct DynamicBitmap {
    pub(super) cursor: usize,
    pub(super) len: usize,
    pub(super) bits: Vec<u64>,
}

impl DynamicBitmap {
    pub(super) fn new(len: usize) -> Self {
        let mut bits = vec![0u64; len.div_ceil(64)];
        let rem = len % 64;
        if rem != 0 {
            if let Some(last) = bits.last_mut() {
                *last = !0u64 << rem;
            }
        }
        Self { cursor: 0, len, bits }
    }

    #[cfg(any(test, feature = "diagnostics"))]
    pub(super) fn is_taken(&self, idx: usize) -> Option<bool> {
        (idx < self.len).then(|| (self.bits[idx / 64] >> (idx % 64)) & 1 != 0)
    }

    pub(super) fn set_range(&mut self, start: usize, n: usize) {
        let mut pos = start;
        let end = start + n;
        while pos < end {
            let word_idx = pos / 64;
            let bit_off = pos % 64;
            let take = (64 - bit_off).min(end - pos);
            let mask = if take == 64 { u64::MAX } else { ((1u64 << take) - 1) << bit_off };
            self.bits[word_idx] |= mask;
            pos += take;
        }
    }

    pub(super) fn clear_range(&mut self, start: usize, n: usize) -> u32 {
        let mut pos = start.min(self.len);
        let end = start.saturating_add(n).min(self.len);
        let mut freed = 0u32;
        while pos < end {
            let word_idx = pos / 64;
            let bit_off = pos % 64;
            let take = (64 - bit_off).min(end - pos);
            let mask = if take == 64 { u64::MAX } else { ((1u64 << take) - 1) << bit_off };
            let w = &mut self.bits[word_idx];
            freed += (*w & mask).count_ones();
            *w &= !mask;
            pos += take;
        }
        freed
    }

    pub(super) fn find_run(&self, start: usize, limit: usize, n: usize) -> Option<usize> {
        if start >= limit || limit - start < n {
            return None;
        }
        let mut pos = start;
        let mut run = 0usize;
        while pos < limit {
            let word_idx = pos / 64;
            let bit_off = pos % 64;
            let avail = (64 - bit_off).min(limit - pos);
            let w = self.bits[word_idx];
            if bit_off == 0 && avail == 64 {
                if w == 0 {
                    run += 64;
                    if run >= n {
                        return Some(pos + 64 - run);
                    }
                    pos += 64;
                    continue;
                }
                if w == u64::MAX {
                    run = 0;
                    pos += 64;
                    continue;
                }
            }
            let mut cur = pos;
            let mut rem = avail;
            let mut s = w >> bit_off;
            while rem > 0 {
                let zeros = (s.trailing_zeros() as usize).min(rem);
                if zeros > 0 {
                    run += zeros;
                    if run >= n {
                        return Some(cur + zeros - run);
                    }
                    cur += zeros;
                    rem -= zeros;
                    if rem == 0 {
                        break;
                    }
                    s >>= zeros;
                }
                let ones = ((!s).trailing_zeros() as usize).min(rem);
                run = 0;
                cur += ones;
                rem -= ones;
                if ones < 64 {
                    s >>= ones;
                }
            }
            pos += avail;
        }
        None
    }

    pub(super) fn alloc(&mut self, n: usize) -> Option<usize> {
        if n == 0 || n > self.len {
            return None;
        }
        if n == 1 {
            let start_word = self.cursor / 64;
            let start_bit = self.cursor % 64;
            let first_mask = if start_bit == 0 { 0 } else { (1u64 << start_bit) - 1 };
            let w0 = self.bits[start_word] | first_mask;
            if w0 != u64::MAX {
                let bit = (!w0).trailing_zeros() as usize;
                let idx = start_word * 64 + bit;
                self.bits[start_word] |= 1u64 << bit;
                self.cursor = (idx + 1) % self.len;
                return Some(idx);
            }
            for word_idx in (start_word + 1..self.bits.len()).chain(0..=start_word) {
                let w = self.bits[word_idx];
                if w != u64::MAX {
                    let bit = (!w).trailing_zeros() as usize;
                    let idx = word_idx * 64 + bit;
                    self.bits[word_idx] |= 1u64 << bit;
                    self.cursor = (idx + 1) % self.len;
                    return Some(idx);
                }
            }
            return None;
        }
        let second_end = self.cursor.saturating_add(n - 1).min(self.len);
        let found = self
            .find_run(self.cursor, self.len, n)
            .or_else(|| self.find_run(0, second_end, n))?;
        self.set_range(found, n);
        self.cursor = (found + n) % self.len;
        Some(found)
    }
}

/// A set of a heap's slots, a bit for each: no lock (a pass that went through
/// a set of 70,000 under its lock kept everyone who writes slots waiting for
/// 5 ms of a frame, timeline thin-6).
pub(super) struct Slots(pub(super) Vec<std::sync::atomic::AtomicU64>);

impl Slots {
    pub(super) fn new(count: usize) -> Self {
        let mut bits = Vec::new();
        bits.resize_with(count.div_ceil(64), Default::default);
        Slots(bits)
    }

    pub(super) fn put(&self, slot: u32) {
        if let Some(bits) = self.0.get(slot as usize / 64) {
            bits.fetch_or(1 << (slot % 64), std::sync::atomic::Ordering::AcqRel);
        }
    }

    /// Whether it was there.
    pub(super) fn remove(&self, slot: u32) -> bool {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let bit = 1 << (slot % 64);
        self.0.get(slot as usize / 64).is_some_and(|bits| {
            bits.load(Acquire) & bit != 0 && bits.fetch_and(!bit, AcqRel) & bit != 0
        })
    }

    pub(super) fn of(n: usize, mut bits: u64, out: &mut Vec<u32>, which: &impl Fn(u32) -> bool) {
        while bits != 0 {
            let slot = n as u32 * 64 + bits.trailing_zeros();
            bits &= bits - 1;
            if which(slot) {
                out.push(slot);
            }
        }
    }

    /// Those that `which` says, in order.
    pub(super) fn all(&self, which: impl Fn(u32) -> bool) -> Vec<u32> {
        let mut out = Vec::new();
        for (n, bits) in self.0.iter().enumerate() {
            Self::of(n, bits.load(std::sync::atomic::Ordering::Acquire), &mut out, &which);
        }
        out
    }

    /// All of them, and none is left.
    pub(super) fn take(&self) -> Vec<u32> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let mut out = Vec::new();
        for (n, bits) in self.0.iter().enumerate() {
            if bits.load(Acquire) != 0 {
                Self::of(n, bits.swap(0, AcqRel), &mut out, &|_| true);
            }
        }
        out
    }
}

/// Cache-line aligned striped lock so neighbouring descriptor slots do not
/// share a 64-byte cache line (Windows `Mutex<()>` is an 8-byte `SRWLOCK`, so
/// 8 consecutive locks otherwise collide on the same line under parallel sync).
#[repr(align(64))]
pub(super) struct AlignedLock(pub(super) Mutex<()>);

/// The record each slot of a heap was last made from, and a lock for every
/// few hundredth of the slots: whoever makes a slot holds its lock, and no
/// other.
///
/// One lock for the heap was what everything of a frame waited for once the
/// lists were translated by threads of ours: half of what those did, two
/// thirds of the heaps' records and half of the pass over the buffer views
/// (profile thin-2).
pub(super) struct Made {
    pub(super) keys: Vec<std::sync::atomic::AtomicU64>,
    pub(super) locks: Box<[AlignedLock; Self::LOCKS]>,
}

impl Made {
    pub(super) const LOCKS: usize = 512;

    pub(super) fn new(count: usize) -> Self {
        let mut keys = Vec::new();
        keys.resize_with(count, Default::default);
        Made {
            keys,
            locks: Box::new([const { AlignedLock(Mutex::new(())) }; Self::LOCKS]),
        }
    }

    /// The lock slot `index` is made under. Neighbours have different ones.
    pub(super) fn lock(&self, index: u32) -> std::sync::MutexGuard<'_, ()> {
        self.locks[index as usize % Self::LOCKS].0.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn get(&self, index: u32) -> Option<u64> {
        Some(self.keys.get(index as usize)?.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Under the slot's lock.
    pub(super) fn set(&self, index: u32, key: u64) {
        if let Some(k) = self.keys.get(index as usize) {
            k.store(key, std::sync::atomic::Ordering::Release);
        }
    }
}

pub(super) static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// 64-byte aligned slot lock for dynamic descriptor slots (`index >= count`)
/// so concurrent recording threads writing adjacent dynamic slots never suffer
/// 4-way cache-line false sharing.
#[repr(align(64))]
pub(super) struct DynamicKeptSlot(pub(super) Mutex<Option<ID3D12Resource>>);

// ============================================================================
// Dynamic descriptor slot sizing, allocation, release, and backpressure (I2)
// ============================================================================

/// Slots past the title's in a view heap, for tables a draw needs made
/// afresh (constant buffers copied per draw). A list holds the slots it
/// took until it is reset (its submissions have run) or released.
pub(crate) const DYNAMIC: u32 = 1 << 18;

/// Low/high watermarks for lookahead backpressure on `victory-list` workers
/// (~19% / 25% of `DYNAMIC = 262,144`) so dense-forest frames never exhaust
/// dynamic slots across two in-flight frames while preserving all 737,855
/// title slots on NVIDIA's 1,000,000-view heap.
pub(super) const DYNAMIC_LOW_WATERMARK: u32 = 49_152;
pub(super) const DYNAMIC_RESUME_WATERMARK: u32 = 65_536;

/// [`DYNAMIC`] for a heap of `count` title slots whose null slot is `null`
/// (0: none): up to four times as many where the host heap has the room (a
/// host that takes more than [`PORTABLE_VIEWS`]; `VICTORY_DYNAMIC_SLOTS`
/// sets the most).
pub(super) fn dynamic_slots(count: u32, null: u32) -> u32 {
    static MOST: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        std::env::var("VICTORY_DYNAMIC_SLOTS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(DYNAMIC << 2)
    });
    if null < PORTABLE_VIEWS {
        return DYNAMIC;
    }
    null.saturating_sub(count).min(most).max(DYNAMIC)
}

static DYNAMIC_PRESSURE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static DYNAMIC_FREED_SEQ: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static DYNAMIC_WAITERS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
static DYNAMIC_FREED_LOCK: Mutex<()> = Mutex::new(());
static DYNAMIC_FREED_CV: std::sync::Condvar = std::sync::Condvar::new();

/// Whether any full-sized host view heap is currently below its dynamic-slot
/// low watermark (`< DYNAMIC_LOW_WATERMARK` free slots).
#[inline]
pub(crate) fn dynamic_pressure() -> bool {
    DYNAMIC_PRESSURE.load(std::sync::atomic::Ordering::Acquire)
}

#[inline]
pub(super) fn update_dynamic_pressure(free: u32, total: u32) {
    if total < DYNAMIC_RESUME_WATERMARK {
        return;
    }
    if free < DYNAMIC_LOW_WATERMARK {
        if !DYNAMIC_PRESSURE.load(std::sync::atomic::Ordering::Relaxed) {
            DYNAMIC_PRESSURE.store(true, std::sync::atomic::Ordering::Release);
        }
    } else if free >= DYNAMIC_RESUME_WATERMARK
        && DYNAMIC_PRESSURE.load(std::sync::atomic::Ordering::Relaxed)
    {
        DYNAMIC_PRESSURE.store(false, std::sync::atomic::Ordering::Release);
    }
}

/// Signals waiting recording / lookahead threads that dynamic slots were freed.
/// Zero-lock fast path when `DYNAMIC_WAITERS == 0`.
#[inline]
pub(crate) fn notify_dynamic_freed() {
    use std::sync::atomic::Ordering::SeqCst;
    DYNAMIC_FREED_SEQ.fetch_add(1, SeqCst);
    if DYNAMIC_WAITERS.load(SeqCst) > 0 {
        let _guard = DYNAMIC_FREED_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        DYNAMIC_FREED_CV.notify_all();
    }
}

struct DynamicWaiterGuard;

impl DynamicWaiterGuard {
    #[inline]
    fn enter() -> Self {
        DYNAMIC_WAITERS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Self
    }
}

impl Drop for DynamicWaiterGuard {
    #[inline]
    fn drop(&mut self) {
        DYNAMIC_WAITERS.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Waits up to `timeout` for `notify_dynamic_freed()` to advance past `seen_seq`,
/// returning the latest sequence number.
pub(crate) fn wait_dynamic_freed(seen_seq: u64, timeout: std::time::Duration) -> u64 {
    use std::sync::atomic::Ordering::SeqCst;
    let _waiter = DynamicWaiterGuard::enter();
    let cur = DYNAMIC_FREED_SEQ.load(SeqCst);
    if cur != seen_seq {
        return cur;
    }
    let guard = DYNAMIC_FREED_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cur = DYNAMIC_FREED_SEQ.load(SeqCst);
    if cur != seen_seq {
        return cur;
    }
    let _ = DYNAMIC_FREED_CV
        .wait_timeout(guard, timeout)
        .unwrap_or_else(|e| e.into_inner());
    DYNAMIC_FREED_SEQ.load(SeqCst)
}

#[inline]
pub(crate) fn dynamic_freed_seq() -> u64 {
    DYNAMIC_FREED_SEQ.load(std::sync::atomic::Ordering::SeqCst)
}

impl HostHeap {
    /// Silent non-blocking attempt to reserve `n` consecutive dynamic slots.
    pub(crate) fn try_dynamic(&self, n: u32) -> Option<u32> {
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicAsked, 1);
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let enough = self.free.load(std::sync::atomic::Ordering::Relaxed) >= n
            && n < self.too_long.load(std::sync::atomic::Ordering::Relaxed);
        let found = if enough { guard.alloc(n as usize) } else { None };
        let Some(first) = found else {
            if enough {
                self.too_long
                    .fetch_min(n, std::sync::atomic::Ordering::Relaxed);
            }
            if self.dynamic >= DYNAMIC_RESUME_WATERMARK {
                DYNAMIC_PRESSURE.store(true, std::sync::atomic::Ordering::Release);
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::DynamicNs, started.elapsed().as_nanos() as u64);
            return None;
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicNs, started.elapsed().as_nanos() as u64);
        let prev = self.free.fetch_sub(n, std::sync::atomic::Ordering::Relaxed);
        update_dynamic_pressure(prev.saturating_sub(n), self.dynamic);
        Some(self.count + first as u32)
    }

    /// `n` consecutive free dynamic slots (view heaps only), taken until
    /// [`HostHeap::release`]: the first's index. Logs once if refused.
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        if let Some(first) = self.try_dynamic(n) {
            return Some(first);
        }
        Self::note_dynamic_refused(n);
        None
    }

    /// Reserves `n` consecutive dynamic slots, first trying non-blocking, then
    /// settling in-flight GPU work, and finally performing a deadlock-safe
    /// progress-aware wait while earlier translated submissions drain through
    /// `queue::behind` -> `victory-submit` -> `relay_land`.
    pub(crate) fn dynamic_or_recover(&self, n: u32) -> Option<u32> {
        if let Some(first) = self.try_dynamic(n) {
            return Some(first);
        }
        // Step 1: drain already-submitted GPU flights (`host.line`).
        crate::host::settle_for_fence();
        if let Some(first) = self.try_dynamic(n) {
            return Some(first);
        }
        // Step 2: if earlier translated submissions are queued in `queue::behind`
        // and `victory-submit` is NOT blocked waiting for THIS recording, wait in
        // short slices on `DYNAMIC_FREED` while `victory-submit` submits & lands them.
        if crate::queue::queued() > 0 && !crate::list::thin::is_awaited_by_submit() {
            let deadline = std::time::Instant::now() + std::time::Duration::from_millis(250);
            loop {
                if crate::list::thin::is_awaited_by_submit() {
                    break;
                }
                let seq = dynamic_freed_seq();
                if let Some(first) = self.try_dynamic(n) {
                    return Some(first);
                }
                crate::host::settle_for_fence();
                if let Some(first) = self.try_dynamic(n) {
                    return Some(first);
                }
                let now = std::time::Instant::now();
                if now >= deadline {
                    break;
                }
                let slice = (deadline - now).min(std::time::Duration::from_millis(2));
                let _ = wait_dynamic_freed(seq, slice);
                if crate::queue::queued() == 0 {
                    crate::host::settle_for_fence();
                    if let Some(first) = self.try_dynamic(n) {
                        return Some(first);
                    }
                    break;
                }
            }
        }
        Self::note_dynamic_refused(n);
        None
    }

    fn note_dynamic_refused(n: u32) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!(n, "no free dynamic descriptor slots: a table is not made"));
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicRefused, 1);
    }

    /// Gives back `n` dynamic slots from `first` (an index [`dynamic`]
    /// returned), only if `id` matches this host heap.
    ///
    /// [`dynamic`]: HostHeap::dynamic
    pub(crate) fn release(&self, id: u64, first: u32, n: u32) {
        if id != self.id {
            return;
        }
        let Some(at) = first.checked_sub(self.count) else {
            return;
        };
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let given = guard.clear_range(at as usize, n as usize);
        if given > 0 {
            let prev = self.free.fetch_add(given, std::sync::atomic::Ordering::Relaxed);
            self.too_long
                .store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
            update_dynamic_pressure(prev + given, self.dynamic);
            drop(guard);
            notify_dynamic_freed();
        }
    }

    /// Releases many dynamic ranges of this host heap under a single lock.
    pub(crate) fn release_batch(&self, id: u64, ranges: &[(u32, u32)]) {
        if id != self.id || ranges.is_empty() {
            return;
        }
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let mut given = 0u32;
        for &(first, n) in ranges {
            if let Some(at) = first.checked_sub(self.count) {
                given += guard.clear_range(at as usize, n as usize);
            }
        }
        if given > 0 {
            let prev = self.free.fetch_add(given, std::sync::atomic::Ordering::Relaxed);
            self.too_long
                .store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
            update_dynamic_pressure(prev + given, self.dynamic);
            drop(guard);
            notify_dynamic_freed();
        }
    }
}

