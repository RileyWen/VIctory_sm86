use super::*;

/// What the queue of textures picked by index knows of a title slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Waiting {
    /// The frame from which the slot is due.
    pub(super) due: u64,
    /// The frame it was written in.
    pub(super) written: u64,
    /// Which write of the queue put it here: the pass hands it back with
    /// what it did, so a slot written again meanwhile stays as written.
    pub(super) write: u64,
    /// Looks in a row that found nothing to upload (its memory not mapped,
    /// or no more of it than at the last upload).
    pub(super) looks: u8,
    /// Bytes of its memory that were mapped when it was last uploaded
    /// without all of it there; 0: not uploaded yet.
    pub(super) mapped: u64,
    /// For a slot uploaded whole and looked at again
    /// ([`TextureQueue::recheck`]): where its memory is (address, bytes),
    /// the fingerprint it had at the upload, how many looks found it
    /// unchanged, and the frame of the upload. A fingerprint of 0: none.
    pub(super) checked: (u64, u64, u64, u8, u64),
}

/// Which title slots the queue of textures picked by index holds, readable
/// without its lock: for each slot the write number of its entry (0: none).
/// Changed only by the queue itself, under its lock; read without it by the
/// places that would change nothing if they took it: a slot's record noted
/// that takes out a slot the queue does not hold, or keeps one it holds
/// (`seen`); a table read or a stale view that takes out a slot it does not
/// hold. Whoever reads a mark while the queue changes it sees the slot as
/// it was just before or just after: as if it had taken the lock a moment
/// earlier or later, which it may always have done.
///
/// The recording threads, the heaps' records thread and the draws note
/// every slot record they make here: the line split by place (18ff932) says
/// how many of the lock's takings changed nothing, and how long everyone
/// waited for it (33-44 s of other threads in a run of 150 s before, against
/// 3.8-5.2 s of the pass: coolfox-20261126-232343, -233017).
/// `VICTORY_QUEUE_MARKS=0`: the lock is taken every time, as before.
#[derive(Default)]
pub(crate) struct QueueMarks(pub(super) Box<[std::sync::atomic::AtomicU64]>);

impl QueueMarks {
    pub(super) fn new(count: usize) -> Self {
        QueueMarks((0..count).map(|_| std::sync::atomic::AtomicU64::new(0)).collect())
    }

    /// Under the queue's lock: slot `index` holds the entry of write
    /// `write` (0: none).
    pub(super) fn set(&self, index: u32, write: u64) {
        if let Some(mark) = self.0.get(index as usize) {
            mark.store(write, std::sync::atomic::Ordering::Release);
        }
    }

    /// The write of slot `index`'s entry (0: none); `None`: not known here
    /// (past the marks), the queue knows.
    pub(super) fn get(&self, index: u32) -> Option<u64> {
        Some(self.0.get(index as usize)?.load(std::sync::atomic::Ordering::Acquire))
    }
}

/// Whether the queue's marks ([`QueueMarks`]) spare its lock
/// (`VICTORY_QUEUE_MARKS=0`: not).
pub(super) fn queue_marks() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUEUE_MARKS").is_none_or(|v| v != "0"))
}

/// The queue's lock was not taken at place `site` (`super::queue_site`), as
/// nothing would have changed: counted in `super::QUEUE_LOCK`, by the
/// thread in batches (these happen hundreds of thousands of times in five
/// seconds, on many threads at once).
pub(super) fn not_taken(site: usize) {
    use crate::descriptor::queue_site::COUNT;
    const BATCH: u32 = 64;
    thread_local! {
        static NOT_TAKEN: std::cell::Cell<[u32; COUNT]> = const { std::cell::Cell::new([0; COUNT]) };
    }
    NOT_TAKEN.with(|n| {
        let mut counts = n.get();
        counts[site] += 1;
        if counts[site] >= BATCH {
            crate::descriptor::QUEUE_LOCK[3][site].fetch_add(u64::from(counts[site]), std::sync::atomic::Ordering::Relaxed);
            counts[site] = 0;
        }
        n.set(counts);
    });
}

/// Whether a slot's record of a texture object the host renders to or writes
/// (a target, depth or unordered access texture: not `resource::title_fills`)
/// is queued for the pass over textures picked by index, as any texture
/// (`VICTORY_QUEUE_HOST_TEXTURES=0`: it is not; the slot leaves the queue as
/// a buffer view's would).
///
/// The pass takes such a slot and finds nothing to bring up to date: it
/// neither makes nor uploads anything for it, and takes it out
/// (`draw.rs` `heap_textures`, the first of its "nothing to bring up to
/// date"). The title writes such views into its tables' slots every frame,
/// so they are queued again and again, take the queue's lock, and stand
/// among the slots due (58,978 of 90,699 slots the pass took in 5 s of a
/// cutscene found nothing to do, coolfox-20261126-233017 18:02:23; the line
/// of 18ff932 says how many of those were such views). Off by default: the
/// slots due are fewer, so a pass reaches others sooner, the catch-up budget
/// (`VICTORY_TEXTURE_CATCHUP`, by the count due) starts less often, and a
/// bake's pass is asked less often (the queue's write count).
pub(crate) fn queue_host_textures() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUEUE_HOST_TEXTURES").is_none_or(|v| v != "0"))
}

/// Records of textures the host writes left out of the queue
/// ([`queue_host_textures`]) since the start, counted by each thread in
/// batches.
pub(crate) static HOST_TEXTURES_LEFT_OUT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(super) fn host_texture_left_out() {
    const BATCH: u32 = 64;
    thread_local! {
        static N: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }
    N.with(|n| {
        let now = n.get() + 1;
        if now >= BATCH {
            HOST_TEXTURES_LEFT_OUT.fetch_add(u64::from(now), std::sync::atomic::Ordering::Relaxed);
            n.set(0);
        } else {
            n.set(now);
        }
    });
}

/// Whether brand-new (`fresh`) texture slots are prioritized ahead of already-uploaded
/// `recheck` fingerprint checks (`VICTORY_TEXTURE_FRESH_FIRST=0` restores legacy order).
pub(super) fn fresh_first() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_FRESH_FIRST").is_none_or(|v| v != "0"))
}

/// Whether low-priority `recheck` scans are deferred during active scene-cut /
/// streaming surges so 100% of pass time serves brand-new and streaming textures
/// (`VICTORY_SURGE_SKIP_RECHECK=0` restores scanning rechecks even under backlog).
pub(super) fn surge_skip_recheck() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SURGE_SKIP_RECHECK").is_none_or(|v| v != "0"))
}

/// Percentage of a capped texture-pass budget reserved for brand-new `due_fresh`
/// slots when both `due_again` (unmapped/partial retries) and `due_fresh` have
/// pending entries (`VICTORY_TEX_FRESH_SHARE=0..=100`, default `70`). Unused
/// quota from either bucket always spills 100% to the other bucket.
pub(super) fn fresh_share_pct() -> usize {
    static PCT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PCT.get_or_init(|| {
        std::env::var("VICTORY_TEX_FRESH_SHARE")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(70, |v| v.min(100))
    })
}

/// High-priority (`again + fresh`) count above which `due_recheck` is skipped
/// completely for the current capped pass.
const SURGE_RECHECK_SKIP_THRESHOLD: usize = 256;
/// Maximum `due_recheck` entries pulled in a single capped pass while any
/// high-priority slots are present (`1..SURGE_RECHECK_SKIP_THRESHOLD`).
const SURGE_RECHECK_SOFT_CAP: usize = 64;

#[inline]
fn recheck_cap_for(capped: bool, fresh_pri: bool, surge_skip: bool, high_pri: usize, max: usize) -> usize {
    let left = max.saturating_sub(high_pri);
    if !capped || !fresh_pri || !surge_skip {
        return left;
    }
    if high_pri >= SURGE_RECHECK_SKIP_THRESHOLD {
        0
    } else if high_pri > 0 {
        left.min(SURGE_RECHECK_SOFT_CAP)
    } else {
        left
    }
}

/// Fast non-cryptographic hasher for dense `u32` descriptor slot indices.
#[derive(Default)]
pub(super) struct SlotHash(u64);

impl std::hash::Hasher for SlotHash {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ u64::from(b);
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = u64::from(i).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 32)
    }
}

/// Whether `WRITE`/`STALE`/`TABLE` queue updates hand off through a tiny
/// non-blocking pending buffer when the texture queue lock is contended by the
/// texture pass (`VICTORY_TEXTURE_QUEUE_ASYNC_OPS=0` restores blocking waits).
pub(super) fn async_queue_ops() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_QUEUE_ASYNC_OPS").is_none_or(|v| v != "0"))
}

/// Deferred mutation pushed into [`HostHeap::pending_queue_ops`] when
/// `self.textures.try_lock()` hits contention against the texture pass.
#[derive(Clone, Copy, Debug)]
pub(super) enum QueueOp {
    Written {
        index: u32,
        frame: u64,
        due: u64,
        seen: bool,
    },
    Remove(u32),
    /// Table read removal that updates `TABLED_WRITES[1]` (and optionally `[2]`
    /// for same-frame rereads) when the slot was actually queued.
    TableRemove {
        index: u32,
        reread: bool,
    },
}

pub(super) fn apply_queue_op(textures: &mut TextureQueue, op: QueueOp) {
    use std::sync::atomic::Ordering::Relaxed;
    match op {
        QueueOp::Written { index, frame, due, seen } => {
            textures.written(index, frame, due, seen);
        }
        QueueOp::Remove(index) => {
            textures.remove(index);
        }
        QueueOp::TableRemove { index, reread } => {
            if textures.take_out(index) {
                TABLED_WRITES[1].fetch_add(1, Relaxed);
                if reread {
                    TABLED_WRITES[2].fetch_add(1, Relaxed);
                }
            }
        }
    }
}

/// Collapses redundant per-slot deferred queue mutations before replaying them
/// under `TextureQueue`'s lock, preserving exact `seen` and `TableRemove`
/// semantics while eliminating repeated `BTreeSet` churn on hot slots.
pub(super) fn coalesce_queue_ops(ops: Vec<QueueOp>) -> Vec<QueueOp> {
    if ops.len() < 16 {
        return ops;
    }
    let mut keep = vec![true; ops.len()];
    let mut last_by_slot: std::collections::HashMap<u32, usize, std::hash::BuildHasherDefault<SlotHash>> =
        std::collections::HashMap::with_capacity_and_hasher(ops.len(), Default::default());
    for (i, &op) in ops.iter().enumerate() {
        let index = match op {
            QueueOp::Written { index, .. } | QueueOp::Remove(index) | QueueOp::TableRemove { index, .. } => index,
        };
        if let Some(&prev_i) = last_by_slot.get(&index) {
            match (ops[prev_i], op) {
                // Overwriting write or removal supersedes any prior Written/Remove.
                (QueueOp::Written { .. } | QueueOp::Remove(_), QueueOp::Written { seen: false, .. }) => {
                    keep[prev_i] = false;
                    last_by_slot.insert(index, i);
                }
                (QueueOp::Written { .. }, QueueOp::Remove(_)) => {
                    keep[prev_i] = false;
                    last_by_slot.insert(index, i);
                }
                // Duplicate Remove is a no-op.
                (QueueOp::Remove(_), QueueOp::Remove(_)) => {
                    keep[i] = false;
                }
                // `seen: true` after a queued `Written` is a no-op (keeps existing).
                (QueueOp::Written { .. }, QueueOp::Written { seen: true, .. }) => {
                    keep[i] = false;
                }
                // Leave `TableRemove` transitions intact so `TABLED_WRITES` counters match.
                _ => {
                    last_by_slot.insert(index, i);
                }
            }
        } else {
            last_by_slot.insert(index, i);
        }
    }
    ops.into_iter()
        .zip(keep)
        .filter_map(|(op, k)| k.then_some(op))
        .collect()
}

pub(super) fn apply_queue_ops(textures: &mut TextureQueue, ops: impl IntoIterator<Item = QueueOp>) {
    for op in ops {
        apply_queue_op(textures, op);
    }
}

/// The queue of title slots whose texture view waits to be brought up to
/// date for shaders that pick textures by index: which are due, and in
/// which order (no host heap needed, so it is tested without one).
#[derive(Default)]
pub(crate) struct TextureQueue {
    pub(super) slots: std::collections::HashMap<u32, Waiting, std::hash::BuildHasherDefault<SlotHash>>,
    /// Three priority-partitioned `(due_frame, slot_index)` indices so
    /// `due_and_census_capped(frame, max)` stops as soon as `max` high-priority
    /// slots are gathered without probing thousands of low-priority `recheck`
    /// entries under the mutex.
    due_again: std::collections::BTreeSet<(u64, u32)>,
    due_fresh: std::collections::BTreeSet<(u64, u32)>,
    due_recheck: std::collections::BTreeSet<(u64, u32)>,
    /// Incrementally maintained census counts matching `census()`:
    /// `[looked_only, mapped_partial, recheck]`.
    counts: [u64; 3],
    pub(super) writes: u64,
    /// Slots held back because the card had no room for the host copy
    /// they need ([`TextureQueue::hold`]), each with the write it was
    /// held as.
    pub(super) held: std::collections::BTreeMap<u32, u64>,
    /// What `slots` holds, for reading without the lock (the host heap
    /// keeps the same; none in tests made without a heap).
    pub(super) marks: std::sync::Arc<QueueMarks>,
}

impl TextureQueue {
    #[inline]
    fn due_bucket(w: &Waiting) -> u8 {
        if w.checked.2 != 0 {
            2
        } else if w.looks > 0 || w.mapped > 0 {
            0
        } else {
            1
        }
    }

    #[inline]
    fn insert_due(&mut self, w: &Waiting, index: u32) {
        match Self::due_bucket(w) {
            0 => {
                self.due_again.insert((w.due, index));
            }
            1 => {
                self.due_fresh.insert((w.due, index));
            }
            _ => {
                self.due_recheck.insert((w.due, index));
            }
        }
    }

    #[inline]
    fn remove_due(&mut self, w: &Waiting, index: u32) {
        match Self::due_bucket(w) {
            0 => {
                self.due_again.remove(&(w.due, index));
            }
            1 => {
                self.due_fresh.remove(&(w.due, index));
            }
            _ => {
                self.due_recheck.remove(&(w.due, index));
            }
        }
    }

    #[inline]
    fn count_bucket(w: &Waiting) -> Option<usize> {
        if w.mapped > 0 {
            Some(1)
        } else if w.checked.2 != 0 {
            Some(2)
        } else if w.looks > 0 {
            Some(0)
        } else {
            None
        }
    }

    #[inline]
    fn note_added(&mut self, w: &Waiting) {
        if let Some(b) = Self::count_bucket(w) {
            self.counts[b] += 1;
        }
    }

    #[inline]
    fn note_removed(&mut self, w: &Waiting) {
        if let Some(b) = Self::count_bucket(w) {
            self.counts[b] -= 1;
        }
    }

    /// Mutates slot `index` in place if its write matches `write`, keeping
    /// the three due indices and incremental `counts` strictly synchronized.
    #[inline]
    fn update_same(&mut self, index: u32, write: u64, f: impl FnOnce(&mut Waiting)) -> bool {
        let Some(w) = self.slots.get_mut(&index).filter(|w| w.write == write) else {
            return false;
        };
        let old = *w;
        f(w);
        let new = *w;
        if old.due != new.due || Self::due_bucket(&old) != Self::due_bucket(&new) {
            self.remove_due(&old, index);
            self.insert_due(&new, index);
        }
        if Self::count_bucket(&old) != Self::count_bucket(&new) {
            self.note_removed(&old);
            self.note_added(&new);
        }
        true
    }

    /// An empty queue whose marks are `marks`.
    pub(super) fn with_marks(marks: std::sync::Arc<QueueMarks>) -> Self {
        TextureQueue { marks, ..Default::default() }
    }

    /// Slot `index` holds `waiting` now.
    pub(super) fn put(&mut self, index: u32, waiting: Waiting) {
        self.marks.set(index, waiting.write);
        if let Some(old) = self.slots.insert(index, waiting) {
            self.remove_due(&old, index);
            self.note_removed(&old);
        }
        self.insert_due(&waiting, index);
        self.note_added(&waiting);
    }

    /// Slot `index` leaves the queue; whether it was there.
    pub(super) fn take_out(&mut self, index: u32) -> bool {
        let Some(old) = self.slots.remove(&index) else {
            return false;
        };
        self.remove_due(&old, index);
        self.note_removed(&old);
        self.marks.set(index, 0);
        true
    }

    /// A texture view was written into slot `index` in `frame`, due from
    /// frame `due`. `seen`: it was not written, a draw or the pass made
    /// the host slot from a view the queue may hold already, which then
    /// stays as it is.
    pub(super) fn written(&mut self, index: u32, frame: u64, due: u64, seen: bool) {
        if seen && self.slots.contains_key(&index) {
            return;
        }
        self.writes += 1;
        let write = self.writes;
        self.put(index, Waiting { due, written: frame, write, looks: 0, mapped: 0, checked: (0, 0, 0, 0, 0) });
    }

    pub(super) fn remove(&mut self, index: u32) {
        self.take_out(index);
    }

    /// Up to `max` slots due at `frame`, each with its write number, in
    /// the order to serve them:
    /// - first `partly` / `later` slots (streaming mips or awaiting mapping);
    /// - then `fresh` brand-new slots (newest and oldest in turns, so visible
    ///   black textures on screen load immediately instead of waiting behind
    ///   thousands of background re-checks);
    /// - finally `recheck` slots (already uploaded whole and displayed).
    #[cfg(test)]
    pub(super) fn due(&self, frame: u64, max: usize) -> Vec<(u32, u64)> {
        let (due, _) = self.due_and_census(frame);
        due.order(max)
    }

    /// Full uncapped scan of all due slots and exact census (used by tests and
    /// uncapped bake passes).
    #[cfg(test)]
    pub(super) fn due_and_census(&self, frame: u64) -> (Due, [u64; 6]) {
        self.due_and_census_capped(frame, usize::MAX)
    }

    /// Bounded due-slot extraction under the mutex:
    /// walks `due_again`, then `due_fresh`, and skips `due_recheck` completely
    /// whenever `again + fresh >= max` (with `fresh_first()`), bounding lock
    /// hold time to `O(min(due, max))` instead of scanning thousands of recheck
    /// slots every pass.
    pub(super) fn due_and_census_capped(&self, frame: u64, max: usize) -> (Due, [u64; 6]) {
        let mut due = Due::default();
        let mut c = [
            self.slots.len() as u64,
            0,
            self.counts[0],
            self.counts[1],
            0,
            self.counts[2],
        ];
        let capped = max < usize::MAX;
        let fresh_pri = fresh_first();

        // 1. High-priority `again` (`later`/`partly`) slots, bounded when capped
        // so `due_fresh` keeps its reserved share (default 70%) during scene
        // surges instead of starving behind hundreds of unmapped retries. Unused
        // quota from either bucket spills 100% to the other.
        let again_limit = if capped && fresh_pri {
            let share = fresh_share_pct();
            let fresh_avail = if share > 0 {
                Self::count_due_le(&self.due_fresh, frame) as usize
            } else {
                0
            };
            let fresh_reserve = fresh_avail.min((max * share) / 100);
            max.saturating_sub(fresh_reserve)
        } else {
            max
        };
        if !capped || !fresh_pri || again_limit > 0 {
            for &(_, index) in self.due_again.range(..=(frame, u32::MAX)) {
                if let Some(w) = self.slots.get(&index) {
                    c[1] += 1;
                    c[4] = c[4].max(frame.saturating_sub(w.written));
                    due.again.push((w.written, index, w.write, None));
                    if capped && fresh_pri && due.again.len() >= again_limit {
                        break;
                    }
                }
            }
        }

        // 2. Brand-new `fresh` slots. When capped and there are more fresh slots
        // than `need`, pull from both ends (oldest + newest due) so visible new
        // textures still interleave without probing thousands of entries.
        let left_after_again = max.saturating_sub(due.again.len());
        if !capped || !fresh_pri || left_after_again > 0 {
            let range = self.due_fresh.range(..=(frame, u32::MAX));
            if !capped || !fresh_pri {
                for &(_, index) in range {
                    if let Some(w) = self.slots.get(&index) {
                        c[1] += 1;
                        c[4] = c[4].max(frame.saturating_sub(w.written));
                        due.fresh.push((w.written, index, w.write));
                    }
                }
            } else {
                let front_want = left_after_again.div_ceil(2);
                let back_want = left_after_again - front_want;
                let mut last_front: Option<(u64, u32)> = None;
                let mut front_got = 0usize;
                for &key in self.due_fresh.range(..=(frame, u32::MAX)) {
                    if front_got >= front_want {
                        break;
                    }
                    if let Some(w) = self.slots.get(&key.1) {
                        c[1] += 1;
                        c[4] = c[4].max(frame.saturating_sub(w.written));
                        due.fresh.push((w.written, key.1, w.write));
                        last_front = Some(key);
                        front_got += 1;
                    }
                }
                if front_got == front_want && back_want > 0 {
                    let mut back_got = 0usize;
                    for &key in self.due_fresh.range(..=(frame, u32::MAX)).rev() {
                        if back_got >= back_want || last_front.is_some_and(|lf| key <= lf) {
                            break;
                        }
                        if let Some(w) = self.slots.get(&key.1) {
                            c[1] += 1;
                            c[4] = c[4].max(frame.saturating_sub(w.written));
                            due.fresh.push((w.written, key.1, w.write));
                            back_got += 1;
                        }
                    }
                }
            }
        }

        // 3. Low-priority `recheck` slots: skip during active scene-cut surges
        // (`again + fresh >= 256`) and soft-cap to 64 while any high-priority
        // slots are present so rechecks never steal time budget from new textures.
        let high_pri = due.again.len() + due.fresh.len();
        let left_for_recheck = recheck_cap_for(capped, fresh_pri, surge_skip_recheck(), high_pri, max);
        if !capped || !fresh_pri || left_for_recheck > 0 {
            for &(_, index) in self.due_recheck.range(..=(frame, u32::MAX)) {
                if let Some(w) = self.slots.get(&index) {
                    c[1] += 1;
                    due.recheck.push((w.written, index, w.write, Some(w.checked)));
                    if capped && fresh_pri && due.recheck.len() >= left_for_recheck {
                        break;
                    }
                }
            }
        }
        // When `again + fresh` hit `max`, report the true pending backlog of
        // `due_again + due_fresh` slots due at `<= frame` so adaptive backlog
        // budgets and diagnostics are never truncated at `max`.
        if capped && fresh_pri && (due.again.len() + due.fresh.len()) >= max {
            let true_again = Self::count_due_le(&self.due_again, frame);
            let true_fresh = Self::count_due_le(&self.due_fresh, frame);
            c[1] = c[1].max(true_again + true_fresh);
        }
        (due, c)
    }

    /// Counts entries in `set` with `due <= frame` without walking the large
    /// already-due prefix under the queue mutex.
    ///
    /// - `O(1)` when empty, all entries are due (`last <= frame`), or none are
    ///   due (`first > frame`).
    /// - Otherwise subtracts the small future tail `(frame + 1, 0)..` from
    ///   `set.len()`, remaining 100% exact while avoiding 10k-27k node walks.
    #[inline]
    fn count_due_le(set: &std::collections::BTreeSet<(u64, u32)>, frame: u64) -> u64 {
        let len = set.len();
        if len == 0 {
            return 0;
        }
        if set.last().is_some_and(|&(d, _)| d <= frame) {
            return len as u64;
        }
        if set.first().is_some_and(|&(d, _)| d > frame) {
            return 0;
        }
        // `frame < u64::MAX` is guaranteed because `last.0 > frame`.
        let future = set.range((frame + 1, 0)..).count();
        len.saturating_sub(future) as u64
    }
}

/// What [`TextureQueue::recheck`] noted of a slot uploaded whole: where its
/// memory is (address, bytes), its fingerprint, the looks that found it
/// unchanged, the frame of the upload.
pub(crate) type Checked = (u64, u64, u64, u8, u64);

/// What the pass over textures picked by index found of a slot it took, as
/// told to the queue ([`HostHeap::texture_slots_told`]).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Told {
    /// Up to date ([`HostHeap::texture_slot_done`]): due again from frame
    /// `.0` with `.1` bytes of its memory there, or not until written.
    Done(Option<(u64, u64)>),
    /// Uploaded whole, looked at again ([`HostHeap::texture_slot_recheck`]):
    /// from frame, memory (address, bytes), fingerprint, looks, upload frame.
    Recheck(u64, (u64, u64), u64, u8, u64),
    /// Nothing to upload now ([`HostHeap::texture_slot_later`]): frame, most.
    Later(u64, u64),
    /// No room on the card ([`HostHeap::texture_slot_held`]): until frame.
    Held(u64),
}

/// The slots due, taken from the queue ([`TextureQueue::due_and_census`]):
/// `again` (`later`/`partly`), `fresh` (never uploaded), and `recheck`
/// (already uploaded whole and displayed).
#[derive(Default)]
pub(super) struct Due {
    pub(super) again: Vec<(u64, u32, u64, Option<Checked>)>,
    pub(super) fresh: Vec<(u64, u32, u64)>,
    pub(super) recheck: Vec<(u64, u32, u64, Option<Checked>)>,
}

impl Due {
    /// Up to `max` of them, in the order [`TextureQueue::due`] serves them.
    #[cfg(test)]
    pub(super) fn order(self, max: usize) -> Vec<(u32, u64)> {
        self.ordered(max).0
    }

    /// [`Due::order`], and beside it what [`TextureQueue::checked`] said of
    /// each when they were taken.
    pub(super) fn ordered(self, max: usize) -> (Vec<(u32, u64)>, Vec<Option<Checked>>) {
        let Due { mut again, mut fresh, mut recheck } = self;
        if !fresh_first() {
            again.extend(recheck);
            recheck = Vec::new();
        }
        // By the number of the write, counted over the run.
        again.sort_unstable_by(|a, b| b.2.cmp(&a.2));
        fresh.sort_unstable_by(|a, b| b.2.cmp(&a.2));
        let cap = (again.len() + fresh.len() + recheck.len()).min(max);
        let mut order: Vec<(u32, u64)> = Vec::with_capacity(cap);
        let mut known: Vec<Option<Checked>> = Vec::with_capacity(cap);
        // Wave T1-1: interleave `again` and `fresh` (1 `again` : 2 `fresh` newest/oldest)
        // when `fresh_first()` is on so short 4/8/16 ms time-capped passes always
        // deliver brand-new textures immediately alongside partial/unmapped retries.
        let (mut ai, mut new, mut old) = (0usize, 0usize, fresh.len());
        if fresh_first() && !fresh.is_empty() && !again.is_empty() {
            while order.len() < max && (ai < again.len() || new < old) {
                if ai < again.len() {
                    let &(_, index, write, checked) = &again[ai];
                    order.push((index, write));
                    known.push(checked);
                    ai += 1;
                }
                if new < old && order.len() < max {
                    order.push((fresh[new].1, fresh[new].2));
                    known.push(None);
                    new += 1;
                }
                if new < old && order.len() < max {
                    old -= 1;
                    order.push((fresh[old].1, fresh[old].2));
                    known.push(None);
                }
            }
        } else {
            for &(_, index, write, checked) in again.iter().take(max) {
                order.push((index, write));
                known.push(checked);
            }
            while new < old && order.len() < max {
                order.push((fresh[new].1, fresh[new].2));
                known.push(None);
                new += 1;
                if new < old && order.len() < max {
                    old -= 1;
                    order.push((fresh[old].1, fresh[old].2));
                    known.push(None);
                }
            }
        }
        if !recheck.is_empty() && order.len() < max {
            recheck.sort_unstable_by(|a, b| b.2.cmp(&a.2));
            let need = max - order.len();
            for &(_, index, write, checked) in recheck.iter().take(need) {
                order.push((index, write));
                known.push(checked);
            }
        }
        (order, known)
    }
}

impl TextureQueue {
    /// Slot `index` is up to date: out of the queue until written again.
    pub(super) fn done(&mut self, index: u32, write: u64) {
        if self.slots.get(&index).is_some_and(|w| w.write == write) {
            self.take_out(index);
        }
    }

    /// Nothing to upload at slot `index` now: looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    pub(super) fn later(&mut self, index: u32, write: u64, frame: u64, most: u64) {
        self.update_same(index, write, |w| {
            w.due = frame + (1u64 << w.looks.min(16)).min(most.max(1));
            w.looks = w.looks.saturating_add(1);
        });
    }

    /// The card has no room for the host copy slot `index` needs: it is
    /// not handed out again before frame `due`, or before the card has
    /// room again ([`TextureQueue::room`]). Nothing else of it changes: it
    /// is not a slot "waiting for its memory", and when it is due it has
    /// its old place among the slots never looked at. (It stayed due, so
    /// every pass on a full card looked at the same few hundred slots
    /// again and stopped there, and the slots behind them were never
    /// reached: the ones whose host copy exists and only wants bringing up
    /// to date, and the ones whose memory went, which is what lets host
    /// copies go and makes room.)
    pub(super) fn hold(&mut self, index: u32, write: u64, due: u64) {
        if self.update_same(index, write, |w| {
            w.due = w.due.max(due);
        }) {
            self.held.insert(index, write);
        }
    }

    /// The card has room again at `frame`: the slots held back for lack of
    /// it are due now, as if they had never been held. Returns how many.
    pub(super) fn room(&mut self, frame: u64) -> usize {
        let held = std::mem::take(&mut self.held);
        let mut back = 0;
        for (index, write) in held {
            if self.update_same(index, write, |w| {
                w.due = w.due.min(frame);
            }) {
                back += 1;
            }
        }
        back
    }

    /// Slot `index` was uploaded with `mapped` bytes of its memory there,
    /// not all of it: looked at again from frame `due`.
    pub(super) fn partly(&mut self, index: u32, write: u64, due: u64, mapped: u64) {
        self.update_same(index, write, |w| {
            (w.due, w.looks, w.mapped) = (due, 0, mapped.max(1));
        });
    }

    /// Slot `index` was uploaded whole from memory `at` (address, bytes)
    /// with fingerprint `print`: looked at again from frame `due`, for a
    /// title that fills a texture's memory after it wrote the view (the
    /// `looks`-th such look; `uploaded` is the upload's frame).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn recheck(&mut self, index: u32, write: u64, due: u64, at: (u64, u64), print: u64, looks: u8, uploaded: u64) {
        self.update_same(index, write, |w| {
            (w.due, w.looks, w.mapped) = (due, 1, 0);
            w.checked = (at.0, at.1, print, looks, uploaded);
        });
    }

    /// What [`TextureQueue::recheck`] noted of slot `index`, if it is
    /// waiting for such a look.
    pub(super) fn checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        self.slots.get(&index).map(|w| w.checked).filter(|c| c.2 != 0)
    }

    /// The memory slot `index`'s texture lies in was mapped, unmapped or
    /// written in `frame`: the slot is looked at from frame `due` as one
    /// written now, whatever was known of it (a pass at work on it does
    /// not take it out).
    pub(super) fn changed(&mut self, index: u32, frame: u64, due: u64) {
        self.writes += 1;
        let write = self.writes;
        let due = self.slots.get(&index).map_or(due, |w| w.due.min(due));
        self.put(index, Waiting { due, written: frame, write, looks: 0, mapped: 0, checked: (0, 0, 0, 0, 0) });
    }

    /// Bytes of slot `index`'s memory that were mapped at its last upload
    /// (0: not uploaded, or all of it was).
    pub(super) fn mapped(&self, index: u32) -> u64 {
        self.slots.get(&index).map_or(0, |w| w.mapped)
    }

    /// For the frame line (made with the slots due, by
    /// [`TextureQueue::due_and_census`]): slots in the queue; of them due at `frame`;
    /// waiting for their memory (looked at, never uploaded); uploaded in
    /// part; the frames the oldest due one not uploaded yet has waited
    /// since its write; and the slots uploaded whole that wait for a look
    /// again ([`TextureQueue::recheck`]). (Those were counted as waiting
    /// for their memory, and their writes as the oldest: 19,023 of a
    /// cutscene's 19,277 "waiting for their memory" were such slots,
    /// coolfox-20261126-223059 17:02:04, where 1,700 looks in all had found
    /// memory not there.)
    #[cfg(test)]
    pub(super) fn census(&self, frame: u64) -> [u64; 6] {
        let mut c = [self.slots.len() as u64, 0, 0, 0, 0, 0];
        for w in self.slots.values() {
            let again = w.checked.2 != 0;
            if w.mapped > 0 {
                c[3] += 1;
            } else if again {
                c[5] += 1;
            } else if w.looks > 0 {
                c[2] += 1;
            }
            if w.due <= frame {
                c[1] += 1;
                if !again {
                    c[4] = c[4].max(frame.saturating_sub(w.written));
                }
            }
        }
        c
    }

    /// The pass serves slot `index` (as handed out with `write`) in
    /// `frame`: if it was not served before (not uploaded in part, not
    /// waiting for a look again), counted in [`SERVED`]: at its first look,
    /// by the frames it was due and not taken; after looks that found its
    /// memory not there, by the frames since its write.
    pub(super) fn note_served(&self, index: u32, write: u64, frame: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(w) = self.slots.get(&index).filter(|w| w.write == write) else {
            return;
        };
        if w.mapped > 0 || w.checked.2 != 0 {
            return;
        }
        let (which, frames) = if w.looks == 0 {
            (0, frame.saturating_sub(w.due.max(w.written)))
        } else {
            (3, frame.saturating_sub(w.written))
        };
        SERVED[which].fetch_add(1, Relaxed);
        SERVED[which + 1].fetch_add(frames, Relaxed);
        SERVED[which + 2].fetch_max(frames, Relaxed);
    }
}

/// Slots of textures picked by index the pass served for the first time,
/// since the last 5-second line: at their first look, with the frames they
/// had been due before the pass took them (in all, and the most); after
/// looks that found their memory not there, with the frames since their
/// write (in all, and the most). ([`TextureQueue::note_served`].)
pub(crate) static SERVED: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Whether `view` is of a texture the title may fill itself: a texture it
/// placed in memory, or a texture object.
pub(crate) fn is_texture_view(view: &View) -> bool {
    match view {
        View::Placed(false, resource, _) => resource[0] != 1,
        View::Shader(r, _) => crate::resource::buffer_bytes(*r as crate::object::This).is_none(),
        _ => false,
    }
}

/// The queue of textures picked by index, locked by place `site`
/// (`crate::descriptor::queue_site`): for the places that hold it for many slots at a
/// time, how long it was held is counted when it is let go.
pub(super) struct QueueGuard<'a> {
    queue: std::sync::MutexGuard<'a, TextureQueue>,
    held: Option<(usize, std::time::Instant)>,
}

impl std::ops::Deref for QueueGuard<'_> {
    type Target = TextureQueue;
    fn deref(&self) -> &TextureQueue {
        &self.queue
    }
}

impl std::ops::DerefMut for QueueGuard<'_> {
    fn deref_mut(&mut self) -> &mut TextureQueue {
        &mut self.queue
    }
}

impl Drop for QueueGuard<'_> {
    fn drop(&mut self) {
        if let Some((site, since)) = self.held {
            crate::descriptor::QUEUE_LOCK[2][site].fetch_add(since.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

impl HostHeap {
    #[inline]
    fn drain_pending_ops(&self, textures: &mut TextureQueue) {
        if !self.pending_queue_nonempty.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        let ops = {
            let mut pending = self.pending_queue_ops.lock().unwrap_or_else(|e| e.into_inner());
            self.pending_queue_nonempty.store(false, std::sync::atomic::Ordering::Release);
            std::mem::take(&mut *pending)
        };
        apply_queue_ops(textures, coalesce_queue_ops(ops));
    }

    #[inline]
    fn push_pending_op(&self, op: QueueOp) {
        let mut pending = self.pending_queue_ops.lock().unwrap_or_else(|e| e.into_inner());
        pending.push(op);
        self.pending_queue_nonempty.store(true, std::sync::atomic::Ordering::Release);
    }

    /// Applies `op` immediately if `self.textures` is uncontended, otherwise
    /// hands it off to `pending_queue_ops` without blocking on the texture pass.
    fn try_apply_queue_op(&self, site: usize, op: QueueOp) {
        use std::sync::atomic::Ordering::Relaxed;
        if !async_queue_ops() {
            let mut textures = self.queue(site);
            apply_queue_op(&mut textures, op);
            return;
        }
        match self.textures.try_lock() {
            Ok(mut queue) => {
                crate::descriptor::QUEUE_LOCK[0][site].fetch_add(1, Relaxed);
                self.drain_pending_ops(&mut queue);
                apply_queue_op(&mut queue, op);
            }
            Err(std::sync::TryLockError::Poisoned(e)) => {
                let mut queue = e.into_inner();
                crate::descriptor::QUEUE_LOCK[0][site].fetch_add(1, Relaxed);
                self.drain_pending_ops(&mut queue);
                apply_queue_op(&mut queue, op);
            }
            Err(std::sync::TryLockError::WouldBlock) => {
                self.push_pending_op(op);
            }
        }
    }

    /// Removes a batch of stale slots from the texture queue, deferring to
    /// `pending_queue_ops` without blocking when `self.textures` is contended.
    pub(super) fn remove_queued_slots(&self, site: usize, slots: Vec<u32>) {
        use std::sync::atomic::Ordering::Relaxed;
        if !async_queue_ops() {
            let mut textures = self.queue(site);
            for slot in slots {
                textures.remove(slot);
            }
            return;
        }
        match self.textures.try_lock() {
            Ok(mut queue) => {
                crate::descriptor::QUEUE_LOCK[0][site].fetch_add(1, Relaxed);
                self.drain_pending_ops(&mut queue);
                for slot in slots {
                    queue.remove(slot);
                }
            }
            Err(std::sync::TryLockError::Poisoned(e)) => {
                let mut queue = e.into_inner();
                crate::descriptor::QUEUE_LOCK[0][site].fetch_add(1, Relaxed);
                self.drain_pending_ops(&mut queue);
                for slot in slots {
                    queue.remove(slot);
                }
            }
            Err(std::sync::TryLockError::WouldBlock) => {
                let mut pending = self.pending_queue_ops.lock().unwrap_or_else(|e| e.into_inner());
                pending.extend(slots.into_iter().map(QueueOp::Remove));
                self.pending_queue_nonempty.store(true, std::sync::atomic::Ordering::Release);
            }
        }
    }

    pub(super) fn queue(&self, site: usize) -> QueueGuard<'_> {
        use crate::descriptor::queue_site::{DUE, MADE_DUE, STALE};
        use std::sync::atomic::Ordering::Relaxed;
        let mut queue = match self.textures.try_lock() {
            Ok(queue) => queue,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                let started = std::time::Instant::now();
                let queue = self.textures.lock().unwrap_or_else(|e| e.into_inner());
                crate::descriptor::QUEUE_LOCK[1][site].fetch_add(crate::descriptor::waited(0, started), Relaxed);
                queue
            }
        };
        crate::descriptor::QUEUE_LOCK[0][site].fetch_add(1, Relaxed);
        let held = matches!(site, DUE | MADE_DUE | STALE).then(|| (site, std::time::Instant::now()));
        self.drain_pending_ops(&mut queue);
        QueueGuard { queue, held }
    }

    /// Whether the queue holds title slot `index`, by its marks
    /// ([`QueueMarks`]), without its lock; `None`: ask the queue (the marks
    /// are not used, or do not reach the slot).
    pub(super) fn queued(&self, index: u32) -> Option<bool> {
        if !queue_marks() {
            return None;
        }
        self.marks.get(index).map(|write| write != 0)
    }

    /// Up to `max` title slots whose texture view is due at `frame`, each
    /// with its write number, in the order to serve them
    /// ([`TextureQueue::due`]), and the queue's counts
    /// ([`TextureQueue::census`]).
    #[cfg(test)]
    pub(crate) fn texture_slots_due(&self, frame: u64, max: usize) -> (Vec<(u32, u64)>, [u64; 6]) {
        let (due, census) = self.queue(crate::descriptor::queue_site::DUE).due_and_census(frame);
        (if max == 0 { Vec::new() } else { due.order(max) }, census)
    }

    /// Up to `max` title slots whose texture view is due at `frame`, each
    /// with its write number, in the order to serve them
    /// ([`TextureQueue::due`]); beside each slot what
    /// [`TextureQueue::checked`] said of it then, read in the same take of
    /// the lock (the pass asked it slot by slot, under the lock each time);
    /// and the queue's counts ([`TextureQueue::census`]).
    pub(crate) fn texture_slots_due_known(&self, frame: u64, max: usize) -> (Vec<(u32, u64)>, Vec<Option<Checked>>, [u64; 6]) {
        let (due, census) = self
            .queue(crate::descriptor::queue_site::DUE)
            .due_and_census_capped(frame, max);
        let (order, known) = if max == 0 { (Vec::new(), Vec::new()) } else { due.ordered(max) };
        (order, known, census)
    }

    /// The write of the entry the queue holds for title slot `index`, by its
    /// marks (0: none; [`QueueMarks`]); `None`: not known so (ask the queue).
    pub(crate) fn texture_slot_write(&self, index: u32) -> Option<u64> {
        if !queue_marks() {
            return None;
        }
        self.marks.get(index)
    }

    /// What the pass found of slots it took, each with the write it was
    /// handed and the frame it was found in, told under one take of the
    /// lock, as [`HostHeap::texture_slot_done`], `_recheck`, `_later` and
    /// `_held` tell it one at a time. Leaves `told` empty.
    pub(crate) fn texture_slots_told(&self, told: &mut Vec<(u32, u64, u64, Told)>) {
        if told.is_empty() {
            return;
        }
        let mut textures = self.queue(crate::descriptor::queue_site::TELL);
        for (index, write, frame, what) in told.drain(..) {
            match what {
                Told::Done(again) => {
                    textures.note_served(index, write, frame);
                    match again {
                        Some((due, mapped)) => textures.partly(index, write, due, mapped),
                        None => textures.done(index, write),
                    }
                }
                Told::Recheck(due, at, print, looks, uploaded) => {
                    textures.note_served(index, write, frame);
                    textures.recheck(index, write, due, at, print, looks, uploaded);
                }
                Told::Later(at, most) => textures.later(index, write, at, most),
                Told::Held(due) => textures.hold(index, write, due),
            }
        }
    }

    /// A number that changes when a slot is written or made due anew, and
    /// whether memory was noted since a pass last took the notes.
    pub(crate) fn texture_news(&self) -> (u64, bool) {
        let writes = self.queue(crate::descriptor::queue_site::OTHER).writes;
        let noted = |ranges: &Mutex<Vec<(u64, u64)>>| !ranges.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
        (writes, noted(&REMAPPED) || noted(&PAGE_WRITTEN) || noted(&BAKE_PAGE_WRITTEN))
    }

    /// Every title slot of the queue that is due at `frame`, and whether
    /// it was uploaded before (in part, or whole and waiting for another
    /// look): for the card accounting line
    /// (`crate::resource::card_accounting`).
    pub(crate) fn texture_slots_all_due(&self, frame: u64) -> Vec<(u32, bool)> {
        let textures = self.queue(crate::descriptor::queue_site::OTHER);
        textures
            .slots
            .iter()
            .filter(|(_, w)| w.due <= frame)
            .map(|(&index, w)| (index, w.mapped > 0 || w.checked.2 != 0))
            .collect()
    }

    /// The texture view of title slot `index` (as handed out with `write`)
    /// was brought up to date: due again from frame `again` (uploaded with
    /// that many bytes of its memory there, not all), or not until the
    /// slot is written again.
    pub(crate) fn texture_slot_done(&self, index: u32, write: u64, again: Option<(u64, u64)>) {
        let mut textures = self.queue(crate::descriptor::queue_site::TELL);
        textures.note_served(index, write, crate::frame::current());
        match again {
            Some((frame, mapped)) => textures.partly(index, write, frame, mapped),
            None => textures.done(index, write),
        }
    }

    /// Title slot `index` was uploaded whole: see [`TextureQueue::recheck`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn texture_slot_recheck(
        &self,
        index: u32,
        write: u64,
        due: u64,
        at: (u64, u64),
        print: u64,
        looks: u8,
        uploaded: u64,
    ) {
        let mut textures = self.queue(crate::descriptor::queue_site::TELL);
        textures.note_served(index, write, crate::frame::current());
        textures.recheck(index, write, due, at, print, looks, uploaded);
    }

    /// See [`TextureQueue::checked`].
    pub(crate) fn texture_slot_checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        self.queue(crate::descriptor::queue_site::TELL).checked(index)
    }

    /// Nothing to upload at title slot `index` now (its memory is not
    /// mapped, or no more of it than before): looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    pub(crate) fn texture_slot_later(&self, index: u32, write: u64, frame: u64, most: u64) {
        let mut textures = self.queue(crate::descriptor::queue_site::TELL);
        textures.later(index, write, frame, most);
    }

    /// See [`TextureQueue::hold`].
    pub(crate) fn texture_slot_held(&self, index: u32, write: u64, due: u64) {
        self.queue(crate::descriptor::queue_site::TELL).hold(index, write, due);
    }

    /// See [`TextureQueue::room`].
    pub(crate) fn texture_slots_room(&self, frame: u64) -> usize {
        self.queue(crate::descriptor::queue_site::MADE_DUE).room(frame)
    }

    /// Bytes of title slot `index`'s memory that were mapped when it was
    /// last uploaded in part (0: not uploaded, or whole).
    pub(crate) fn texture_slot_mapped(&self, index: u32) -> u64 {
        self.queue(crate::descriptor::queue_site::TELL).mapped(index)
    }

    /// Takes the ranges of title memory the runtime mapped, unmapped or
    /// wrote since the last call ([`remapped`]) and makes the slots whose
    /// placed texture lies there due from the next frame (by when a write
    /// under way has landed): memory that arrived is uploaded, memory that
    /// went makes the slot null ([`HostHeap::texture_slot_gone`]), and a
    /// texture streamed into the place of another of the same description
    /// is uploaded although no descriptor says so. Slots tables read are
    /// left to their draws. Returns how many slots it made due.
    /// shortcut: the ranges are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    pub(crate) fn texture_slots_remapped(&self, frame: u64) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        self.texture_slots_page_written(frame);
        let mut ranges = std::mem::take(&mut *REMAPPED.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        join(&mut ranges);
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_in(start, end)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.queue(crate::descriptor::queue_site::MADE_DUE);
        for &slot in &slots {
            textures.changed(slot, frame, frame + 1);
        }
        STALE[3].fetch_add(slots.len() as u64, Relaxed);
        slots.len()
    }

    /// Makes the slots of the textures filled with less than was mapped
    /// ([`read_short`]) due from the next frame on. Returns how many.
    pub(crate) fn texture_slots_short(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        let starts = std::mem::take(&mut SHORT.lock().unwrap_or_else(|e| e.into_inner()).0);
        if starts.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.queue(crate::descriptor::queue_site::MADE_DUE);
        for &slot in &slots {
            textures.changed(slot, frame, frame + 1);
        }
        slots.len()
    }

    /// Takes the ranges of title memory written behind the guards' back
    /// since the last call ([`page_written`]) and finds the slots whose
    /// placed texture holds bytes of them ([`Spans::slots_holding`]). A
    /// slot whose texture was uploaded before the write shows the bytes
    /// from before: with `VICTORY_PAGE_WRITES` (`crate::watch::page_writes`,
    /// bit 2) it is due again [`PAGE_WRITE_AFTER`] frames on, as memory
    /// mapped under it would make it ([`HostHeap::texture_slots_remapped`]);
    /// its host copy exists, so the upload needs no room on the card. A
    /// slot still waiting for its first upload is left as it is: that
    /// upload takes the bytes that are there by then. Slots tables read
    /// are left to their draws. Counted either way; returns how many slots
    /// it made due.
    fn texture_slots_page_written(&self, frame: u64) -> usize {
        let ranges = std::mem::take(&mut *PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        let due = crate::watch::page_writes() & 2 != 0;
        let made_due = self.slots_written_under(&ranges, frame, due)[2];
        if !due {
            let mut kept = BAKE_PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
            kept.extend(ranges);
            if kept.len() > 256 {
                join(&mut kept);
                const MOST: usize = 1 << 14;
                if kept.len() > MOST {
                    let drop_n = kept.len() - MOST;
                    kept.drain(..drop_n);
                }
            }
        }
        made_due
    }

    /// Wakes uploaded placed-texture slots touched by recent physical-page
    /// writes (DirectStorage completions) immediately (`due = frame`) right
    /// before a one-shot ped/decoration bake draw.
    pub(crate) fn texture_slots_bake_written(&self, frame: u64) -> usize {
        let mut ranges = std::mem::take(&mut *BAKE_PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        join(&mut ranges);
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_holding(start, end)).collect()
        };
        if slots.is_empty() {
            return 0;
        }
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.queue(crate::descriptor::queue_site::MADE_DUE);
        slots.retain(|slot| textures.slots.get(slot).is_none_or(|w| w.mapped > 0 || w.checked.2 != 0));
        for &slot in &slots {
            textures.changed(slot, frame, frame);
        }
        slots.len()
    }

    /// [`HostHeap::texture_slots_page_written`] for `ranges` (start, end):
    /// the slots that held bytes of them, those of them uploaded before,
    /// and those made due (the latter, if `due`).
    pub(super) fn slots_written_under(&self, ranges: &[(u64, u64)], frame: u64, due: bool) -> [usize; 3] {
        use std::sync::atomic::Ordering::Relaxed;
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_holding(start, end)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let held = slots.len();
        let mut textures = self.queue(crate::descriptor::queue_site::MADE_DUE);
        // Uploaded before: out of the queue, or in it after an upload (in
        // part, or whole and being looked at again).
        slots.retain(|slot| textures.slots.get(slot).is_none_or(|w| w.mapped > 0 || w.checked.2 != 0));
        PAGE_WRITES[2].fetch_add(held as u64, Relaxed);
        PAGE_WRITES[3].fetch_add(slots.len() as u64, Relaxed);
        if !due {
            return [held, slots.len(), 0];
        }
        for &slot in &slots {
            textures.changed(slot, frame, frame + PAGE_WRITE_AFTER);
        }
        [held, slots.len(), slots.len()]
    }

    /// Levels on demand (`crate::tiles`): the card has room, so the slots
    /// of up to [`Self::WAITING_A_PASS`] placed textures whose upload left
    /// a held level without tiles at least a second ago
    /// ([`levels_waiting`]) are due again from the next frame, as memory
    /// mapped under them would make them
    /// ([`HostHeap::texture_slots_remapped`]): the upload then gives the
    /// level its tiles. To be called only while the card has room: without
    /// it the upload would give nothing again. Slots tables read are left
    /// to their draws (`texture.rs` `upload` asks again for those). Returns
    /// how many slots it made due.
    /// shortcut: kept in one place for all heaps, as the starts below.
    pub(crate) fn texture_slots_waiting(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        let starts: Vec<u64> = {
            let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
            if waiting.is_empty() {
                return 0;
            }
            let starts: Vec<u64> = waiting
                .iter()
                .filter(|&(_, &since)| crate::host::long_ago(since, 1000, 2))
                .map(|(&start, _)| start)
                .take(Self::WAITING_A_PASS)
                .collect();
            for start in &starts {
                waiting.remove(start);
            }
            starts
        };
        if starts.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.queue(crate::descriptor::queue_site::MADE_DUE);
        for &slot in &slots {
            textures.changed(slot, frame, frame + 1);
        }
        crate::tiles::STATS[10].fetch_add(slots.len() as u64, std::sync::atomic::Ordering::Relaxed);
        slots.len()
    }

    /// Textures a pass asks again for their levels
    /// ([`HostHeap::texture_slots_waiting`]): the first ones given tiles
    /// may take the room the others were asked for, and an upload that
    /// gives nothing is a whole texture staged and copied for nothing.
    const WAITING_A_PASS: usize = 128;

    /// Title slot `index` is a table's ([`HostHeap::tabled`]). `read`: a
    /// draw read it through the table and brought what it views up to
    /// date, so the slot leaves the queue of textures picked by index; the
    /// caller makes the host slot in place ([`HostHeap::mirror`]), as the
    /// pass would have, for a shader that picks it by index all the same.
    pub(crate) fn texture_slot_tabled(&self, index: u32, read: bool) {
        self.tabled_in(index, read, crate::frame::current());
    }

    /// [`HostHeap::texture_slot_tabled`] in frame `frame`.
    pub(super) fn tabled_in(&self, index: u32, read: bool, frame: u64) {
        self.tabled_in_as(index, read, frame, tabled_reread());
    }

    /// [`HostHeap::tabled_in`], with [`tabled_reread`] as `reread` says.
    pub(super) fn tabled_in_as(&self, index: u32, read: bool, frame: u64, reread: bool) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(stamp) = self.tabled.get(index as usize) else {
            return;
        };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        let old = stamp.load(Relaxed);
        if !read {
            if old & !TABLED_READ != now {
                stamp.store(now, Relaxed);
            }
            return;
        }
        // Once per slot and frame: tables are read by every draw.
        if old != now | TABLED_READ {
            stamp.store(now | TABLED_READ, Relaxed);
            if tabled_out() {
                // Not in the queue: nothing to take out.
                if self.queued(index) == Some(false) {
                    not_taken(crate::descriptor::queue_site::TABLE);
                    return;
                }
                self.try_apply_queue_op(
                    crate::descriptor::queue_site::TABLE,
                    QueueOp::TableRemove { index, reread: false },
                );
            }
        } else if tabled_out() && reread && self.queued(index) == Some(true) {
            // Read again in the frame of its first read, and queued since
            // that read (the title wrote it again, due `TABLED_GRACE` frames
            // on): this draw brought it up to date too. Asked by the marks
            // alone (without them, every read would take the lock).
            self.try_apply_queue_op(
                crate::descriptor::queue_site::TABLE,
                QueueOp::TableRemove { index, reread: true },
            );
        }
    }

    /// Whether title slot `index` is in the queue of textures picked by
    /// index, by its marks ([`QueueMarks`]; false if they are not used).
    pub(crate) fn texture_slot_queued(&self, index: u32) -> bool {
        self.queued(index) == Some(true)
    }

    /// Whether title slot `index` was a table's within the last
    /// [`TABLED_FRAMES`] frames before `frame` (never, if such slots are
    /// to be queued as any other).
    pub(super) fn tabled_lately(&self, index: u32, frame: u64) -> bool {
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        tabled_out() && stamp != 0 && u64::from(now.wrapping_sub(stamp)) <= TABLED_FRAMES
    }

    /// What `tabled` holds for title slot `index`; 0: never a table's.
    pub(super) fn tabled_stamp(&self, index: u32) -> u32 {
        self.tabled
            .get(index as usize)
            .map_or(0, |s| s.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// The queue's part of a write of title slot `index` in `frame`:
    /// `texture`, whether it now holds a view of a texture the title may
    /// fill; `seen` as for [`HostHeap::note_buffer`].
    pub(super) fn queue_texture(&self, index: u32, texture: bool, seen: bool, frame: u64) {
        let stamp = if tabled_out() { self.tabled_stamp(index) } else { 0 };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        // A table's slot lately: the draw that reads it uploads its
        // texture, so its write waits for that draw.
        let lately = stamp != 0 && u64::from(now.wrapping_sub(stamp & !TABLED_READ)) <= TABLED_FRAMES;
        // Made now by a draw of this frame that read it through a table:
        // up to date.
        let read_now = seen && stamp == now | TABLED_READ;
        let keeps = texture && !read_now;
        // Nothing changes when a slot made (not written) is one the queue
        // holds: it stays as it is (`TextureQueue::written`); or when the
        // slot is to leave a queue that does not hold it. (A write always
        // changes the queue.)
        let unchanged_if_queued = match (keeps, seen) {
            (true, true) => Some(true),
            (true, false) => None,
            (false, _) => Some(false),
        };
        if unchanged_if_queued.is_some() && self.queued(index) == unchanged_if_queued {
            not_taken(crate::descriptor::queue_site::WRITE);
            return;
        }
        let op = if keeps {
            let due = if lately && !seen {
                TABLED_WRITES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                frame + TABLED_GRACE
            } else {
                0
            };
            QueueOp::Written { index, frame, due, seen }
        } else {
            QueueOp::Remove(index)
        };
        self.try_apply_queue_op(crate::descriptor::queue_site::WRITE, op);
    }

    /// Title slot `index` lies in a table a draw reads or had made afresh:
    /// what it holds is the draw's to make ([`HostHeap::copied_tabled`]).
    pub(crate) fn slot_tabled(&self, index: u32) {
        self.tabled_in(index, false, crate::frame::current());
    }

    /// Like [`HostHeap::slot_tabled`], reusing a caller-hoisted frame number.
    #[inline]
    pub(crate) fn slot_tabled_in(&self, index: u32, frame: u64) {
        self.tabled_in(index, false, frame);
    }

    /// Like [`HostHeap::texture_slot_tabled`], reusing a caller-hoisted frame number.
    #[inline]
    pub(crate) fn texture_slot_tabled_in(&self, index: u32, read: bool, frame: u64) {
        self.tabled_in(index, read, frame);
    }

    /// Marks a contiguous range of title slots `[first, first + count)` as
    /// belonging to a descriptor table, reading `frame::current()` once instead
    /// of once per slot.
    pub(crate) fn slots_tabled_batch(&self, first: u32, count: u32) {
        use std::sync::atomic::Ordering::Relaxed;
        let now = (crate::frame::current() as u32).wrapping_add(1) & !TABLED_READ;
        let start = first as usize;
        let end = start.saturating_add(count as usize).min(self.tabled.len());
        for stamp in &self.tabled[start..end] {
            if stamp.load(Relaxed) & !TABLED_READ != now {
                stamp.store(now, Relaxed);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fresh_slots_outrank_recheck_and_incremental_census_matches() {
        let mut q = TextureQueue::default();
        // Two slots already uploaded whole and scheduled for background recheck.
        q.written(1, 1, 0, false);
        q.written(2, 2, 0, false);
        let w1 = q.due(10, 10).iter().find(|d| d.0 == 1).unwrap().1;
        let w2 = q.due(10, 10).iter().find(|d| d.0 == 2).unwrap().1;
        q.recheck(1, w1, 5, (0x1000, 4096), 0xaa, 0, 2);
        q.recheck(2, w2, 5, (0x2000, 4096), 0xbb, 0, 2);

        // One slot waiting on unmapped memory (`later`) and two brand-new `fresh` slots.
        q.written(3, 3, 0, false);
        let w3 = q.due(10, 10).iter().find(|d| d.0 == 3).unwrap().1;
        q.later(3, w3, 4, 4); // due at frame 5
        q.written(4, 5, 5, false); // fresh
        q.written(5, 5, 5, false); // fresh (newest)
        // One future slot not due yet.
        q.written(6, 5, 20, false);

        let (due, census) = q.due_and_census(5);
        assert_eq!(census, q.census(5));
        let (order, known) = due.ordered(10);
        let slots: Vec<u32> = order.iter().map(|&(s, _)| s).collect();
        // Priority order: `later` (3) -> `fresh` (5, 4) -> `recheck` (2, 1).
        assert_eq!(slots, [3, 5, 4, 2, 1]);
        assert_eq!(known[0], None);
        assert_eq!(known[1], None);
        assert_eq!(known[2], None);
        assert!(known[3].is_some());
        assert!(known[4].is_some());

        // Capped pass still serves `later` + `fresh` without being starved by `recheck`.
        let capped: Vec<u32> = q.due(5, 3).into_iter().map(|d| d.0).collect();
        assert_eq!(capped, [3, 5, 4]);

        // Verify incremental census remains exact across hold/room/changed/done.
        let w4 = order.iter().find(|d| d.0 == 4).unwrap().1;
        q.hold(4, w4, 15);
        assert_eq!(q.due_and_census(5).1, q.census(5));
        assert_eq!(q.room(6), 1);
        assert_eq!(q.due_and_census(6).1, q.census(6));
        q.changed(1, 7, 7);
        assert_eq!(q.due_and_census(7).1, q.census(7));
        q.done(3, w3);
        assert_eq!(q.due_and_census(20).1, q.census(20));
    }

    #[test]
    fn phase_h_capped_due_skips_recheck_bucket() {
        let mut q = TextureQueue::default();
        // Populate 200 low-priority recheck slots due at frame 5.
        for s in 1..=200u32 {
            q.written(s, 1, 0, false);
            let w = q.slots.get(&s).unwrap().write;
            q.recheck(s, w, 5, (u64::from(s) << 12, 4096), u64::from(s), 0, 1);
        }
        // Add 2 again slots + 6 fresh slots due at frame 5.
        for s in 300..302u32 {
            q.written(s, 2, 0, false);
            let w = q.slots.get(&s).unwrap().write;
            q.later(s, w, 4, 4);
        }
        for s in 400..406u32 {
            q.written(s, 5, 5, false);
        }
        // Capped at 6: must collect 2 again + 4 fresh and skip all 200 rechecks.
        let (due, _) = q.due_and_census_capped(5, 6);
        assert_eq!(due.again.len(), 2);
        assert_eq!(due.fresh.len(), 4);
        assert!(due.recheck.is_empty(), "recheck bucket must be skipped when again+fresh fill max");
        let (order, known) = due.ordered(6);
        assert_eq!(order.len(), 6);
        assert!(known.iter().all(|k| k.is_none()));

        // Capped at 10: 2 again + 6 fresh + 2 rechecks.
        let (due2, _) = q.due_and_census_capped(5, 10);
        assert_eq!(due2.again.len(), 2);
        assert_eq!(due2.fresh.len(), 6);
        assert_eq!(due2.recheck.len(), 2);
    }

    #[test]
    fn phase_h_pending_queue_ops_preserve_order() {
        let mut q = TextureQueue::default();
        apply_queue_ops(
            &mut q,
            [
                QueueOp::Written { index: 10, frame: 1, due: 0, seen: false },
                QueueOp::Written { index: 11, frame: 1, due: 0, seen: false },
                QueueOp::Remove(10),
                QueueOp::Written { index: 11, frame: 2, due: 5, seen: true }, // seen: keep existing
                QueueOp::TableRemove { index: 11, reread: false },
                QueueOp::Written { index: 12, frame: 3, due: 3, seen: false },
            ],
        );
        assert!(!q.slots.contains_key(&10));
        assert!(!q.slots.contains_key(&11));
        assert!(q.slots.contains_key(&12));
        assert_eq!(q.due_and_census(5).1, q.census(5));
    }

    #[test]
    fn phase_j_census_reports_true_backlog_beyond_cap() {
        let mut q = TextureQueue::default();
        // 1,200 fresh slots due at frame 5, plus 200 future fresh slots due at frame 20.
        for s in 0..1200u32 {
            q.written(s, 5, 5, false);
        }
        for s in 1200..1400u32 {
            q.written(s, 5, 20, false);
        }
        // Capped at 512: returned due set is bounded to 512, while census[1]
        // reports the exact 1,200 due slots (never truncated at 512).
        let (due, census) = q.due_and_census_capped(5, 512);
        assert_eq!(due.again.len() + due.fresh.len(), 512);
        assert_eq!(census[0], 1400);
        assert_eq!(census[1], 1200);
    }

    #[test]
    fn phase_k_count_due_le_matches_brute_force_all_edge_cases() {
        let mut set = std::collections::BTreeSet::new();
        assert_eq!(TextureQueue::count_due_le(&set, 0), 0);
        assert_eq!(TextureQueue::count_due_le(&set, u64::MAX), 0);

        for s in 0..50u32 {
            set.insert((10, s));
        }
        for s in 50..80u32 {
            set.insert((20, s));
        }
        set.insert((u64::MAX, 99));

        for frame in [0, 9, 10, 11, 19, 20, 21, u64::MAX - 1, u64::MAX] {
            let expected = set.range(..=(frame, u32::MAX)).count() as u64;
            assert_eq!(
                TextureQueue::count_due_le(&set, frame),
                expected,
                "mismatch at frame={frame}"
            );
        }
    }

    #[test]
    fn phase_m1_coalesce_queue_ops_matches_uncoalesced_replay() {
        let mut ops = Vec::new();
        for i in 0..8u32 {
            ops.push(QueueOp::Written { index: i, frame: 1, due: 1, seen: false });
            ops.push(QueueOp::Written { index: i, frame: 2, due: 2, seen: true });
            ops.push(QueueOp::Written { index: i, frame: 3, due: 3, seen: false });
        }
        ops.push(QueueOp::Remove(0));
        ops.push(QueueOp::Remove(0));
        ops.push(QueueOp::Remove(1));
        ops.push(QueueOp::Written { index: 1, frame: 4, due: 4, seen: false });
        ops.push(QueueOp::TableRemove { index: 2, reread: false });
        ops.push(QueueOp::Written { index: 3, frame: 5, due: 9, seen: true });

        let coalesced = coalesce_queue_ops(ops.clone());
        assert!(coalesced.len() < ops.len(), "should collapse redundant ops");

        let mut q_raw = TextureQueue::default();
        let mut q_opt = TextureQueue::default();
        apply_queue_ops(&mut q_raw, ops);
        apply_queue_ops(&mut q_opt, coalesced);

        assert_eq!(q_raw.slots.len(), q_opt.slots.len());
        for (&idx, w_raw) in &q_raw.slots {
            let w_opt = q_opt.slots.get(&idx).expect("missing slot after coalesce");
            assert_eq!(w_raw.due, w_opt.due, "due mismatch slot={idx}");
            assert_eq!(w_raw.written, w_opt.written, "written mismatch slot={idx}");
            assert_eq!(w_raw.looks, w_opt.looks, "looks mismatch slot={idx}");
        }
        assert_eq!(q_raw.due_and_census(10).1, q_opt.due_and_census(10).1);
    }

    #[test]
    fn phase_sload_surge_recheck_deferral_and_recovery() {
        // Pure cap logic across calm, mild backlog, heavy surge, uncapped, and disabled.
        assert_eq!(recheck_cap_for(true, true, true, 0, 384), 384);
        assert_eq!(recheck_cap_for(true, true, true, 10, 384), SURGE_RECHECK_SOFT_CAP);
        assert_eq!(recheck_cap_for(true, true, true, 255, 384), SURGE_RECHECK_SOFT_CAP);
        assert_eq!(recheck_cap_for(true, true, true, 256, 512), 0);
        assert_eq!(recheck_cap_for(true, true, false, 256, 512), 256);
        assert_eq!(recheck_cap_for(false, true, true, 300, usize::MAX), usize::MAX - 300);

        // End-to-end queue check: 300 fresh slots + 500 recheck slots -> capped pass
        // skips all rechecks; once fresh drains to 0, rechecks resume normally.
        let mut q = TextureQueue::default();
        let mut fresh_writes = Vec::with_capacity(300);
        for i in 0..300u32 {
            q.written(i, 1, 1, false);
            fresh_writes.push((i, q.writes));
        }
        for i in 1000..1500u32 {
            q.written(i, 1, 1, false);
            let w = q.writes;
            q.recheck(i, w, 1, (0x10000 + u64::from(i) * 64, 64), 0xdead_beef, 0, 1);
        }
        let (due_surge, _) = q.due_and_census_capped(1, 512);
        assert_eq!(due_surge.fresh.len(), 300);
        assert_eq!(due_surge.recheck.len(), 0, "rechecks must be skipped during >=256 surge");

        // Drain fresh slots -> rechecks immediately recover.
        for (i, w) in fresh_writes {
            q.done(i, w);
        }
        let (due_calm, _) = q.due_and_census_capped(1, 384);
        assert_eq!(due_calm.fresh.len(), 0);
        assert_eq!(due_calm.recheck.len(), 384, "rechecks must recover once surge drains");
    }

    #[test]
    fn wave_t1_fresh_quota_prevents_again_starvation_with_full_spillover() {
        let mut q = TextureQueue::default();
        // 300 unmapped/partial retries (`again`) + 300 brand-new `fresh` slots due at frame 10.
        for s in 1..=300u32 {
            q.written(s, 1, 0, false);
            let w = q.writes;
            q.later(s, w, 9, 4); // due at frame 10
        }
        for s in 1001..=1300u32 {
            q.written(s, 10, 10, false);
        }
        // Capped at 100: fresh reserves 70%, again gets 30% (zero starvation either way).
        let (due, census) = q.due_and_census_capped(10, 100);
        assert_eq!(due.fresh.len(), 70);
        assert_eq!(due.again.len(), 30);
        assert_eq!(census[1], 600, "true backlog must stay untruncated");

        // Interleaving ensures even a short 30-slot time cutoff serves ~20 fresh + ~10 again.
        let (order, _) = due.ordered(100);
        let first_30_fresh = order.iter().take(30).filter(|&&(idx, _)| idx >= 1001).count();
        let first_30_again = order.iter().take(30).filter(|&&(idx, _)| idx <= 300).count();
        assert_eq!(first_30_fresh, 20);
        assert_eq!(first_30_again, 10);

        // Spillover: if only 10 fresh are due, again receives the remaining 90 slots.
        let mut q2 = TextureQueue::default();
        for s in 1..=200u32 {
            q2.written(s, 1, 0, false);
            let w = q2.writes;
            q2.later(s, w, 9, 4);
        }
        for s in 1001..=1010u32 {
            q2.written(s, 10, 10, false);
        }
        let (due2, _) = q2.due_and_census_capped(10, 100);
        assert_eq!(due2.fresh.len(), 10);
        assert_eq!(due2.again.len(), 90);
    }
}

