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

/// The queue of title slots whose texture view waits to be brought up to
/// date for shaders that pick textures by index: which are due, and in
/// which order (no host heap needed, so it is tested without one).
#[derive(Default)]
pub(crate) struct TextureQueue {
    pub(super) slots: std::collections::HashMap<u32, Waiting, std::hash::BuildHasherDefault<SlotHash>>,
    /// Ordered `(due_frame, slot_index)` index so `due_and_census(frame)` only
    /// walks entries with `due <= frame` instead of scanning the entire queue
    /// under the mutex.
    due_index: std::collections::BTreeSet<(u64, u32)>,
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
    /// `due_index` and incremental `counts` strictly synchronized.
    #[inline]
    fn update_same(&mut self, index: u32, write: u64, f: impl FnOnce(&mut Waiting)) -> bool {
        let Some(w) = self.slots.get_mut(&index).filter(|w| w.write == write) else {
            return false;
        };
        let old = *w;
        f(w);
        let new = *w;
        if old.due != new.due {
            self.due_index.remove(&(old.due, index));
            self.due_index.insert((new.due, index));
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
            self.due_index.remove(&(old.due, index));
            self.note_removed(&old);
        }
        self.due_index.insert((waiting.due, index));
        self.note_added(&waiting);
    }

    /// Slot `index` leaves the queue; whether it was there.
    pub(super) fn take_out(&mut self, index: u32) -> bool {
        let Some(old) = self.slots.remove(&index) else {
            return false;
        };
        self.due_index.remove(&(old.due, index));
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

    /// [`TextureQueue::due`]'s slots, not in order yet, and
    /// [`TextureQueue::census`], scanning only entries with `due <= frame` via
    /// `due_index` (`O(due)` instead of `O(total_slots)` under the mutex).
    pub(super) fn due_and_census(&self, frame: u64) -> (Due, [u64; 6]) {
        let mut due = Due::default();
        let mut c = [
            self.slots.len() as u64,
            0,
            self.counts[0],
            self.counts[1],
            0,
            self.counts[2],
        ];
        for &(_, index) in self.due_index.range(..=(frame, u32::MAX)) {
            let Some(w) = self.slots.get(&index) else {
                continue;
            };
            c[1] += 1;
            let is_recheck = w.checked.2 != 0;
            if !is_recheck {
                c[4] = c[4].max(frame.saturating_sub(w.written));
            }
            if is_recheck {
                due.recheck.push((w.written, index, w.write, Some(w.checked)));
            } else if w.looks > 0 || w.mapped > 0 {
                due.again.push((w.written, index, w.write, None));
            } else {
                due.fresh.push((w.written, index, w.write));
            }
        }
        (due, c)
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
        for &(_, index, write, checked) in again.iter().take(max) {
            order.push((index, write));
            known.push(checked);
        }
        let (mut new, mut old) = (0, fresh.len());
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
}

