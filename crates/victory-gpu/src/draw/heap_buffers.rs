//! Per-frame pass over heap buffer views for shaders that pick buffers by
//! index (`State::heap_buffers`).
//!
//! Extracted from `draw/mod.rs` as a dedicated module (symmetric with
//! `draw/heap_textures.rs`) with bucketed round-robin tracking and an
//! incrementally maintained per-copy span cache so steady-state frames avoid
//! re-iterating all 70k-83k slots.

use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use victory_shader::ResourceType;

use super::view_kind;

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree; with `VICTORY_VIEW_EXTENT=0` it counts the views that were
/// read stale.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);

/// Passes over the view heap's buffer views for shaders that pick them by
/// index (`State::heap_buffers`), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);

/// Of the passes, nanoseconds since the last frame line: looking at slots,
/// the spans and refreshes of their copies, the texture side.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_SPLIT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Default number of passes after which every unchanged buffer slot of the
/// heap has been looked at again (`VICTORY_HEAP_ROUND`, clamped `1..=128`).
/// Written slots are always picked up immediately on the next pass via
/// `HostHeap::buffer_changes()`.
const DEFAULT_HEAP_ROUND: u64 = 32;

pub(crate) fn heap_round() -> u64 {
    static ROUND: OnceLock<u64> = OnceLock::new();
    *ROUND.get_or_init(|| {
        std::env::var("VICTORY_HEAP_ROUND")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(DEFAULT_HEAP_ROUND, |n| n.clamp(1, 128))
    })
}

/// Whether the slots looked at again for no write are a part of them at
/// every pass, each slot once per [`heap_round`] (`VICTORY_HEAP_SPREAD=0`:
/// all of them at once every `heap_round` passes, as before).
fn heap_spread() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SPREAD").is_none_or(|v| v != "0"))
}

type SlotBucket<T> = HashMap<u32, (usize, T, u64, u64), BuildHasherDefault<crate::host::AddressHash>>;

/// Bucketed per-slot buffer view ranges partitioned by `slot % parts`, paired
/// with an incrementally maintained per-copy `[min_from, max_to]` span cache.
///
/// - Rotating one round-robin bucket touches only `1 / parts` of the heap
///   (zero full-heap `HashMap::retain` scans).
/// - Steady-state frames where slots keep identical `(copy_key, from, to)` or
///   only widen bounds reuse `spans` in `O(1)` without scanning 70k-83k slots.
/// - Any removal, copy switch, or endpoint shrink marks `spans_dirty = true`
///   and triggers a clean exact rebuild from `buckets` on demand.
struct HeapRanges<T> {
    parts: u32,
    buckets: Vec<SlotBucket<T>>,
    scratch_bucket: SlotBucket<T>,
    spans: crate::host::ByCopy<(T, u64, u64)>,
    spans_dirty: bool,
    total_views: u32,
}

impl<T: Clone> HeapRanges<T> {
    fn new(parts: u32) -> Self {
        let parts = parts.max(1);
        let mut buckets = Vec::with_capacity(parts as usize);
        for _ in 0..parts {
            buckets.push(Default::default());
        }
        Self {
            parts,
            buckets,
            scratch_bucket: Default::default(),
            spans: Default::default(),
            spans_dirty: false,
            total_views: 0,
        }
    }

    fn clear(&mut self) {
        for bucket in &mut self.buckets {
            bucket.clear();
        }
        self.scratch_bucket.clear();
        self.spans.clear();
        self.spans_dirty = false;
        self.total_views = 0;
    }

    /// Swaps bucket `part` out into `scratch_bucket` in `O(1)` so incoming
    /// results for `part` can be diffed against their prior values without
    /// discarding unchanged spans or reallocating the bucket map.
    fn begin_part(&mut self, part: u32) {
        debug_assert!(part < self.parts);
        self.scratch_bucket.clear();
        std::mem::swap(&mut self.buckets[part as usize], &mut self.scratch_bucket);
    }

    /// Applies an update for `slot` while rotating `part` (handles both slots
    /// belonging to `part` and `changed` slots from any other bucket, including
    /// duplicates present in both lists).
    fn apply_part_update(&mut self, part: u32, slot: u32, next: Option<(usize, T, u64, u64)>) {
        let b = (slot % self.parts) as usize;
        let prev = if b == part as usize {
            self.scratch_bucket
                .remove(&slot)
                .or_else(|| self.buckets[b].remove(&slot))
        } else {
            self.buckets[b].remove(&slot)
        };
        if prev.is_some() {
            self.total_views -= 1;
        }
        if let Some(entry) = next {
            self.total_views += 1;
            let (nk, nf, nt) = (entry.0, entry.2, entry.3);
            let copy_ref = entry.1.clone();
            self.buckets[b].insert(slot, entry);
            self.apply_span_diff(prev, Some((nk, copy_ref, nf, nt)));
        } else {
            self.apply_span_diff(prev, None);
        }
    }

    /// Retires any slots that were in bucket `part` on the previous round but
    /// were not reported at all in this pass.
    fn finish_part(&mut self) {
        if self.scratch_bucket.is_empty() {
            return;
        }
        let mut drained = std::mem::take(&mut self.scratch_bucket);
        for (_, prev) in drained.drain() {
            self.total_views -= 1;
            self.apply_span_diff(Some(prev), None);
        }
        self.scratch_bucket = drained;
    }

    /// Updates a single slot outside of a round-robin part rotation (`all` or
    /// `changed`-only pass).
    fn set(&mut self, slot: u32, next: Option<(usize, T, u64, u64)>) {
        let b = (slot % self.parts) as usize;
        let prev = self.buckets[b].remove(&slot);
        if prev.is_some() {
            self.total_views -= 1;
        }
        if let Some(entry) = next {
            self.total_views += 1;
            let (nk, nf, nt) = (entry.0, entry.2, entry.3);
            let copy_ref = entry.1.clone();
            self.buckets[b].insert(slot, entry);
            self.apply_span_diff(prev, Some((nk, copy_ref, nf, nt)));
        } else {
            self.apply_span_diff(prev, None);
        }
    }

    #[inline]
    fn apply_span_diff(
        &mut self,
        prev: Option<(usize, T, u64, u64)>,
        next: Option<(usize, T, u64, u64)>,
    ) {
        if self.spans_dirty {
            return;
        }
        match (prev, next) {
            (None, None) => {}
            (None, Some((nk, copy, nf, nt))) => {
                let span = self.spans.entry(nk).or_insert_with(|| (copy, nf, nt));
                span.1 = span.1.min(nf);
                span.2 = span.2.max(nt);
            }
            (Some((pk, _, pf, pt)), None) => {
                let strictly_interior = self
                    .spans
                    .get(&pk)
                    .is_some_and(|s| pf > s.1 && pt < s.2);
                if !strictly_interior {
                    self.spans_dirty = true;
                }
            }
            (Some((pk, _, pf, pt)), Some((nk, copy, nf, nt))) => {
                if pk == nk && pf == nf && pt == nt {
                    return;
                }
                if pk == nk {
                    if let Some(span) = self.spans.get_mut(&pk) {
                        let left_safe = nf <= span.1 || pf > span.1;
                        let right_safe = nt >= span.2 || pt < span.2;
                        if left_safe && right_safe {
                            span.1 = span.1.min(nf);
                            span.2 = span.2.max(nt);
                        } else {
                            self.spans_dirty = true;
                        }
                    } else {
                        self.spans_dirty = true;
                    }
                } else {
                    let old_interior = self
                        .spans
                        .get(&pk)
                        .is_some_and(|s| pf > s.1 && pt < s.2);
                    if old_interior {
                        let span = self.spans.entry(nk).or_insert_with(|| (copy, nf, nt));
                        span.1 = span.1.min(nf);
                        span.2 = span.2.max(nt);
                    } else {
                        self.spans_dirty = true;
                    }
                }
            }
        }
    }

    /// Returns the exact per-copy `[min_from, max_to]` span map, rebuilding
    /// from `buckets` only when a removal or endpoint shrink dirtied the cache.
    fn spans(&mut self) -> &crate::host::ByCopy<(T, u64, u64)> {
        if self.spans_dirty {
            self.spans.clear();
            for bucket in &self.buckets {
                for &(key, ref copy, from, to) in bucket.values() {
                    let span = self.spans.entry(key).or_insert_with(|| (copy.clone(), from, to));
                    span.1 = span.1.min(from);
                    span.2 = span.2.max(to);
                }
            }
            self.spans_dirty = false;
        }
        &self.spans
    }

    #[cfg(test)]
    fn view_count(&self) -> u32 {
        self.total_views
    }

    #[cfg(test)]
    fn contains_slot(&self, slot: u32) -> bool {
        self.buckets[(slot % self.parts) as usize].contains_key(&slot)
    }

    #[cfg(test)]
    fn ranges(&self) -> impl Iterator<Item = &(usize, T, u64, u64)> {
        self.buckets.iter().flat_map(|b| b.values())
    }
}

/// Descriptor-derived references belong to the heap that produced them.
pub(crate) struct BufferSweep {
    passes: u64,
    ranges: HeapRanges<Arc<crate::shadow::Shadow>>,
    // Last refresh frame and covered interval for throttled, unwatched copies.
    unwatched: HashMap<u64, (u64, u64, u64)>,
}

impl Default for BufferSweep {
    fn default() -> Self {
        Self {
            passes: 0,
            ranges: HeapRanges::new(heap_round() as u32),
            unwatched: Default::default(),
        }
    }
}

/// The pass over the buffer views of `heap` that shaders pick by index
/// (`State::heap_buffers`): their host slots are made, and the host copies
/// they show are to be refreshed.
pub(super) fn heap_buffer_pass(
    heap: &crate::descriptor::Heap,
    host: &crate::descriptor::host::HostHeap,
    frame: u64,
) -> Vec<crate::host::aside::Refresh> {
    let started = std::time::Instant::now();
    // Per host heap: the host copy and range each slot's buffer view
    // reads, kept from pass to pass. Only the slots written since the
    // last pass are looked at again (83,000 slots a pass otherwise, 0.1 s
    // at best); all of them once per `heap_round()` passes, because a view
    // of a released resource goes stale without a write, and a slot written
    // before its memory had a host copy is only made then.
    let mut kept = host.buffer_sweep.lock().unwrap_or_else(|e| e.into_inner());
    let BufferSweep { passes, ranges, unwatched } = &mut *kept;
    let changed = host.buffer_changes();
    let round = u64::from(ranges.parts);
    let all = *passes == 0 || (*passes % round == 0 && !heap_spread());
    let spread_part = if !all && heap_spread() {
        Some((*passes % round) as u32)
    } else {
        None
    };
    let slots = if all {
        ranges.clear();
        host.buffer_slots()
    } else if let Some(part) = spread_part {
        // The written ones, and this pass's part of the others.
        let mut slots = host.buffer_slots_of(part, ranges.parts);
        slots.extend(changed);
        slots
    } else {
        changed
    };
    *passes += 1;
    // Whether the device was there before the pass: a view that removes
    // it is named below.
    static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let alive = !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
    let mut unordered = Vec::new();
    /// The title's heap, for the threads that look.
    struct Shared<'a>(&'a crate::descriptor::Heap);
    // SAFETY: a heap is free-threaded (its methods are called by any thread of
    // the title's), and it lives until all of them have looked.
    unsafe impl Sync for Shared<'_> {}
    impl Shared<'_> {
        fn handle(&self, index: u32) -> Option<u64> {
            self.0.handle(index)
        }
    }
    let heap = Shared(heap);
    // What a slot of the title's shows: its copy and range, and whether it is
    // an unordered view.
    let look = |index: u32| {
        // A draw's table's: the draw brings what it reads up to date.
        if host.copied_tabled(index, frame) {
            return None;
        }
        let view = host.mirror(index, heap.handle(index)?, true)?;
        // The copy the slot shows (`buffer_copy`), not the one the
        // view's range alone would find.
        let (shadow, address, len) = crate::descriptor::host::buffer_copy(&view)?;
        #[cfg(feature = "diagnostics")]
        if host.shows(index, &shadow.buffer) == Some(false) {
            HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
        }
        let written = crate::picked::on() && view_kind(&view) == Some(ResourceType::Uav);
        Some(((shadow, address, address + len), written))
    };
    // Some slots at a time, on several threads.
    const AT_A_TIME: usize = 256;
    let parts: Vec<&[u32]> = slots.chunks(AT_A_TIME).collect();
    let found: Vec<OnceLock<Vec<_>>> = parts.iter().map(|_| Default::default()).collect();
    crate::land::each_view(false, parts.len(), &|n| {
        let looked: Vec<_> = parts[n].iter().map(|&index| (index, look(index))).collect();
        // (After each piece while the device lives: a cheap query.)
        if alive
            && let Some(why) = crate::descriptor::host::device_removed()
            && !GONE.swap(true, Ordering::Relaxed)
        {
            let last: Vec<String> = parts[n]
                .iter()
                .filter_map(|&i| crate::descriptor::view(heap.handle(i)?).map(|v| format!("{i}: {v:?}")))
                .map(|s| s.chars().take(200).collect())
                .collect();
            tracing::error!(why, "the host device went while buffer views of the heap were made; perhaps one of: {last:#?}");
            crate::host::log_removal_context();
        }
        let _ = found[n].set(looked);
    });
    if let Some(part) = spread_part {
        ranges.begin_part(part);
        for (index, shows) in found.into_iter().filter_map(OnceLock::into_inner).flatten() {
            let range = shows.map(|(range, written)| {
                if written {
                    unordered.push(range.clone());
                }
                let key = Arc::as_ptr(&range.0) as usize;
                (key, range.0, range.1, range.2)
            });
            ranges.apply_part_update(part, index, range);
        }
        ranges.finish_part();
    } else {
        for (index, shows) in found.into_iter().filter_map(OnceLock::into_inner).flatten() {
            let range = shows.map(|(range, written)| {
                if written {
                    unordered.push(range.clone());
                }
                let key = Arc::as_ptr(&range.0) as usize;
                (key, range.0, range.1, range.2)
            });
            ranges.set(index, range);
        }
    }
    if crate::picked::on() {
        crate::picked::shown(unordered, all);
    }
    #[cfg(feature = "diagnostics")]
    let looked = std::time::Instant::now();
    // Per host copy, the span its picked views cover (incrementally maintained;
    // rebuilt from buckets only when a slot was removed or shrank an endpoint).
    let views = ranges.total_views;
    let spans = ranges.spans();
    // Memory that is not write-watched is copied whole by every refresh.
    // It was once refreshed only every 120 frames (unmapped pages read
    // one by one cost 14 GB a frame in run 11, before they were
    // remembered): streamed geometry then drew from stale buffers, and
    // the garbage ended runs (the card stopped answering 14-90 frames
    // into the opening cutscene; with every frame it ran on).
    static EVERY: OnceLock<u64> = OnceLock::new();
    let every = *EVERY.get_or_init(|| {
        std::env::var("VICTORY_UNWATCHED_FRAMES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1)
    });
    let mut refreshes = Vec::with_capacity(spans.len());
    if every > 1 {
        let mut next_unwatched = HashMap::new();
        for (shadow, from, to) in spans.values() {
            if shadow.unwatched() {
                let id = shadow.id();
                if let Some(&(last, low, high)) = unwatched.get(&id)
                    && frame >= last
                    && frame - last < every
                    && low <= *from
                    && *to <= high
                {
                    next_unwatched.insert(id, (last, low, high));
                    continue;
                }
                next_unwatched.insert(id, (frame, *from, *to));
            }
            refreshes.push((shadow.clone(), *from, (*to).min(*from + shadow.left(*from))));
        }
        *unwatched = next_unwatched;
    } else {
        for (shadow, from, to) in spans.values() {
            refreshes.push((shadow.clone(), *from, (*to).min(*from + shadow.left(*from))));
        }
    }
    let copies = spans.len();
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    // The first pass and every growth of the set by half.
    let seen = LOGGED.load(Ordering::Relaxed);
    let should_log = u64::from(views) > seen + seen / 2;
    let bytes: u64 = if should_log {
        spans.values().map(|s| s.2 - s.1).sum()
    } else {
        0
    };
    drop(kept);
    #[cfg(feature = "diagnostics")]
    let refreshed = std::time::Instant::now();
    crate::watch::look_at_holes();
    #[cfg(feature = "diagnostics")]
    for (sum, time) in HEAP_SPLIT.iter().zip([looked - started, refreshed - looked]) {
        sum.fetch_add(time.as_nanos() as u64, Ordering::Relaxed);
    }
    if should_log {
        LOGGED.store(u64::from(views), Ordering::Relaxed);
        tracing::info!(
            slots = slots.len(),
            views,
            copies,
            mb = bytes >> 20,
            ms = started.elapsed().as_millis(),
            "buffer views of the heap made ready for shaders that pick them by index"
        );
    }
    refreshes
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_spans(ranges: &HeapRanges<usize>) -> HashMap<usize, (u64, u64)> {
        let mut out: HashMap<usize, (u64, u64)> = HashMap::new();
        for &(key, _, from, to) in ranges.ranges() {
            let e = out.entry(key).or_insert((from, to));
            e.0 = e.0.min(from);
            e.1 = e.1.max(to);
        }
        out
    }

    /// Round by round every slot is looked at again once, whatever was
    /// written between, and what a slot holds is what was found last.
    #[test]
    fn every_slot_is_looked_at_again_in_a_round() {
        const SLOTS: u32 = 1000;
        const PARTS: u32 = 32;
        let mut ranges = HeapRanges::new(PARTS);
        ranges.set(7, None);
        assert_eq!(ranges.view_count(), 0);
        for slot in (0..SLOTS).step_by(3) {
            ranges.set(slot, Some((1, 1usize, 0, 1)));
        }
        for pass in 1..=u64::from(PARTS) {
            let part = (pass % u64::from(PARTS)) as u32;
            ranges.begin_part(part);
            for slot in (0..SLOTS).step_by(3).filter(|slot| slot % PARTS == part) {
                assert!(!ranges.contains_slot(slot), "slot {slot} not rotated out");
                ranges.apply_part_update(part, slot, Some((1, 1usize, pass, pass + 1)));
            }
            ranges.finish_part();
            assert_eq!(ranges.view_count(), SLOTS.div_ceil(3));
        }
        assert!(ranges.ranges().all(|r| r.2 != 0), "a slot not looked at in a round");
        ranges.set(3, None);
        assert_eq!(ranges.view_count(), SLOTS.div_ceil(3) - 1);
    }

    #[test]
    fn incremental_spans_stay_clean_on_steady_state_and_match_oracle_on_all_mutations() {
        const PARTS: u32 = 16;
        let mut ranges = HeapRanges::new(PARTS);
        // Populate 400 slots across 20 copies.
        for slot in 0..400u32 {
            let copy = (slot as usize) % 20 + 1;
            let base = u64::from(slot) * 64;
            ranges.set(slot, Some((copy, copy, base, base + 128)));
        }
        assert!(!ranges.spans_dirty, "pure additions must never dirty spans");
        let initial: HashMap<usize, (u64, u64)> = ranges
            .spans()
            .iter()
            .map(|(&k, &(_, f, t))| (k, (f, t)))
            .collect();
        assert_eq!(initial, brute_spans(&ranges));

        // Steady-state round-robin pass with identical values + duplicate slot
        // from `changed`: must stay clean (zero full rebuilds!).
        for part in 0..PARTS {
            ranges.begin_part(part);
            for slot in (0..400u32).filter(|s| s % PARTS == part) {
                let copy = (slot as usize) % 20 + 1;
                let base = u64::from(slot) * 64;
                ranges.apply_part_update(part, slot, Some((copy, copy, base, base + 128)));
            }
            // Simulate duplicate slot appearing in both `buffer_slots_of` and `changed`.
            let dup = part;
            let copy = (dup as usize) % 20 + 1;
            let base = u64::from(dup) * 64;
            ranges.apply_part_update(part, dup, Some((copy, copy, base, base + 128)));
            ranges.finish_part();
            assert!(!ranges.spans_dirty, "steady-state rotation must not dirty spans");
        }
        assert_eq!(ranges.view_count(), 400);

        // Removing a strictly interior slot (neither min nor max of its copy)
        // must keep `spans_dirty == false` and still match the oracle!
        // Copy 1 has slots 0, 20, 40, ..., 380; slot 100 is strictly interior.
        ranges.set(100, None);
        assert!(!ranges.spans_dirty, "interior removal must not dirty spans");
        let after_interior: HashMap<usize, (u64, u64)> = ranges
            .spans()
            .iter()
            .map(|(&k, &(_, f, t))| (k, (f, t)))
            .collect();
        assert_eq!(after_interior, brute_spans(&ranges));

        // Removing an endpoint slot (slot 0 = min of copy 1) MUST dirty & rebuild cleanly.
        ranges.set(0, None);
        assert!(ranges.spans_dirty, "endpoint removal must trigger exact rebuild");
        let after_endpoint: HashMap<usize, (u64, u64)> = ranges
            .spans()
            .iter()
            .map(|(&k, &(_, f, t))| (k, (f, t)))
            .collect();
        assert_eq!(after_endpoint, brute_spans(&ranges));
        assert!(!ranges.spans_dirty);

        // Missing slot during `finish_part` (disappeared without `changed`) must retire cleanly.
        ranges.begin_part(1);
        for slot in (0..400u32).filter(|s| s % PARTS == 1 && *s != 1) {
            let copy = (slot as usize) % 20 + 1;
            let base = u64::from(slot) * 64;
            ranges.apply_part_update(1, slot, Some((copy, copy, base, base + 128)));
        }
        ranges.finish_part();
        let after_missing: HashMap<usize, (u64, u64)> = ranges
            .spans()
            .iter()
            .map(|(&k, &(_, f, t))| (k, (f, t)))
            .collect();
        assert_eq!(after_missing, brute_spans(&ranges));
        assert_eq!(ranges.view_count(), 397);
    }
}
