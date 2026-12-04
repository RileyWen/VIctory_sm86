use super::*;

/// Phase D X-ray: nanoseconds & counts inside `State::tables()`.
/// `[0]=direct_entry, [1]=hash_read, [2]=fresh_hit, [3]=miss_loop, [4]=flush_batch, [5]=cbv_slots(cnt)/listed_slots(ns)`.
pub(crate) static TABLES_SPLIT_NS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
pub(crate) static TABLES_SPLIT_CNT: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Fine-grained X-ray inside `State::tables()` `miss_loop` (`VICTORY_XRAY_THIN=1` only):
/// `[0]=cbv_slot, [1]=make_listed_into, [2]=readable_buf, [3]=readable_tex, [4]=note_misc, [5]=uav_miss_tables(cnt)/uav_fresh_tables(ns)`.
pub(crate) static MISS_LOOP_SPLIT_NS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
pub(crate) static MISS_LOOP_SPLIT_CNT: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Fine-grained X-ray inside `table_entry_in_heap()` (`VICTORY_XRAY_THIN=1` only):
/// `[0]=ready_hit, [1]=cbv, [2]=l1_hit, [3]=mirror_buf_srv, [4]=mirror_tex_srv, [5]=mirror_uav, [6]=mirror_other, [7]=mirror_none`.
pub(crate) static DIRECT_SPLIT_NS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
pub(crate) static DIRECT_SPLIT_CNT: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
/// Why non-`ready_hit` direct entries fell through (`VICTORY_XRAY_THIN=1` only):
/// `[0]=non_dedup, [1]=quick_miss, [2]=ready_miss, [3]=mirror_quick_hit`.
pub(crate) static DIRECT_MISS_WHY: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Snapshot fallback logical slot buckets (`last_idx >= host.count()`):
/// `[0]=<960k (shrink-DYNAMIC candidate), [1]=960k..1M, [2]=>=1M (past NV cap), [3]=max_idx`.
static OVERFLOW_SLOTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(crate) fn overflow_slots_line(frames: f64) {
    let b0 = OVERFLOW_SLOTS[0].swap(0, Ordering::Relaxed) as f64 / frames;
    let b1 = OVERFLOW_SLOTS[1].swap(0, Ordering::Relaxed) as f64 / frames;
    let b2 = OVERFLOW_SLOTS[2].swap(0, Ordering::Relaxed) as f64 / frames;
    let max_idx = OVERFLOW_SLOTS[3].swap(0, Ordering::Relaxed);
    let (dyn_peak, dyn_cap, dyn_pressure) = crate::descriptor::host::dynamic_usage_snapshot();
    if b0 + b1 + b2 > 0.0 || dyn_peak > 0 {
        tracing::info!(
            "table snapshot overflow slots per frame: <960k={b0:.0}, 960k..1M={b1:.0}, >=1M={b2:.0} (max_idx={max_idx}); dyn_peak={dyn_peak}/{dyn_cap} (pressure={dyn_pressure})"
        );
    }
    if victory_shader::emit::virtual_cbv() {
        let s = &crate::descriptor::host::VCBV_STATS;
        let dw = s[0].swap(0, Ordering::Relaxed) as f64 / frames;
        let ds = s[1].swap(0, Ordering::Relaxed) as f64 / frames;
        let mw = s[2].swap(0, Ordering::Relaxed) as f64 / frames;
        let ms = s[3].swap(0, Ordering::Relaxed) as f64 / frames;
        let made = s[4].load(Ordering::Relaxed);
        let recl = s[5].load(Ordering::Relaxed);
        if dw + ds + mw + ms > 0.0 || made > 0 {
            tracing::info!(
                "virtual CBV per frame (VICTORY_VIRTUAL_CBV=1): direct={dw:.0} (scratch={ds:.0}), miss={mw:.0} (scratch={ms:.0}); vbuf_srvs_total={made} (reclaimed={recl})"
            );
        }
    }
    if victory_shader::emit::virtual_buf_srv() {
        let b = &crate::descriptor::host::VBUF_SRV_STATS;
        let dv = b[0].swap(0, Ordering::Relaxed) as f64 / frames;
        let dn = b[1].swap(0, Ordering::Relaxed) as f64 / frames;
        let mv = b[2].swap(0, Ordering::Relaxed) as f64 / frames;
        let ta = b[3].swap(0, Ordering::Relaxed) as f64 / frames;
        if dv + dn + mv + ta > 0.0 {
            tracing::info!(
                "virtual Buffer SRV per frame (VICTORY_VIRTUAL_BUF_SRV=1): direct={dv:.0} (null={dn:.0}), miss={mv:.0}, typed_also={ta:.0}"
            );
        }
    }
}

/// Shader interface metadata shared by every pipeline variant and draw.
pub(crate) struct TablePlan {
    groups: Vec<TableGroup>,
    // Direct entries can interleave slots. Preserve their declaration order
    // when recording resource reads, writes, and transitions.
    direct: Vec<(usize, usize)>,
}

struct TableGroup {
    slot: u8,
    has_cbv: bool,
    has_uav: bool,
    max_dword: u32,
    entries: Vec<UsedResource>,
    indexed: Vec<RootIndexedView>,
    // Descriptor number -> first declaration, matching the bind-time search.
    by_descriptor: Vec<(u32, usize)>,
}

impl TablePlan {
    pub(crate) fn new(used: &[UsedResource], indexed: &[RootIndexedView]) -> Self {
        let mut slots: Vec<_> = used
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let mut groups: Vec<_> = slots
            .iter()
            .map(|&slot| TableGroup {
                slot,
                has_cbv: false,
                has_uav: false,
                max_dword: 0,
                entries: Vec::new(),
                by_descriptor: Vec::new(),
                indexed: indexed.iter().filter(|v| v.table_slot == slot).copied().collect(),
            })
            .collect();
        let mut direct = Vec::new();
        for &u in used.iter().filter(|u| u.root == RootType::Table) {
            let i = slots
                .binary_search(&u.slot)
                .expect("table slot collected from these declarations");
            let group = &mut groups[i];
            group.has_cbv |= u.kind == ResourceType::Cbv;
            group.has_uav |= u.kind == ResourceType::Uav;
            group.max_dword = group.max_dword.max(u.table_offset_dwords);
            direct.push((i, group.entries.len()));
            group
                .by_descriptor
                .push((u.table_offset_dwords / 8, group.entries.len()));
            group.entries.push(u);
        }
        for group in &mut groups {
            group.by_descriptor.sort_unstable();
            group.by_descriptor.dedup_by_key(|item| item.0);
        }
        Self { groups, direct }
    }
}

impl TableGroup {
    fn entry(&self, descriptor: u32) -> Option<&UsedResource> {
        let i = self
            .by_descriptor
            .binary_search_by_key(&descriptor, |item| item.0)
            .ok()?;
        Some(&self.entries[self.by_descriptor[i].1])
    }

    fn needs_snapshot(&self, heap: &crate::descriptor::Heap, host_count: u32, table: u64) -> bool {
        let index_at = |dword: u32| {
            table
                .checked_add(u64::from(dword) * 4)
                .and_then(|end| heap.index(end))
        };
        match index_at(self.max_dword) {
            Some(i) => i >= host_count,
            None => self
                .entries
                .iter()
                .any(|u| index_at(u.table_offset_dwords).is_some_and(|i| i >= host_count)),
        }
    }
}

/// A root argument as the title set it.
impl State {
    /// The descriptors a shader reads through tables. Tables holding a
    /// constant buffer are made afresh for the draw in dynamic slots, with
    /// the constant data copied to upload memory when the list is
    /// submitted: the host wants constant buffers 256-byte aligned, the
    /// console only 16. Returns those tables' new byte offsets by root
    /// parameter; the other tables' slots are made from the title's.
    ///
    /// Within a list, the same table holding the same descriptors is made
    /// once: its constant data is copied at submission either way, and the
    /// big tables the world binds would otherwise take hundreds of slots per
    /// draw, wrapping the dynamic slots onto lists not yet submitted.
    pub(crate) fn tables(
        &mut self,
        list: &HostList,
        plan: &TablePlan,
        compute: bool,
    ) -> Few<(u8, u32), 16> {
        let xray = crate::list::thin::xray_thin();
        let raw_cbv = victory_shader::emit::table_cbv_raw();
        let virtual_cbv = victory_shader::emit::virtual_cbv();
        let virtual_buf_srv = victory_shader::emit::virtual_buf_srv();
        let refresh_epoch = list.refresh_epoch();
        let mut local_ns = [0u64; 6];
        let mut local_cnt = [0u64; 6];
        let mut miss_ns = [0u64; 6];
        let mut miss_cnt = [0u64; 6];
        // Wave 5A: accumulate hot virtual CBV/SRV table counters on stack and
        // flush once per `State::tables` call (eliminates 26.6k–45k/frame
        // cross-core shared atomic RMWs across the 3 translation threads).
        let (mut vcbv_direct_cnt, mut vcbv_scratch_cnt, mut vbuf_srv_cnt, mut vbuf_typed_cnt) =
            (0u64, 0u64, 0u64, 0u64);
        let mut fresh = [0u64; 4];
        let selected_slot = |mask: &[u64; 4], slot: u8| mask[usize::from(slot / 64)] & (1u64 << (slot % 64)) != 0;
        // Resolve each group's `(table, heap, host)` once for all three passes
        // (snapshot check, direct entries, and snapshot emission).
        let mut resolved: Few<
            Option<(
                u64,
                &'static crate::descriptor::Heap,
                &'static crate::descriptor::host::HostHeap,
            )>,
            16,
        > = Few::default();
        for group in &plan.groups {
            let slot = group.slot;
            let bound = match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::Table(table)) => self
                    .heap_of(table)
                    .and_then(|heap| heap.host().map(|host| (table, heap, host))),
                _ => None,
            };
            let needs_snapshot = (group.has_cbv && !raw_cbv)
                || bound.is_some_and(|(table, heap, host)| {
                    group.needs_snapshot(heap, host.count(), table)
                        || (!group.indexed.is_empty()
                            && group.indexed.iter().any(|index| {
                                let constant = self.user_value(
                                    compute,
                                    index.constant_slot,
                                    RootType::Constants,
                                    index.constant_dword,
                                );
                                let k = index.byte_offset.wrapping_add(constant << index.shift) / 32;
                                table
                                    .checked_add(u64::from(k) * 32)
                                    .and_then(|h| heap.index(h))
                                    .is_some_and(|i| i >= host.count())
                            }))
                });
            if needs_snapshot {
                fresh[usize::from(slot / 64)] |= 1u64 << (slot % 64);
            }
            resolved.push(bound);
        }
        if !plan.direct.is_empty() {
            let t0 = xray.then(std::time::Instant::now);
            let mut direct_ran = 0u64;
            let mut direct_ctx = DirectBatchCtx::new(list, raw_cbv, virtual_cbv, virtual_buf_srv, xray);
            for &(g, e) in &plan.direct {
                let group = &plan.groups[g];
                if !selected_slot(&fresh, group.slot) {
                    if let Some((table, heap, host)) = resolved.get(g).copied().flatten() {
                        let u = &group.entries[e];
                        if let Some(handle) = table.checked_add(u64::from(u.table_offset_dwords) * 4) {
                            self.table_entry_in_heap(list, heap, host, handle, Some(u.kind), &mut direct_ctx);
                        }
                    }
                    direct_ran += 1;
                }
            }
            for (g, group) in plan.groups.iter().enumerate() {
                if !group.indexed.is_empty() && !selected_slot(&fresh, group.slot) {
                    let Some((table, heap, host)) = resolved.get(g).copied().flatten() else {
                        continue;
                    };
                    for index in &group.indexed {
                        let constant = self.user_value(
                            compute,
                            index.constant_slot,
                            RootType::Constants,
                            index.constant_dword,
                        );
                        let k = index.byte_offset.wrapping_add(constant << index.shift) / 32;
                        if group.entry(k).is_none() {
                            if let Some(handle) = table.checked_add(u64::from(k) * 32) {
                                self.table_entry_in_heap(list, heap, host, handle, None, &mut direct_ctx);
                            }
                            direct_ran += 1;
                        }
                    }
                }
            }
            if let Some(t0) = t0
                && direct_ran > 0
            {
                local_ns[0] += t0.elapsed().as_nanos() as u64;
                local_cnt[0] += direct_ran;
                for i in 0..8 {
                    if direct_ctx.xray_cnt[i] > 0 {
                        DIRECT_SPLIT_NS[i].fetch_add(direct_ctx.xray_ns[i], Ordering::Relaxed);
                        DIRECT_SPLIT_CNT[i].fetch_add(direct_ctx.xray_cnt[i], Ordering::Relaxed);
                    }
                }
                for i in 0..4 {
                    if direct_ctx.xray_why[i] > 0 {
                        DIRECT_MISS_WHY[i].fetch_add(direct_ctx.xray_why[i], Ordering::Relaxed);
                    }
                }
            }
        }
        let mut made = Few::default();
        let mut active_batch: Option<(
            &'static crate::descriptor::host::HostHeap,
            crate::descriptor::host::TableBatch,
        )> = None;
        for (g, group) in plan.groups.iter().enumerate() {
            let slot = group.slot;
            if !selected_slot(&fresh, slot) {
                continue;
            }
            let Some((table, heap, host)) = resolved.get(g).copied().flatten() else {
                continue;
            };
            let entries = &group.entries;
            if heap.samplers() || (table - heap.start) % 32 != 0 {
                continue;
            }
            thread_local! {
                static SELECTED_SCRATCH: std::cell::Cell<Vec<u32>> = const { std::cell::Cell::new(Vec::new()) };
            }
            let mut selected = SELECTED_SCRATCH.take();
            selected.clear();
            if !group.indexed.is_empty() {
                selected.extend(group.indexed.iter().map(|index| {
                    let constant = self.user_value(
                        compute,
                        index.constant_slot,
                        RootType::Constants,
                        index.constant_dword,
                    );
                    // The shader adds i32 byte offsets and shifts by 5.
                    index.byte_offset.wrapping_add(constant << index.shift) / 32
                }));
                selected.sort_unstable();
                selected.dedup();
            }
            let n = (group.max_dword / 8).max(selected.last().copied().unwrap_or(0)) + 1;
            let last = table.checked_add(u64::from(n - 1) * 32);
            let Some(last_idx) = last.and_then(|handle| heap.index(handle)) else {
                SELECTED_SCRATCH.set(selected);
                once!(slot, n, "fresh descriptor table exceeds the available span");
                continue;
            };
            if n > host.dynamic_capacity() {
                SELECTED_SCRATCH.set(selected);
                once!(slot, n, "fresh descriptor table exceeds the available span");
                continue;
            }
            if last_idx >= host.count() {
                let bucket = if last_idx < 960_000 {
                    0
                } else if last_idx < 1_000_000 {
                    1
                } else {
                    2
                };
                OVERFLOW_SLOTS[bucket].fetch_add(1, Ordering::Relaxed);
                OVERFLOW_SLOTS[3].fetch_max(u64::from(last_idx), Ordering::Relaxed);
            }
            // The table and what its entries hold (record words).
            // Cache the `[u32; 3]` records once in a thread-local buffer so
            // the descriptor copy loop below does not re-read title memory.
            thread_local! {
                static WORDS_SCRATCH: std::cell::Cell<Vec<[u32; 3]>> = const { std::cell::Cell::new(Vec::new()) };
            }
            let mut words_buf = WORDS_SCRATCH.take();
            words_buf.clear();
            words_buf.reserve(n as usize);
            let t_hash = xray.then(std::time::Instant::now);
            let key = {
                let mut h = RecordHash::default();
                for k in 0..n {
                    let at = table + u64::from(k) * 32;
                    // SAFETY: a descriptor slot in title memory.
                    let w = unsafe { (at as *const [u32; 3]).read_unaligned() };
                    words_buf.push(w);
                    h.add(w);
                }
                (table, n, h.0)
            };
            if let Some(t_hash) = t_hash {
                local_ns[1] += t_hash.elapsed().as_nanos() as u64;
                local_cnt[1] += 1;
            }
            // Who reads of it, and as what, as far as [`readable`] goes by it.
            let reader = (std::ptr::from_ref(plan) as usize, plan.direct.len(), STORES.get(), TESTED_DEPTH.get().0);
            let current_gens = view_validity_token();
            if self
                .fresh_tables
                .get(&key)
                .is_some_and(|known| known.gens != current_gens)
            {
                self.fresh_tables.remove(&key);
            }
            if let Some(known) = self.fresh_tables.get_mut(&key) {
                let t_hit = xray.then(std::time::Instant::now);
                let first = known.first;
                // This reader had it brought up to date, and nothing in the
                // list changed since: nothing to do again. Read-only buffer/CBV
                // tables remain valid across `list.epoch()` bumps until
                // `list.refresh_epoch()` advances.
                let once = ready_once() && selected.is_empty() && !group.has_uav;
                let ready_depth = if once && known.epoch == list.tex_srv_epoch() {
                    known.find_ready(|(r, _)| *r == reader)
                } else if once
                    && known.readonly_buf_only
                    && known.refresh_epoch == refresh_epoch
                {
                    known.find_ready(|(r, _)| r.0 == reader.0 && r.1 == reader.1)
                } else {
                    None
                };
                if let Some(depth) = ready_depth {
                    if depth {
                        TESTED_DEPTH.set((reader.3, true));
                    }
                    WORDS_SCRATCH.set(words_buf);
                    SELECTED_SCRATCH.set(selected);
                    made.push((slot, first * 32));
                    if let Some(t_hit) = t_hit {
                        local_ns[2] += t_hit.elapsed().as_nanos() as u64;
                        local_cnt[2] += 1;
                    }
                    continue;
                }
                if xray && group.has_uav {
                    miss_ns[5] += 1;
                }
                let depth_before = TESTED_DEPTH.get();
                TESTED_DEPTH.set((depth_before.0, false));
                let arena_start = known.slots_start as usize;
                let arena_end = arena_start + known.slots_len as usize;
                let known_slots = &mut self.fresh_slots_arena[arena_start..arena_end];
                for u in entries.iter().filter(|u| raw_cbv || u.kind != ResourceType::Cbv) {
                    let k = (u.table_offset_dwords / 8) as usize;
                    if let Some(Some((_, info))) = known_slots.get(k) {
                        readable_fast_cached(list, u.kind, info, &mut self.buf_refreshed, refresh_epoch);
                    } else if let Some(view) = words_buf
                        .get(k)
                        .copied()
                        .and_then(crate::descriptor::view_from_words)
                    {
                        let info = crate::descriptor::host::ReadableInfo::resolve(&view);
                        readable_fast_cached(list, u.kind, &info, &mut self.buf_refreshed, refresh_epoch);
                        if let Some(slot_cache) = known_slots.get_mut(k) {
                            *slot_cache = Some((view_kind(&view), info));
                        }
                    }
                }
                for &k in &selected {
                    if group.entry(k).is_some() {
                        continue;
                    }
                    let ki = k as usize;
                    if let Some(Some((kind, info))) = known_slots.get(ki) {
                        if let Some(kind) = *kind {
                            readable_fast_cached(list, kind, info, &mut self.buf_refreshed, refresh_epoch);
                        }
                    } else if let Some(view) = words_buf
                        .get(ki)
                        .copied()
                        .and_then(crate::descriptor::view_from_words)
                    {
                        let kind = view_kind(&view);
                        let info = crate::descriptor::host::ReadableInfo::resolve(&view);
                        if let Some(kind) = kind {
                            readable_fast_cached(list, kind, &info, &mut self.buf_refreshed, refresh_epoch);
                        }
                        if let Some(slot_cache) = known_slots.get_mut(ki) {
                            *slot_cache = Some((kind, info));
                        }
                    }
                }
                let depth = TESTED_DEPTH.get().1;
                TESTED_DEPTH.set((depth_before.0, depth_before.1 || depth));
                if once {
                    // (The tex_srv_epoch as it is now: what this changed itself it
                    // need not do again.)
                    let epoch = list.tex_srv_epoch();
                    let stale = if known.readonly_buf_only {
                        known.refresh_epoch != refresh_epoch
                    } else {
                        known.epoch != epoch
                    };
                    if stale {
                        known.clear_ready();
                    }
                    known.epoch = epoch;
                    known.refresh_epoch = refresh_epoch;
                    known.push_ready((reader, depth));
                }
                WORDS_SCRATCH.set(words_buf);
                SELECTED_SCRATCH.set(selected);
                made.push((slot, first * 32));
                if let Some(t_hit) = t_hit {
                    local_ns[2] += t_hit.elapsed().as_nanos() as u64;
                    local_cnt[2] += 1;
                }
                continue;
            }
            let Some(first) = host.dynamic_or_recover(n) else {
                // No room: the draw must not run with the title's own
                // offsets (slots never made for it); `bind` drops it.
                WORDS_SCRATCH.set(words_buf);
                SELECTED_SCRATCH.set(selected);
                made.push((slot, u32::MAX));
                continue;
            };
            let slots_start = self.fresh_slots_arena.len();
            self.fresh_slots_arena
                .resize_with(slots_start + n as usize, || None);
            self.dynamic
                .push((std::ptr::from_ref(heap) as usize, host.id(), first, n));
            // The title's own slots of this table: what the draw reads of
            // them it brings up to date here, in the dynamic slots.
            let title_first = heap.index(table).filter(|first| first + n <= host.count());
            // They are such a table's, whatever they hold. (Of a big one,
            // which may lie over slots shaders pick by index, only the ones
            // the shader names.)
            if let Some(title) = title_first {
                if n <= 64 {
                    host.slots_tabled_batch(title, n);
                } else {
                    for k in (0..n).filter(|&k| group.entry(k).is_some()) {
                        host.slot_tabled(title + k);
                    }
                }
            }
            let t_miss = xray.then(std::time::Instant::now);
            let list_views = crate::descriptor::host::list_view_mode()
                != crate::descriptor::host::ListViewMode::Off;
            if self.recording == 0 {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                self.recording = NEXT.fetch_add(1, Ordering::Relaxed);
            }
            let recording = self.recording;
            // Reuse one `TableBatch` across all overflow groups of this draw
            // sharing the same `HostHeap` so `CopyDescriptors` and `RETIRED`
            // locking happen once per draw instead of once per table group.
            if let Some((prev_host, prev_batch)) = active_batch.as_mut()
                && !std::ptr::eq(*prev_host, host)
            {
                let t_fl = xray.then(std::time::Instant::now);
                prev_host.flush_table_batch(prev_batch);
                if let Some(t_fl) = t_fl {
                    local_ns[4] += t_fl.elapsed().as_nanos() as u64;
                    local_cnt[4] += 1;
                }
                *prev_host = host;
            }
            let batch = &mut active_batch
                .get_or_insert_with(|| (host, crate::descriptor::host::TableBatch::take()))
                .1;
            let mut tex_srv_epoch = list.tex_srv_epoch();
            let heap_ptr = std::ptr::from_ref(heap) as usize;
            thread_local! {
                static CBV_DEFERS: std::cell::Cell<Vec<(usize, usize, usize, (usize, u32))>> =
                    const { std::cell::Cell::new(Vec::new()) };
            }
            let mut cbv_defers = CBV_DEFERS.take();
            cbv_defers.clear();
            let (mut cbv_cnt, mut listed_cnt) = (0u64, 0u64);
            let mut has_texture = false;
            let mut any_staging_deferred = false;
            let depth_before = TESTED_DEPTH.get();
            TESTED_DEPTH.set((depth_before.0, false));
            let _ = crate::residency::take_staging_deferred();
            if xray && group.has_uav {
                miss_cnt[5] += 1;
            }
            let (vbuf_bgen, vbuf_fgen) = if virtual_buf_srv {
                (
                    crate::shadow::buffer_views_gen(),
                    crate::descriptor::views_forgot_gen(),
                )
            } else {
                (0, 0)
            };
            // The whole range: a shader may index past the entries its
            // used-resource list names (descriptor arrays).
            for k in 0..n {
                let index = first + k;
                let cached_words = words_buf[k as usize];
                // Phase D Cut #1 + Stage 3 Raw-CBV O(1) fast-path BEFORE `make_listed_into`:
                // Ephemeral per-frame ring-buffer CBVs must NEVER enter `ThreadViewL1`
                // or `SharedViewPool` (where they cause write-lock misses and evict real
                // SRVs/textures). Under `VICTORY_TABLE_CBV_RAW=1`, resolve `Shadow` in O(1)
                // via TLS `FOUND_RANGES` and write a Raw SRV directly into the dynamic slot
                // with zero staging, zero scratch copy, and zero `cbv_defers`; fall back to
                // 256B-aligned scratch only for unbacked or non-16B-aligned CBVs.
                if let Some((address, size)) = crate::descriptor::constant_from_words(cached_words) {
                    let t_cbv = xray.then(std::time::Instant::now);
                    cbv_cnt += 1;
                    let mut done_cbv = false;
                    if virtual_cbv {
                        if let Some((shadow, offset, bytes)) =
                            crate::descriptor::host::resolve_virtual_cbv(address, size)
                            && let Some((copy_slot, local_off, clamped)) =
                                host.vbuf_slot_for_shadow(&shadow, offset, bytes)
                        {
                            host.write_vcbv(index, copy_slot, local_off, clamped);
                            vcbv_direct_cnt += 1;
                            if !self.buf_refreshed.hit_or_insert(
                                std::sync::Arc::as_ptr(&shadow) as usize,
                                address,
                                bytes,
                                refresh_epoch,
                            ) {
                                shadow.refresh(list, address, bytes);
                            }
                            self.fresh_slots_arena[slots_start + k as usize] = Some((
                                Some(ResourceType::Cbv),
                                crate::descriptor::host::ReadableInfo::Buffer {
                                    shadow,
                                    address,
                                    len: bytes,
                                },
                            ));
                            done_cbv = true;
                        } else if size == 0 {
                            host.write_vcbv_null(index);
                            done_cbv = true;
                        } else if let Some((buffer, base_gpu, gpu, to)) =
                            list.scratch_held_with_base(u64::from(size))
                            && let Some((copy_slot, local_off, clamped)) = host
                                .vbuf_slot_for_resource(&buffer, gpu - base_gpu, u64::from(size))
                        {
                            list.defer_fill(to, address as *const u8, size as usize);
                            host.write_vcbv(index, copy_slot, local_off, clamped);
                            vcbv_scratch_cnt += 1;
                            done_cbv = true;
                        } else {
                            host.write_vcbv_null(index);
                            done_cbv = true;
                        }
                    } else if raw_cbv {
                        if let Some((shadow, offset, bytes, _)) =
                            crate::descriptor::host::resolve_raw_cbv(address, size)
                            && host.raw_cbv_at_batched(index, &shadow, offset, bytes, batch)
                        {
                            if !self.buf_refreshed.hit_or_insert(
                                std::sync::Arc::as_ptr(&shadow) as usize,
                                address,
                                bytes,
                                refresh_epoch,
                            ) {
                                shadow.refresh(list, address, bytes);
                            }
                            self.fresh_slots_arena[slots_start + k as usize] = Some((
                                Some(ResourceType::Cbv),
                                crate::descriptor::host::ReadableInfo::Buffer {
                                    shadow,
                                    address,
                                    len: bytes,
                                },
                            ));
                            done_cbv = true;
                        } else if size == 0 {
                            host.make_null_into(index, batch);
                            done_cbv = true;
                        }
                    }
                    if !done_cbv {
                        if let Some((buffer, gpu)) = list.place_constant(address as usize, size as usize) {
                            host.constant_at_batched(index, &buffer, None, gpu, size, batch);
                        } else if let Some((buffer, base_gpu, gpu, to)) = list.scratch_held_with_base(u64::from(size)) {
                            cbv_defers.push((to as usize, address as usize, size as usize, (heap_ptr, index)));
                            host.constant_at_batched(index, &buffer, Some(base_gpu), gpu, size, batch);
                        } else {
                            host.make_null_into(index, batch);
                        }
                    }
                    if let Some(t) = t_cbv {
                        miss_ns[0] += t.elapsed().as_nanos() as u64;
                        miss_cnt[0] += 1;
                    }
                    continue;
                }
                // Fast null skip when slot does not even hold `VIEW_TAG`.
                if !crate::descriptor::is_view_record(cached_words) {
                    let t_nm = xray.then(std::time::Instant::now);
                    host.make_null_into(index, batch);
                    if virtual_cbv {
                        host.write_vcbv_null(index);
                    }
                    if group.entry(k).is_some() {
                        once!(slot, "a table entry without a view");
                    }
                    if let Some(t) = t_nm {
                        miss_ns[4] += t.elapsed().as_nanos() as u64;
                        miss_cnt[4] += 1;
                    }
                    continue;
                }
                // Stage C2: virtualize read-only Raw/Structured Buffer SRVs directly
                // into `SLOT_V_HEAP[index]` using `VBufPool` (zero `make_listed_into`,
                // zero `SharedViewPool`, zero `CreateShaderResourceView`, zero `CopyDescriptors`).
                // Always populate `SLOT_V_HEAP[index]` for EVERY read-only Buffer SRV
                // slot in the table (not just Draw 1's `group.entries`) so subsequent
                // draws hitting `FreshTable` never read stale `SLOT_V_HEAP` entries.
                if virtual_buf_srv {
                    let used_is_srv = group.entry(k).is_some_and(|u| u.kind == ResourceType::Srv);
                    // `VirtualOnly` / `VirtualNull` strictly match read-only Raw/Structured
                    // Buffer SRVs (`View::Shader`): no shader without dynamic table indexing
                    // ever reads their D3D12 descriptor at `self.cpu(index)`, even on
                    // subsequent draws hitting `FreshTable`, so we populate `SLOT_V_HEAP[index]`
                    // + `fresh_slots[k]` and skip `make_listed_into` unconditionally.
                    let can_skip_d3d = group.indexed.is_empty();
                    match crate::descriptor::host::resolve_virtual_buf_srv_words_with_gens(
                        cached_words,
                        vbuf_bgen,
                        vbuf_fgen,
                    ) {
                        crate::descriptor::host::VirtualBufSrv::VirtualOnly {
                            shadow,
                            address,
                            offset,
                            bytes,
                        } => {
                            let t_vb = can_skip_d3d.then(|| xray.then(std::time::Instant::now)).flatten();
                            if let Some((copy_slot, local_off, clamped)) =
                                host.vbuf_slot_for_shadow(&shadow, offset, bytes)
                            {
                                host.write_vcbv(index, copy_slot, local_off, clamped);
                                vbuf_srv_cnt += 1;
                                if can_skip_d3d {
                                    if used_is_srv
                                        && !self.buf_refreshed.hit_or_insert(
                                            std::sync::Arc::as_ptr(&shadow) as usize,
                                            address,
                                            bytes,
                                            refresh_epoch,
                                        )
                                    {
                                        shadow.refresh(list, address, bytes);
                                    }
                                    self.fresh_slots_arena[slots_start + k as usize] = Some((
                                        Some(ResourceType::Srv),
                                        crate::descriptor::host::ReadableInfo::Buffer {
                                            shadow,
                                            address,
                                            len: bytes,
                                        },
                                    ));
                                }
                            } else {
                                host.write_vcbv_null(index);
                            }
                            if can_skip_d3d {
                                // `n <= 64` already batched `slots_tabled_batch(title, n)`, and
                                // `n > 64` already marked `group.entry(k).is_some()` ahead of the loop.
                                if n > 64
                                    && let Some(title) = title_first
                                    && group.entry(k).is_none()
                                {
                                    host.slot_tabled(title + k);
                                }
                                if let Some(t) = t_vb {
                                    miss_ns[1] += t.elapsed().as_nanos() as u64;
                                    miss_cnt[1] += 1;
                                }
                                continue;
                            }
                        }
                        crate::descriptor::host::VirtualBufSrv::VirtualNull => {
                            let t_vb = can_skip_d3d.then(|| xray.then(std::time::Instant::now)).flatten();
                            host.write_vcbv_null(index);
                            if can_skip_d3d {
                                if n > 64
                                    && let Some(title) = title_first
                                    && group.entry(k).is_none()
                                {
                                    host.slot_tabled(title + k);
                                }
                                if let Some(t) = t_vb {
                                    miss_ns[1] += t.elapsed().as_nanos() as u64;
                                    miss_cnt[1] += 1;
                                }
                                continue;
                            }
                        }
                        crate::descriptor::host::VirtualBufSrv::TypedAlso {
                            shadow,
                            offset,
                            bytes,
                        } => {
                            if let Some((copy_slot, local_off, clamped)) =
                                host.vbuf_slot_for_shadow(&shadow, offset, bytes)
                            {
                                host.write_vcbv(index, copy_slot, local_off, clamped);
                                vbuf_typed_cnt += 1;
                            } else {
                                host.write_vcbv_null(index);
                            }
                        }
                        crate::descriptor::host::VirtualBufSrv::NotBuffer => {}
                    }
                }
                // A view this list has made before: its descriptor copied in
                // one batch at table end, and nothing more if nothing changed
                // in the list since.
                if list_views {
                    let words = cached_words;
                    let used_kind = group.entry(k).map(|u| u.kind);
                    let in_selected = used_kind.is_none() && selected.binary_search(&k).is_ok();
                    let tested = TESTED_DEPTH.get();
                    let is_readonly = |kind: ResourceType| {
                        kind == ResourceType::Srv || (raw_cbv && kind == ResourceType::Cbv)
                    };
                    let t_ml = xray.then(std::time::Instant::now);
                    let listed_res = host.make_listed_into(
                        recording,
                        words,
                        index,
                        |l| {
                            let kind = used_kind.or_else(|| in_selected.then_some(l.kind).flatten());
                            kind.is_some_and(|kind| {
                                if is_readonly(kind) {
                                    if !l.texture {
                                        l.ready.0 != refresh_epoch
                                    } else {
                                        !(l.ready.0 == tex_srv_epoch && l.ready.1 == tested.0)
                                    }
                                } else {
                                    true
                                }
                            })
                        },
                        batch,
                    );
                    if let Some(t) = t_ml {
                        miss_ns[1] += t.elapsed().as_nanos() as u64;
                        miss_cnt[1] += 1;
                    }
                    if let Some((mut listed, maybe_info)) = listed_res {
                        listed_cnt += 1;
                        has_texture |= listed.texture;
                        let kind = used_kind.or_else(|| in_selected.then_some(listed.kind).flatten());
                        let was = (listed.ready, listed.tabled);
                        if let Some(kind) = kind {
                            let already_ready = is_readonly(kind)
                                && if !listed.texture {
                                    listed.ready.0 == refresh_epoch
                                } else {
                                    listed.ready.0 == tex_srv_epoch && listed.ready.1 == tested.0
                                };
                            if already_ready {
                                if listed.texture && listed.ready.2 {
                                    TESTED_DEPTH.set((tested.0, true));
                                }
                            } else if let Some(info) = maybe_info {
                                let t_rd = xray.then(std::time::Instant::now);
                                let _ = crate::residency::take_staging_deferred();
                                TESTED_DEPTH.set((tested.0, false));
                                readable_fast_cached(list, kind, &info, &mut self.buf_refreshed, refresh_epoch);
                                tex_srv_epoch = list.tex_srv_epoch();
                                let depth = TESTED_DEPTH.get().1;
                                TESTED_DEPTH.set((tested.0, tested.1 || depth));
                                let deferred = crate::residency::take_staging_deferred();
                                any_staging_deferred |= deferred;
                                if is_readonly(kind) && !deferred {
                                    listed.ready = if !listed.texture {
                                        (refresh_epoch, 0, false)
                                    } else {
                                        (tex_srv_epoch, tested.0, depth)
                                    };
                                }
                                self.fresh_slots_arena[slots_start + k as usize] =
                                    Some((listed.kind, info));
                                if let Some(t) = t_rd {
                                    let b = if listed.texture { 3 } else { 2 };
                                    miss_ns[b] += t.elapsed().as_nanos() as u64;
                                    miss_cnt[b] += 1;
                                }
                            }
                        }
                        // (Told once per record and recording; with
                        // `VICTORY_TABLED_REREAD=1` also of a slot the queue
                        // holds again since: written after its first read.)
                        let t_nm = xray.then(std::time::Instant::now);
                        if let Some(title) = title_first
                            && listed.texture
                            && (listed.tabled != Some((title + k, kind.is_some()))
                                || (crate::descriptor::host::tabled_reread()
                                    && kind.is_some()
                                    && host.texture_slot_queued(title + k)))
                        {
                            listed.tabled = Some((title + k, kind.is_some()));
                            host.texture_slot_tabled(title + k, kind.is_some());
                            if kind.is_some() {
                                host.mirror_after(list, title + k, table + u64::from(k) * 32);
                            }
                        }
                        if was != (listed.ready, listed.tabled) {
                            crate::descriptor::host::note_listed(recording, words, listed);
                        }
                        if let Some(t) = t_nm {
                            miss_ns[4] += t.elapsed().as_nanos() as u64;
                            miss_cnt[4] += 1;
                        }
                        continue;
                    }
                }
                let t_nm = xray.then(std::time::Instant::now);
                let used = group.entry(k);
                match crate::descriptor::view_from_words(cached_words) {
                    Some(View::Constant(address, size)) if !raw_cbv => {
                        cbv_cnt += 1;
                        if let Some((buffer, gpu)) = list.place_constant(address as usize, size as usize) {
                            host.constant_at_batched(index, &buffer, None, gpu, size, batch);
                        } else if let Some((buffer, base_gpu, gpu, to)) = list.scratch_held_with_base(u64::from(size)) {
                            cbv_defers.push((to as usize, address as usize, size as usize, (heap_ptr, index)));
                            host.constant_at_batched(index, &buffer, Some(base_gpu), gpu, size, batch);
                        } else {
                            host.make_null_into(index, batch);
                        }
                    }
                    Some(view) => {
                        host.make_at_into(index, &view, batch);
                        let is_tex = crate::descriptor::host::is_texture_view(&view);
                        has_texture |= is_tex;
                        let vkind = view_kind(&view);
                        let kind = used.map(|u| u.kind).or_else(|| {
                            selected.binary_search(&k).ok().and_then(|_| vkind)
                        });
                        if let Some(kind) = kind {
                            let info = crate::descriptor::host::ReadableInfo::resolve(&view);
                            readable_fast_cached(list, kind, &info, &mut self.buf_refreshed, refresh_epoch);
                            if is_tex && crate::residency::take_staging_deferred() {
                                any_staging_deferred = true;
                            }
                            self.fresh_slots_arena[slots_start + k as usize] = Some((vkind, info));
                        }
                        if let Some(title) = title_first && is_tex {
                            host.texture_slot_tabled(title + k, kind.is_some());
                            if kind.is_some() {
                                host.mirror_after(list, title + k, table + u64::from(k) * 32);
                            }
                        }
                    }
                    None => {
                        host.make_null_into(index, batch);
                        if used.is_some() {
                            once!(slot, "a table entry without a view");
                        }
                    }
                }
                if let Some(t) = t_nm {
                    miss_ns[4] += t.elapsed().as_nanos() as u64;
                    miss_cnt[4] += 1;
                }
            }
            let miss_depth = TESTED_DEPTH.get().1;
            TESTED_DEPTH.set((depth_before.0, depth_before.1 || miss_depth));
            let once = ready_once() && selected.is_empty() && !group.has_uav;
            let readonly_buf_only = !group.has_uav && !has_texture;
            let (init_epoch, init_ready_first) = if once && !any_staging_deferred {
                (list.tex_srv_epoch(), Some((reader, miss_depth)))
            } else {
                (0, None)
            };
            self.fresh_tables.insert(
                key,
                FreshTable {
                    first,
                    gens: current_gens,
                    epoch: init_epoch,
                    refresh_epoch,
                    readonly_buf_only,
                    ready_first: init_ready_first,
                    ready_extra: Vec::new(),
                    slots_start: slots_start as u32,
                    slots_len: n,
                },
            );
            if !cbv_defers.is_empty() {
                list.defer_constants_batch(&cbv_defers);
            }
            CBV_DEFERS.set(cbv_defers);
            if let Some(t_miss) = t_miss {
                local_ns[3] += t_miss.elapsed().as_nanos() as u64;
                local_cnt[3] += 1;
                local_cnt[5] += cbv_cnt;
                local_ns[5] += listed_cnt;
            }
            WORDS_SCRATCH.set(words_buf);
            SELECTED_SCRATCH.set(selected);
            made.push((slot, first * 32));
        }
        if let Some((h, mut batch)) = active_batch {
            let t_fl = xray.then(std::time::Instant::now);
            h.flush_table_batch(&mut batch);
            batch.give_back();
            if let Some(t_fl) = t_fl {
                local_ns[4] += t_fl.elapsed().as_nanos() as u64;
                local_cnt[4] += 1;
            }
        }
        if vcbv_direct_cnt > 0 {
            crate::descriptor::host::VCBV_STATS[2].fetch_add(vcbv_direct_cnt, Ordering::Relaxed);
        }
        if vcbv_scratch_cnt > 0 {
            crate::descriptor::host::VCBV_STATS[3].fetch_add(vcbv_scratch_cnt, Ordering::Relaxed);
        }
        if vbuf_srv_cnt > 0 {
            crate::descriptor::host::VBUF_SRV_STATS[2].fetch_add(vbuf_srv_cnt, Ordering::Relaxed);
        }
        if vbuf_typed_cnt > 0 {
            crate::descriptor::host::VBUF_SRV_STATS[3].fetch_add(vbuf_typed_cnt, Ordering::Relaxed);
        }
        if xray {
            for i in 0..5 {
                if local_cnt[i] > 0 {
                    TABLES_SPLIT_NS[i].fetch_add(local_ns[i], Ordering::Relaxed);
                    TABLES_SPLIT_CNT[i].fetch_add(local_cnt[i], Ordering::Relaxed);
                }
                if miss_cnt[i] > 0 {
                    MISS_LOOP_SPLIT_NS[i].fetch_add(miss_ns[i], Ordering::Relaxed);
                    MISS_LOOP_SPLIT_CNT[i].fetch_add(miss_cnt[i], Ordering::Relaxed);
                }
            }
            if local_cnt[5] > 0 || local_ns[5] > 0 {
                TABLES_SPLIT_CNT[5].fetch_add(local_cnt[5], Ordering::Relaxed);
                TABLES_SPLIT_NS[5].fetch_add(local_ns[5], Ordering::Relaxed);
            }
            if miss_cnt[5] > 0 || miss_ns[5] > 0 {
                MISS_LOOP_SPLIT_CNT[5].fetch_add(miss_cnt[5], Ordering::Relaxed);
                MISS_LOOP_SPLIT_NS[5].fetch_add(miss_ns[5], Ordering::Relaxed);
            }
        }
        made
    }
}
