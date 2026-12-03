use super::*;

/// Whether [`Shadow::take`] uses the single-pass SEH-guarded AVX2 compare-and-copy
/// (`crate::safecopy::diff_copy_dwords`) directly from title memory into `self.data`,
/// avoiding the intermediate TLS buffer copy and third write-back pass
/// (`VICTORY_TAKE_IN_PLACE=0` restores the 3-pass `copy_mapped` + `word_runs_into` path).
fn take_in_place_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TAKE_IN_PLACE").is_none_or(|v| v != "0"))
}

/// Max unchanged gap (bytes) bridged when coalescing dirty upload runs inside a
/// single non-pending [`Shadow::take`] stretch (`VICTORY_SEND_RUN_GAP`; default
/// `512`, `0` disables gap coalescing).
///
/// Bridging small gaps inside an already-scanned non-pending stretch collapses
/// tens of thousands of tiny 4–64 B fragment uploads and scatter-shader words
/// into far fewer contiguous runs without ever crossing pending GPU-write
/// ranges (`card_changed_runs` still joins only touching/overlapping spans).
fn send_run_gap() -> usize {
    static GAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *GAP.get_or_init(|| {
        std::env::var("VICTORY_SEND_RUN_GAP")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(512)
    })
}

/// Converts per-32-byte-block 8-bit differing-dword masks into coalesced
/// `(offset_start, offset_end)` runs added to `card_runs` relative to `base_off`,
/// bridging unchanged gaps up to `gap` bytes within this contiguous stretch.
/// Returns `(coalesced_bytes, run_count)` for this stretch.
pub(super) fn masks_to_runs_with_gap(
    masks: &[u8],
    base_off: usize,
    gap: usize,
    card_runs: &mut Vec<(usize, usize)>,
) -> (u64, u64) {
    let mut changed_bytes = 0u64;
    let mut run_count = 0u64;
    let mut push_run = |off_a: usize, off_b: usize| {
        match card_runs.last_mut() {
            Some(last) if off_a <= last.1.saturating_add(gap) && off_b >= last.0 => {
                let prev_len = last.1 - last.0;
                *last = (last.0.min(off_a), last.1.max(off_b));
                changed_bytes += ((last.1 - last.0) - prev_len) as u64;
            }
            _ => {
                card_runs.push((off_a, off_b));
                changed_bytes += (off_b - off_a) as u64;
                run_count += 1;
            }
        }
    };
    let mut blk = 0usize;
    let n = masks.len();
    // Fast path: 8 blocks = 64 dwords = 256 bytes per u64 word.
    while blk + 8 <= n {
        let mut word = u64::from_le_bytes([
            masks[blk],
            masks[blk + 1],
            masks[blk + 2],
            masks[blk + 3],
            masks[blk + 4],
            masks[blk + 5],
            masks[blk + 6],
            masks[blk + 7],
        ]);
        if word != 0 {
            let chunk_off = base_off + blk * 32;
            while word != 0 {
                let first = word.trailing_zeros();
                let count = (word >> first).trailing_ones();
                let a = chunk_off + first as usize * 4;
                let b = a + count as usize * 4;
                push_run(a, b);
                if first + count >= 64 {
                    break;
                }
                word &= u64::MAX << (first + count);
            }
        }
        blk += 8;
    }
    while blk < n {
        let mut byte = masks[blk];
        if byte != 0 {
            let block_off = base_off + blk * 32;
            while byte != 0 {
                let first = byte.trailing_zeros();
                let count = (byte >> first).trailing_ones();
                let a = block_off + first as usize * 4;
                let b = a + count as usize * 4;
                push_run(a, b);
                if first + count >= 8 {
                    break;
                }
                byte &= u8::MAX << (first + count);
            }
        }
        blk += 1;
    }
    (changed_bytes, run_count)
}

/// Exact-adjacency (`gap = 0`) version of [`masks_to_runs_with_gap`].
#[allow(dead_code)]
pub(super) fn masks_to_runs(
    masks: &[u8],
    base_off: usize,
    card_runs: &mut Vec<(usize, usize)>,
) -> (u64, u64) {
    masks_to_runs_with_gap(masks, base_off, 0, card_runs)
}

/// Single-pass conversion of per-32-byte-block 8-bit differing-dword `masks`
/// into bulk runs (`> short_max`, appended to `bulk_runs`) and pre-packed
/// `[byte_offset, u32_value]` scatter pairs (`<= short_max`, read directly from
/// L1-hot `held_page`, appended to `pairs`), bridging gaps up to `gap` bytes.
///
/// # Safety
/// `held_page` must point to at least `masks.len() * 32` readable bytes
/// corresponding to buffer offsets `[base_off, base_off + masks.len() * 32)`.
pub(super) unsafe fn masks_to_bulk_and_pairs(
    masks: &[u8],
    base_off: usize,
    held_page: *const u8,
    gap: usize,
    short_max: usize,
    bulk_runs: &mut Vec<(usize, usize)>,
    pairs: &mut Vec<[u32; 2]>,
) -> (u64, u64) {
    let mut changed_bytes = 0u64;
    let mut run_count = 0u64;
    let mut cur: Option<(usize, usize)> = None;
    let mut flush_cur = |a: usize, b: usize| {
        let len = b - a;
        changed_bytes += len as u64;
        run_count += 1;
        if len <= short_max
            && a.is_multiple_of(4)
            && len.is_multiple_of(4)
            && b <= u32::MAX as usize
        {
            let mut off = a;
            while off < b {
                // SAFETY: caller guarantees `held_page + (off - base_off)` is
                // readable for 4 bytes and lies inside the page just diffed.
                let word = unsafe { (held_page.add(off - base_off) as *const u32).read_unaligned() };
                pairs.push([off as u32, word]);
                off += 4;
            }
        } else {
            match bulk_runs.last_mut() {
                Some(last) if a <= last.1.saturating_add(gap) && b >= last.0 => {
                    *last = (last.0.min(a), last.1.max(b));
                }
                _ => bulk_runs.push((a, b)),
            }
        }
    };
    let mut push_span = |a: usize, b: usize| {
        match cur {
            Some((ca, cb)) if a <= cb.saturating_add(gap) => {
                cur = Some((ca, cb.max(b)));
            }
            Some((ca, cb)) => {
                flush_cur(ca, cb);
                cur = Some((a, b));
            }
            None => cur = Some((a, b)),
        }
    };
    let mut blk = 0usize;
    let n = masks.len();
    while blk + 8 <= n {
        let mut word = u64::from_le_bytes([
            masks[blk],
            masks[blk + 1],
            masks[blk + 2],
            masks[blk + 3],
            masks[blk + 4],
            masks[blk + 5],
            masks[blk + 6],
            masks[blk + 7],
        ]);
        if word != 0 {
            let chunk_off = base_off + blk * 32;
            while word != 0 {
                let first = word.trailing_zeros();
                let count = (word >> first).trailing_ones();
                let a = chunk_off + first as usize * 4;
                let b = a + count as usize * 4;
                push_span(a, b);
                if first + count >= 64 {
                    break;
                }
                word &= u64::MAX << (first + count);
            }
        }
        blk += 8;
    }
    while blk < n {
        let mut byte = masks[blk];
        if byte != 0 {
            let block_off = base_off + blk * 32;
            while byte != 0 {
                let first = byte.trailing_zeros();
                let count = (byte >> first).trailing_ones();
                let a = block_off + first as usize * 4;
                let b = a + count as usize * 4;
                push_span(a, b);
                if first + count >= 8 {
                    break;
                }
                byte &= u8::MAX << (first + count);
            }
        }
        blk += 1;
    }
    if let Some((ca, cb)) = cur {
        flush_cur(ca, cb);
    }
    (changed_bytes, run_count)
}

impl Shadow {
    /// [`Shadow::take`] of `runs` (from, to, known), on several threads if
    /// they are long: the big heap's copy has some 4 MB of them in each of
    /// 14 refreshes a frame, on one thread while the others had nothing.
    pub(super) fn take_all(&self, runs: Vec<(usize, usize, bool)>) -> usize {
        const LONG: usize = 512 << 10;
        const PART: usize = 256 << 10;
        let bytes = runs.iter().map(|r| r.1 - r.0).sum();
        if bytes < LONG || !crate::watch::light() {
            for (from, to, known) in runs {
                self.take(from, to, known);
            }
            return bytes;
        }
        let mut parts = Vec::with_capacity(bytes / PART + runs.len());
        for (from, to, known) in runs {
            let mut at = from;
            while at < to {
                // Whole pages to a part.
                let next = ((at / PAGE) * PAGE + PART).min(to);
                parts.push((at, next, known));
                at = next;
            }
        }
        let this = std::ptr::from_ref(self) as usize;
        wide_each(parts.len(), move |i| {
            // SAFETY: `wide_each` returns when every part is done, before
            // the borrow of `self` ends. The parts lie apart.
            let this = unsafe { &*(this as *const Shadow) };
            let (from, to, known) = parts[i];
            this.take(from, to, known);
        });
        bytes
    }

    /// What shaders wrote in `[from, to)` (offsets) was put into title memory.
    pub(super) fn note_landing(&self, from: usize, to: usize) {
        let first = self.start as usize / KERNEL_PAGE;
        let pages = (self.start as usize + from) / KERNEL_PAGE - first
            ..(self.start as usize + to).div_ceil(KERNEL_PAGE) - first;
        let mut bits = self.landings.lock().unwrap_or_else(|e| e.into_inner());
        if bits.is_empty() {
            let all = (self.start + self.len).div_ceil(KERNEL_PAGE as u64) as usize - first;
            bits.resize(all.div_ceil(64), 0);
        }
        for page in pages {
            bits[page / 64] |= 1 << (page % 64);
        }
        self.landing.store(true, Ordering::Release);
    }

    /// [`Shadow::take`] of `[from, to)`, which the copy held before and which
    /// is written since: where it may be only the landing that wrote it, the
    /// 4 KiB that title memory and the CPU's side have alike are left as they
    /// are, and nothing of them is sent ([`land_echo`]).
    pub(super) fn take_landed(&self, from: usize, to: usize) -> usize {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let start = self.start as usize;
        let first = start / KERNEL_PAGE;
        // Runs of pages noted, and not noted (any more).
        let mut runs: Vec<(usize, usize, bool)> = Vec::new();
        {
            let mut bits = self.landings.lock().unwrap_or_else(|e| e.into_inner());
            let mut at = from;
            while at < to {
                let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
                let page = at / KERNEL_PAGE - first;
                let noted = bits
                    .get(page / 64)
                    .is_some_and(|word| word >> (page % 64) & 1 != 0);
                // (A page looked at in part is looked at again.)
                if noted && next - at == KERNEL_PAGE {
                    bits[page / 64] &= !(1 << (page % 64));
                }
                match runs.last_mut() {
                    Some(last) if last.2 == noted && next - last.0 <= PAGE => last.1 = next,
                    _ => runs.push((at, next, noted)),
                }
                at = next;
            }
        }
        TITLE.with_borrow_mut(|title| {
            for (from, to, noted) in runs {
                if !noted {
                    self.copy(from, to);
                    continue;
                }
                title.resize(to - from, 0);
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(title.as_mut_ptr(), from as *const u8, to - from, false);
                let mut at = from;
                while at < to {
                    let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
                    let title = &title[at - from..next - from];
                    // SAFETY: inside the mapping of the copy's CPU side, which
                    // nothing else reads or writes there: no shader's range
                    // holds it, and the parts of a refresh lie apart.
                    let held = unsafe {
                        std::slice::from_raw_parts_mut(self.data.add(at - start), next - at)
                    };
                    if title == held {
                        ECHO[0].fetch_add((next - at) as u64, Ordering::Relaxed);
                    } else {
                        ECHO[1].fetch_add((next - at) as u64, Ordering::Relaxed);
                        held.copy_from_slice(title);
                        self.changed(at - start, next - start);
                        self.card_changed(at - start, next - start);
                    }
                    at = next;
                }
            }
        });
        to - from
    }

    /// Copies title memory `[from, to)` (inside the buffer) into the copy;
    /// `known`: the copy held it before ([`send_changed`]).
    pub(super) fn take(&self, from: usize, to: usize, known: bool) -> usize {
        thread_local! {
            /// Re-entrancy-safe TLS scratch: page read buffer, per-page changed
            /// runs, accumulated bulk offset runs, pre-packed scatter pairs, and
            /// 2 KiB per-32B-block dword diff masks.
            static TAKE_SCRATCH: std::cell::Cell<(
                Vec<u8>,
                Vec<(usize, usize)>,
                Vec<(usize, usize)>,
                Vec<[u32; 2]>,
                Vec<u8>,
            )> = const {
                std::cell::Cell::new((Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()))
            };
        }
        let Some(card) = self
            .card
            .as_ref()
            .filter(|_| self.changes_only.load(Ordering::Relaxed) || send_changed())
        else {
            if known
                && self.card.is_some()
                && self.landing.load(Ordering::Acquire)
                && land_echo()
                && !crate::host::upcheck::on()
            {
                return self.take_landed(from, to);
            }
            return self.copy(from, to);
        };
        let whole = !known && card.before.get().is_none();
        let start = self.start as usize;
        let (mut title_buf, mut page_runs, mut card_runs, mut card_pairs, mut diff_masks) =
            TAKE_SCRATCH.take();
        card_runs.clear();
        card_pairs.clear();
        let direct_pairs = crate::host::send_own();
        // Only coalesce unchanged gaps on buffers the GPU has never written;
        // otherwise the CPU mirror may hold stale bytes in the gap and clobber
        // GPU shader writes (matching `host/send.rs`).
        let run_gap = if self.ever_written() { 0 } else { send_run_gap() };
        let in_place = take_in_place_on() && !crate::host::upcheck::on() && crate::safecopy::on();
        // Hoist `watch::soft_runs` out of the per-64 KiB-page loop so multi-MB
        // refreshes query soft views once instead of locking and allocating a
        // Vec on every page.
        let soft = if in_place && !whole {
            crate::watch::soft_runs(from, to - from)
        } else {
            Vec::new()
        };
        let mut soft_idx = 0usize;
        let mut at = from;
        let (mut s0, mut s1, mut s2, mut s3) = (0u64, 0u64, 0u64, 0u64);
        while at < to {
            let n = (PAGE - at % PAGE).min(to - at);
            let base_off = at - start;
            let mut handled = 0usize;
            while soft_idx < soft.len() && soft[soft_idx].0 + soft[soft_idx].1 <= at {
                soft_idx += 1;
            }
            let has_soft = soft_idx < soft.len() && soft[soft_idx].0 < at + n;

            // Fast single-pass AVX2 compare-and-copy directly from title memory
            // into `self.data` (eliminates intermediate `title_buf` copy +
            // second compare pass + third copy-back pass) when not a soft view.
            if in_place
                && !whole
                && at.is_multiple_of(4)
                && n >= 32
                && !has_soft
            {
                let blocks = n / 32;
                if diff_masks.len() < blocks {
                    diff_masks.resize(blocks, 0);
                }
                // SAFETY: `self.data + base_off` holds `n` exclusively-owned
                // writable bytes; `safecopy::on()` was checked above.
                let done = unsafe {
                    crate::safecopy::diff_copy_dwords(
                        at as *const u8,
                        self.data.add(base_off),
                        blocks,
                        &mut diff_masks[..blocks],
                    )
                };
                if done > 0 {
                    let done_bytes = done * 32;
                    let (changed_bytes, run_count) = if direct_pairs {
                        // SAFETY: `self.data + base_off` holds `done * 32` L1-hot
                        // bytes just written by `diff_copy_dwords`.
                        unsafe {
                            masks_to_bulk_and_pairs(
                                &diff_masks[..done],
                                base_off,
                                self.data.add(base_off),
                                run_gap,
                                256,
                                &mut card_runs,
                                &mut card_pairs,
                            )
                        }
                    } else {
                        masks_to_runs_with_gap(
                            &diff_masks[..done],
                            base_off,
                            run_gap,
                            &mut card_runs,
                        )
                    };
                    s0 += done_bytes as u64;
                    if changed_bytes == 0 {
                        s1 += done_bytes as u64;
                    } else {
                        s2 += changed_bytes;
                        s3 += run_count;
                    }
                    handled = done_bytes;
                }
            }

            if handled < n {
                let tail_at = at + handled;
                let tail_n = n - handled;
                let tail_off = base_off + handled;
                if title_buf.len() < tail_n {
                    title_buf.resize(PAGE, 0);
                }
                let title = &mut title_buf[..tail_n];
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(title.as_mut_ptr(), tail_at as *const u8, tail_n, false);
                // SAFETY: inside the mapping of the copy's CPU side, which
                // nothing else reads or writes there (the card copies from
                // it): no shader's range holds it, and the parts of a
                // refresh lie apart.
                let held = unsafe {
                    std::slice::from_raw_parts_mut(self.data.add(tail_off), tail_n)
                };
                let was = crate::host::upcheck::on().then(|| held.to_vec());
                if whole {
                    page_runs.clear();
                    page_runs.push((0, tail_n));
                } else {
                    word_runs_into(tail_at, title, held, &mut page_runs);
                }
                let mut changed_bytes = 0u64;
                let mut pushed_runs = 0u64;
                let tail_gap = if whole { 0 } else { run_gap };
                for &(a, len) in &page_runs {
                    held[a..a + len].copy_from_slice(&title[a..a + len]);
                    let off_a = tail_off + a;
                    let off_b = off_a + len;
                    match card_runs.last_mut() {
                        Some(last) if off_a <= last.1.saturating_add(tail_gap) && off_b >= last.0 => {
                            let prev_len = last.1 - last.0;
                            *last = (last.0.min(off_a), last.1.max(off_b));
                            changed_bytes += ((last.1 - last.0) - prev_len) as u64;
                        }
                        _ => {
                            card_runs.push((off_a, off_b));
                            changed_bytes += len as u64;
                            pushed_runs += 1;
                        }
                    }
                }
                if let Some(was) = was {
                    crate::host::upcheck::note(self.id, tail_off, &was, held);
                }
                s0 += tail_n as u64;
                if page_runs.is_empty() {
                    s1 += tail_n as u64;
                } else {
                    s2 += changed_bytes;
                    s3 += pushed_runs;
                }
            }
            at += n;
        }
        if !card_runs.is_empty() || !card_pairs.is_empty() {
            if !card_runs.is_empty() {
                self.changed_runs(&card_runs);
            }
            if !card_pairs.is_empty() {
                self.changed_pairs(&card_pairs);
            }
            self.card_changed_bulk_and_pairs(&card_runs, &[&card_pairs]);
        }
        TAKE_SCRATCH.set((title_buf, page_runs, card_runs, card_pairs, diff_masks));
        if s0 > 0 {
            SEND[0].fetch_add(s0, Ordering::Relaxed);
        }
        if s1 > 0 {
            SEND[1].fetch_add(s1, Ordering::Relaxed);
        }
        if s2 > 0 {
            SEND[2].fetch_add(s2, Ordering::Relaxed);
        }
        if s3 > 0 {
            SEND[3].fetch_add(s3, Ordering::Relaxed);
        }
        to - from
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy.
    pub(super) fn copy(&self, from: usize, to: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { self.data.add(from - start) };
        if self.card.is_some() && from < to && crate::host::upcheck::on() {
            for_pieces_of(from - start, to - start, |a, b| {
                let was = self.card_held(a, b - a);
                // SAFETY: inside the mapping, as above.
                crate::host::copy_mapped(
                    unsafe { self.data.add(a) },
                    (start + a) as *const u8,
                    b - a,
                    false,
                );
                crate::host::upcheck::note(self.id, a, &was, &self.card_held(a, b - a));
            });
        } else {
            crate::host::copy_mapped(at, from as *const u8, to - from, false);
        }
        // After the bytes are in: a snapshot taken meanwhile is not current.
        self.changed(from - start, to - start);
        self.card_changed(from - start, to - start);
        to - from
    }
}

#[cfg(test)]
mod take_tests {
    use super::*;

    #[test]
    fn masks_to_runs_matches_word_runs_across_boundaries() {
        let n = 4096usize;
        let base = vec![0x11u8; n];
        let mut title = base.clone();
        // Flip scattered and contiguous dwords across 32B and 256B boundaries.
        for dw in [0usize, 1, 7, 8, 9, 63, 64, 65, 100, 511, 512, 1023] {
            title[dw * 4] ^= 0xFF;
        }
        let mut expected_rel = Vec::new();
        word_runs_into(0, &title, &base, &mut expected_rel);
        let base_off = 128usize;
        let expected: Vec<(usize, usize)> = expected_rel
            .into_iter()
            .map(|(a, len)| (base_off + a, base_off + a + len))
            .collect();

        let blocks = n / 32;
        let mut masks = vec![0u8; blocks];
        for blk in 0..blocks {
            let mut m = 0u8;
            for bit in 0..8 {
                let off = blk * 32 + bit * 4;
                if title[off..off + 4] != base[off..off + 4] {
                    m |= 1 << bit;
                }
            }
            masks[blk] = m;
        }
        let mut got = Vec::new();
        let (changed_bytes, run_count) = masks_to_runs(&masks, base_off, &mut got);
        assert_eq!(got, expected);
        assert_eq!(changed_bytes, 12 * 4);
        assert_eq!(run_count as usize, expected.len());
    }

    #[test]
    fn masks_to_runs_with_gap_coalesces_small_gaps_only() {
        // 64 blocks = 2048 bytes.
        // Flip dword 0 ([0, 4)), dword 64 ([256, 260)) — gap = 252 B (<= 512),
        // and dword 256 ([1024, 1028)) — gap = 764 B (> 512).
        let mut masks = vec![0u8; 64];
        masks[0] = 1 << 0; // off 0..4
        masks[8] = 1 << 0; // off 256..260 (gap 252 B)
        masks[32] = 1 << 0; // off 1024..1028 (gap 764 B)

        let mut got = Vec::new();
        let (bytes, runs) = masks_to_runs_with_gap(&masks, 100, 512, &mut got);
        assert_eq!(got, vec![(100, 360), (1124, 1128)]);
        assert_eq!(bytes, 260 + 4);
        assert_eq!(runs, 2);

        // With gap = 0, all three stay separate.
        let mut exact = Vec::new();
        let (ebytes, eruns) = masks_to_runs_with_gap(&masks, 100, 0, &mut exact);
        assert_eq!(exact, vec![(100, 104), (356, 360), (1124, 1128)]);
        assert_eq!(ebytes, 12);
        assert_eq!(eruns, 3);
    }
}
