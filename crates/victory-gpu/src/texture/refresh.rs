use super::*;

/// Initial blind-check probe window (in frames) for newly created textures
/// before a guard-blind write has ever been observed (`VICTORY_TEXTURE_INITIAL_HOT_FRAMES`,
/// default 4). Once `found_blind` catches a genuine guard-blind write, the
/// texture still receives the full `HOT_FRAMES` (64) hot window; static
/// streamed foliage/building textures exit blind hashing after 4 frames instead
/// of re-hashing every frame for 64 frames (Phase H3c).
fn initial_hot_frames() -> u64 {
    static FRAMES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *FRAMES.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_INITIAL_HOT_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(4)
    })
}

/// Fast word-wide all-zero check (`u64` chunks + tail).
#[inline]
fn is_all_zero(bytes: &[u8]) -> bool {
    let chunks = bytes.chunks_exact(8);
    let rem = chunks.remainder();
    for chunk in chunks {
        if u64::from_ne_bytes(chunk.try_into().unwrap()) != 0 {
            return false;
        }
    }
    rem.iter().all(|&b| b == 0)
}

/// Cached watch-type tags for `Staging::watched`.
const TEX_WATCH_UNKNOWN: u8 = 0;
const TEX_WATCH_KERNEL: u8 = 1;
const TEX_WATCH_GUARDED: u8 = 2;
const TEX_WATCH_NONE: u8 = 3;

#[inline]
fn texture_guard_on() -> bool {
    static GUARD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *GUARD.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_GUARD").is_none_or(|v| v != "0"))
}

#[inline]
fn blind_hash_every() -> u64 {
    static HASH_EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *HASH_EVERY.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_BLIND_HASH_EVERY")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(8)
            .max(1)
    })
}

#[inline]
fn tex_published_skip() -> bool {
    static PUB_SKIP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PUB_SKIP.get_or_init(|| {
        std::env::var_os("VICTORY_TEX_PUBLISHED_SKIP").is_some_and(|v| v == "1")
    })
}

impl Staging {
    /// Levels on demand: what says, beside the mapping, which levels of
    /// the texture are the title's now. First the lowest level a live view
    /// of the texture shows (0 without a view that says): the title's own
    /// word, a texture it holds from level 3 on is viewed from level 3.
    /// Then where the next texture placed in this one's span starts, in
    /// bytes from this one's start (`u64::MAX`: none does): for a texture
    /// viewed from level 0 although a neighbour sits where its large
    /// levels would be.
    pub(super) fn judgement(&self) -> [u64; 2] {
        let start = self.memory as u64;
        let first = crate::descriptor::host::first_viewed(start).map_or(0, u64::from);
        let limit = crate::descriptor::host::next_start(start, start.saturating_add(self.layout.size))
            .map_or(u64::MAX, |at| at - start);
        [first, limit]
    }

    /// What [`Staging::judgement`] said at the last detiling.
    pub(super) fn judged(&self) -> [u64; 2] {
        use std::sync::atomic::Ordering::Relaxed;
        [self.judged[0].load(Relaxed), self.judged[1].load(Relaxed)]
    }

    /// Levels on demand: the levels that are the title's now, a bit a
    /// level. A level is held if no view starts above it, its bytes end
    /// before the next texture starts, and all of them are mapped. The
    /// smallest levels share the texture's first block and are held
    /// together. (The console layout: that block first, then the other
    /// levels from the smallest up, level 0 last:
    /// `victory_formats::texture::Layout`.) A texture this cannot tell
    /// the levels of holds them all.
    fn held_levels(&self, [first, limit]: [u64; 2]) -> u32 {
        let mips = &self.layout.mips;
        if self.layout.slices != 1 || mips.is_empty() || mips.len() > 32 {
            return u32::MAX;
        }
        let tail = (self.layout.first_tail_mip as usize).min(mips.len());
        let there = |from: u64, to: u64| {
            to > from && to <= limit && committed(self.memory.wrapping_add(from as usize), (to - from) as usize)
        };
        let mut held = 0u32;
        for (level, m) in mips.iter().enumerate().take(tail) {
            let end = if level == 0 { self.layout.slice_size } else { mips[level - 1].offset };
            if level as u64 >= first && there(m.offset, end) {
                held |= 1 << level;
            }
        }
        if tail < mips.len() && there(0, self.layout.alignment.min(self.layout.slice_size)) {
            for level in tail..mips.len() {
                if level as u64 >= first {
                    held |= 1 << level;
                }
            }
        }
        held
    }

    /// Forgets what the staging buffer was last filled from: the next
    /// refresh detiles anew, whether the memory changed or not.
    pub(super) fn forget(&self) {
        use std::sync::atomic::Ordering::Release;
        *self.last.lock().unwrap_or_else(|e| e.into_inner()) = Last::default();
        self.watched.store(TEX_WATCH_UNKNOWN, Release);
        self.asked_at.store(0, Release);
        self.hot_until_fast.store(0, Release);
    }

    /// Lock-free pre-filter using a caller-held [`crate::watch::JournalView`]
    /// so `Batch::refresh_front` and `Batch::refresh_textures` skip already-clean
    /// textures before waking `wide` workers or taking `self.last`.
    /// Returns `true` ONLY when `refresh()` is guaranteed to return `0` without
    /// changing any visible state (`last.asked` stays `>=` all writes in range).
    #[inline]
    pub(crate) fn nothing_new_with(&self, j: &crate::watch::JournalView) -> bool {
        use std::sync::atomic::Ordering::{Acquire, Relaxed};
        if self.exact.load(Relaxed) || self.once.load(Relaxed) {
            return false;
        }
        let asked = self.asked_at.load(Acquire);
        if asked == 0 {
            return false;
        }
        let start = self.memory as usize;
        let end = start + self.read;
        match self.watched.load(Acquire) {
            TEX_WATCH_KERNEL => j.covers(start, end) && j.range_clean_since(start, end, asked),
            TEX_WATCH_GUARDED => {
                if !texture_guard_on() || !crate::watch::range_published(start, end) {
                    return false;
                }
                let hot_until = self.hot_until_fast.load(Acquire);
                if hot_until == 0 {
                    return false;
                }
                let frame = crate::frame::current();
                if hot_textures() && frame < hot_until {
                    return false;
                }
                let turn = frame
                    .wrapping_add((start >> 16) as u64)
                    .is_multiple_of(blind_hash_every());
                if turn && !tex_published_skip() {
                    return false;
                }
                j.range_clean_since(start, end, asked)
            }
            _ => false,
        }
    }

    /// The title memory the texture is read from: address and bytes.
    pub(crate) fn memory(&self) -> (usize, usize) {
        (self.memory as usize, self.read)
    }

    /// The title's level and the array slice of the staging buffer's part
    /// `i`.
    fn part(&self, i: usize) -> (u32, u32) {
        let mips = self.mips - self.first;
        (self.first + i as u32 % mips, i as u32 / mips)
    }

    /// The host copy holds what the staging buffer was filled from
    /// ([`unchanged`]).
    pub(super) fn note_held(&self) {
        let hash = self.last.lock().unwrap_or_else(|e| e.into_inner()).hash;
        *self.holds.lock().unwrap_or_else(|e| e.into_inner()) = hash.map(|hash| (self.first, hash));
    }

    /// Bytes of title memory this staging copy covers (for LPT scheduling).
    #[inline]
    pub(crate) fn read_bytes(&self) -> usize {
        self.read
    }

    /// Detiles the texture memory into the staging buffer if it changed
    /// since the last time (and is mapped at all).
    pub(crate) fn refresh(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        let started = std::time::Instant::now();
        let _texture = crate::timeline::span("a texture's refresh");
        let read = self.refresh_now();
        let preparing = &crate::host::PREPARING;
        preparing[2].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        preparing[3].fetch_add(read as u64, Relaxed);
    }

    pub(super) fn movie_plane(&self) -> bool {
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8_UNORM;
        let desc = &self.layout.desc;
        !self.on_demand
            && desc.dimension == victory_formats::texture::Dimension::Tex2d
            && desc.swizzle.0 == 0
            && desc.depth == 1
            && desc.mips == 1
            && desc.samples == 1
            && self.footprints.len() == 1
            && self.footprints[0].Offset == 0
            && self.footprints[0].Footprint.Format == DXGI_FORMAT_R8_UNORM
    }

    /// Whether a linear plane's memory ([`Staging::movie_plane`]) is what the
    /// asking before this one found, of an earlier frame ([`plane_same`]).
    /// Asked once a frame: every list of the frame gets that answer, so a
    /// plane that changes is uploaded by each list that uses it, as before.
    /// One that changed at four askings in a row is a video: taken as
    /// changing for the next 30 frames without reading it.
    pub(super) fn plane_unchanged(&self) -> bool {
        const VIDEO: u32 = 4;
        const TRUST: u64 = 30;
        let frame = crate::frame::current();
        let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        if frame < last.plane_trust_until {
            return false;
        }
        if last.plane.is_some() && last.plane_frame == frame {
            return last.plane_same;
        }
        let (at, len) = self.memory();
        let now = with_title(at as *const u8, len, digest);
        let same = last.plane == Some(now);
        last.plane = Some(now);
        last.plane_frame = frame;
        last.plane_same = same;
        if same {
            last.plane_changes = 0;
        } else {
            last.plane_changes += 1;
            if last.plane_changes >= VIDEO {
                last.plane_changes = 0;
                last.plane_trust_until = frame + TRUST;
            }
        }
        same
    }

    /// Returns the bytes of title memory read.
    fn refresh_now(&self) -> usize {
        let whole = std::time::Instant::now();
        let read = self.refresh_timed();
        REFRESH_WAITS[3].fetch_add(whole.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        read
    }

    fn refresh_timed(&self) -> usize {
        let size = self.read;
        let start = self.memory as usize;
        let mut last = waited(0, || self.last.lock().unwrap_or_else(|e| e.into_inner()));
        let last = &mut *last;
        let exact = self.exact.swap(false, std::sync::atomic::Ordering::Relaxed);
        let alone = self.once.load(std::sync::atomic::Ordering::Relaxed);
        if alone && !exact && last.hash.is_some() {
            return 0;
        }
        let watch_kind = self.watched.load(std::sync::atomic::Ordering::Acquire);
        if !alone
            && matches!(watch_kind, TEX_WATCH_UNKNOWN | TEX_WATCH_KERNEL)
            && let Some((now, written)) = waited(1, || crate::watch::writes(start, start + size, false))
        {
            if watch_kind != TEX_WATCH_KERNEL {
                self.watched.store(TEX_WATCH_KERNEL, std::sync::atomic::Ordering::Release);
            }
            if !exact && last.asked != 0 && written.iter().all(|&(_, w)| w <= last.asked) {
                return 0;
            }
            last.asked = now;
            self.asked_at.store(now, std::sync::atomic::Ordering::Release);
            // Read through the copy, which stands unmapped pages: memory of
            // big pools is too slow to ask page by page.
            with_read(size, |read| {
                crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false);
                self.detile(read);
            });
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexWatched, size as u64);
            return size;
        }
        // View memory has no write-watch, and a texture there was hashed
        // whole at every check: 229 MB and 51 ms a frame in a gameplay view
        // where two textures change (run 58). It is guarded now, as buffers
        // in view memory are: a write of the title's to it faults once and
        // is noted, a mapping is announced by the runtime. While neither
        // happened the texture is as it was. What the guard cannot see (a
        // write to the same pages through another view) is still found by
        // the hash, which is taken every eighth frame only, by the
        // texture's address, so the textures take turns.
        // `VICTORY_TEXTURE_GUARD=0` hashes at every check, as before.
        // The guard saw no write: a change the hash finds came another way.
        let mut blind = false;
        if !alone
            && texture_guard_on()
            && watch_kind != TEX_WATCH_NONE
        {
            if let Some((now, written)) = waited(1, || crate::watch::writes(start, start + size, true)) {
                if watch_kind != TEX_WATCH_GUARDED {
                    self.watched.store(TEX_WATCH_GUARDED, std::sync::atomic::Ordering::Release);
                }
                let hash_every = blind_hash_every();
                let pub_skip = tex_published_skip();
                let unwritten = last.asked != 0 && written.iter().all(|&(_, w)| w <= last.asked);
                last.asked = now;
                self.asked_at.store(now, std::sync::atomic::Ordering::Release);
                let frame = crate::frame::current();
                let turn = frame
                    .wrapping_add((start >> 16) as u64)
                    .is_multiple_of(hash_every);
                // A texture starts with a short probe window (`initial_hot_frames`,
                // default 4): dynamic textures written blindly are caught immediately
                // and promoted to the full `HOT_FRAMES` (64), while static streamed
                // textures stop redundant per-frame hashing after 4 frames.
                if last.hot_until == 0 {
                    last.hot_until = frame + initial_hot_frames();
                    self.hot_until_fast.store(last.hot_until, std::sync::atomic::Ordering::Release);
                }
                let hot = hot_textures() && frame < last.hot_until;
                if !exact
                    && unwritten
                    && !hot
                    && (!turn || (pub_skip && crate::watch::range_published(start, start + size)))
                {
                    return 0;
                }
                blind = unwritten;
            } else if watch_kind == TEX_WATCH_UNKNOWN {
                self.watched.store(TEX_WATCH_NONE, std::sync::atomic::Ordering::Release);
            }
        }
        // A change the guard did not see: hashed at every check for a while.
        let found_blind = |last: &mut Last| {
            if blind && hot_textures() {
                last.hot_until = crate::frame::current() + HOT_FRAMES;
                self.hot_until_fast.store(last.hot_until, std::sync::atomic::Ordering::Release);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexHot, 1);
            }
        };
        // From here on the texture's memory may be read in place. Held until
        // that read is done: the runtime changes what title memory shows
        // only with this taken alone, so what `committed` finds mapped
        // stays mapped (see `crate::watch::title_memory_reading`; without
        // it a page went between the asking and the read in runs 71 and
        // 74).
        let _mapped = if no_wait() && !exact {
            // Not waited for: while the runtime remaps title memory the
            // texture is read through the kernel instead, whole or not at
            // all (`no_wait`).
            let Some(mapped) = crate::watch::title_memory_reading_now() else {
                return self.refresh_unlocked(last, size);
            };
            mapped
        } else if exact && exact_unlocked() {
            match crate::watch::title_memory_reading_now() {
                Some(mapped) => mapped,
                None => match self.refresh_exact_unlocked(last, size) {
                    Some(read) => {
                        if read {
                            found_blind(last);
                        }
                        return size;
                    }
                    None => waited(2, crate::watch::title_memory_reading),
                },
            }
        } else {
            waited(2, crate::watch::title_memory_reading)
        };
        if !committed(self.memory, size) {
            // Partly mapped: a streamed texture with only some mips' pages
            // there, the usual state while it streams in. Read through the
            // copy, which stands unmapped pages (zeros), and upload what
            // is there; nothing at all mapped changes nothing.
            // shortcut: read again at most every 30 frames (reading around
            // unmapped pages is slow, and nothing tells us when pages
            // arrive): a mip that streams in shows up to 30 frames late.
            let frame = crate::frame::current();
            if !exact && last.partial.is_some_and(|at| frame < at + 30) {
                return 0;
            }
            last.partial = Some(frame);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
            let changed = with_read(size, |read| {
                crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false);
                let hash = digest(read);
                if last.hash == Some(hash) {
                    return false;
                }
                last.hash = Some(hash);
                if is_all_zero(read) {
                    return false;
                }
                self.detile(read);
                true
            });
            #[cfg(feature = "diagnostics")]
            if changed {
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
            }
            if changed {
                found_blind(last);
            }
            return size;
        }
        // (A texture with pages in views the runtime keeps in its books
        // alone, `VICTORY_SOFT_VIEWS`, has no memory to read in place: its
        // bytes come from the pages, through the copy. `_mapped` is held: no
        // view becomes one of those before the read in place below is done.)
        if through_copy() || !crate::watch::soft_runs(start, size).is_empty() {
            return with_title(self.memory, size, |tiled| {
                let hash = digest(tiled);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
                if last.hash == Some(hash) {
                    return size;
                }
                last.hash = Some(hash);
                found_blind(last);
                self.detile(tiled);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
                size
            });
        }
        // SAFETY: committed memory of the texture's layout size, and it
        // stays committed while `_mapped` is held.
        let tiled = unsafe { std::slice::from_raw_parts(self.memory, size) };
        // Wave T1-3: if `unchanged_with_fingerprint` already computed the AVX2
        // mismatch digest for this exact one-shot upload and no remapping
        // intervened, skip the redundant second full-texture AVX2 hash and
        // proceed directly to detiling the live bytes.
        let hash = if alone
            && last.hash.is_none()
            && let Some((mgen, pre_hash)) = last.prehashed.take()
            && crate::watch::mapping_gen() == mgen
        {
            pre_hash
        } else {
            last.prehashed = None;
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
            digest(tiled)
        };
        if last.hash == Some(hash) {
            return size;
        }
        last.hash = Some(hash);
        found_blind(last);
        self.detile(tiled);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
        size
    }

    /// A refresh while the runtime is remapping title memory ([`no_wait`]):
    /// the texture is read through the kernel, which fails if a page of it
    /// is not there at this moment. Then a staging buffer that was filled
    /// before keeps what it holds and the texture is looked at again at its
    /// next refresh (what was learnt about writes to it is forgotten, so
    /// that it is not passed over as unwritten); one never filled takes the
    /// pages that are there ([`Staging::fill`]). Returns the bytes read.
    fn refresh_unlocked(&self, last: &mut Last, size: usize) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let read = with_read(size, |read| {
            if !crate::host::read_into(self.memory, read) {
                return false;
            }
            let hash = digest(read);
            if last.hash != Some(hash) {
                last.hash = Some(hash);
                self.detile(read);
            }
            true
        });
        if read {
            UNLOCKED[0].fetch_add(1, Relaxed);
            size
        } else if last.hash.is_none() && fill_unlocked() {
            self.fill(last, size)
        } else {
            UNLOCKED[1].fetch_add(1, Relaxed);
            last.asked = 0;
            0
        }
    }

    /// An exact refresh (for a bake) that finds the runtime remapping
    /// title memory ([`exact_unlocked`]): the texture is read whole through
    /// the kernel, which needs no lock and fails if a page of it is not
    /// there; read, it is what title memory holds now, as a read under the
    /// lock would be. `Some(changed)` if read (and detiled if it changed),
    /// `None` if a page was missing: then the refresh waits for the lock
    /// as before.
    fn refresh_exact_unlocked(&self, last: &mut Last, size: usize) -> Option<bool> {
        use std::sync::atomic::Ordering::Relaxed;
        let mut changed = false;
        let read = with_read(size, |read| {
            if !crate::host::read_into(self.memory, read) {
                return false;
            }
            let hash = digest(read);
            if last.hash != Some(hash) {
                last.hash = Some(hash);
                self.detile(read);
                changed = true;
            }
            true
        });
        EXACT_UNLOCKED[usize::from(!read)].fetch_add(1, Relaxed);
        read.then_some(changed)
    }

    /// The first filling of the staging buffer while the runtime is
    /// remapping title memory, of a texture not all of which can be read:
    /// with the pages that are there, zeros for the others, as a partly
    /// mapped texture is filled under the lock. Pages that are away only
    /// for the moment of a change (the runtime unmaps the rest of a view to
    /// change one page of it) are read when that change is over. If less
    /// was read than was mapped when the upload was recorded, or is mapped
    /// now, the texture's slots are looked at again.
    fn fill(&self, last: &mut Last, size: usize) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let start = self.memory as u64;
        let mut there = 0;
        let got = with_read(size, |read| {
            let mut got = 0;
            for _ in 0..4 {
                got = crate::host::read_there(self.memory, read) as u64;
                there = mapped_bytes(self.memory, size);
                if got >= there.max(self.expected.load(Relaxed)) {
                    break;
                }
                crate::watch::change_over();
            }
            if got != 0 {
                last.hash = Some(digest(read));
                self.detile(read);
            }
            got
        });
        last.partial = Some(crate::frame::current());
        UNLOCKED[2].fetch_add(1, Relaxed);
        if got < there.max(self.expected.load(Relaxed)) {
            UNLOCKED[3].fetch_add(1, Relaxed);
            last.asked = 0;
            crate::descriptor::host::read_short(start);
        } else {
            crate::descriptor::host::read_all(start);
        }
        size
    }

    /// Detiles `tiled` (the texture's memory) into the staging buffer.
    fn detile(&self, tiled: &[u8]) {
        self.dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        // Levels on demand: which levels are the title's is judged here,
        // once, for what the staging buffer holds from now on. The step
        // that gives levels their memory goes by this answer.
        let held = if self.on_demand {
            use std::sync::atomic::Ordering::Relaxed;
            let judged = self.judgement();
            self.judged[0].store(judged[0], Relaxed);
            self.judged[1].store(judged[1], Relaxed);
            let held = self.held_levels(judged);
            self.detiled.store(held, Relaxed);
            held
        } else {
            u32::MAX
        };
        #[cfg(feature = "diagnostics")]
        if is_all_zero(tiled) {
            tracing::debug!(
                memory = ?self.memory,
                desc = ?self.layout.desc,
                "a sampled texture's memory is all zero (not streamed yet, or a failed BCPack read)"
            );
        }
        for (i, (footprint, &rows)) in self.footprints.iter().zip(&self.rows).enumerate() {
            let (mip, slice) = self.part(i);
            let f = footprint.Footprint;
            let pitch = f.RowPitch as usize;
            // The last row of the last subresource is not padded to its pitch
            // (VIctory 4fc9d70): to the end of the buffer at most, where a
            // block of the pool goes on with another texture's.
            let len = (pitch * rows as usize * f.Depth as usize)
                .min(self.bytes.saturating_sub(footprint.Offset) as usize);
            // SAFETY: the subresource's part of the mapped staging buffer.
            let linear = unsafe {
                std::slice::from_raw_parts_mut(self.data.add(footprint.Offset as usize), len)
            };
            if mip < 32 && held & (1 << mip) == 0 {
                // Not the title's: zeros, not what lies in that memory.
                linear.fill(0);
                continue;
            }
            if let Err(e) =
                self.layout
                    .detile(tiled, mip, slice, linear, pitch, pitch * rows as usize)
            {
                tracing::warn!(?e, mip, slice, "texture not detiled");
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{initial_hot_frames, is_all_zero};

    #[test]
    fn phase_h_is_all_zero_handles_aligned_and_tail_bytes() {
        assert!(is_all_zero(&[]));
        assert!(is_all_zero(&[0u8; 7]));
        assert!(is_all_zero(&[0u8; 64]));
        assert!(is_all_zero(&[0u8; 71]));
        let mut buf = vec![0u8; 71];
        buf[0] = 1;
        assert!(!is_all_zero(&buf));
        buf[0] = 0;
        buf[39] = 0x80;
        assert!(!is_all_zero(&buf));
        buf[39] = 0;
        buf[70] = 0x01;
        assert!(!is_all_zero(&buf));
    }

    #[test]
    fn phase_h_initial_hot_frames_is_short() {
        assert!(initial_hot_frames() <= 8);
    }
}
