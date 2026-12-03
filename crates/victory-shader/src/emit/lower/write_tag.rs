use super::*;
use crate::emit::bitcode::TagBase;

/// Whether lean intra-block write-tag coalescing and Wave32 tail coalescing
/// are active (`VICTORY_WRITE_TAG_LEAN=0` reverts to legacy per-store emission).
pub(super) fn write_tag_lean() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WRITE_TAG_LEAN").is_none_or(|v| v != "0"))
}

/// Canonical address of a buffered dirty-tag entry within an IR block.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PendingTagAddr {
    Byte(TagBase),
    Elem(Option<V>),
}

/// A deferred dirty-page tag accumulated for the current IR block. Consecutive
/// stores in the same IR block targeting the same buffer, guard, and base
/// address within one 64 KiB window merge into a single `[min_off, max_end)`
/// span before emission, cutting DXIL code bloat and VGPR pressure.
pub(super) struct PendingDirtyTag {
    pub(super) word0: V,
    pub(super) view_off: V,
    pub(super) guard: Option<V>,
    pub(super) addr: PendingTagAddr,
    /// Original byte offset SSA value for single-store fast path (avoids
    /// re-emitting `idx * stride + off` when no merge occurred).
    pub(super) raw_byte: Option<V>,
    pub(super) min_off: u32,
    pub(super) max_end: u32,
    pub(super) merged: bool,
}

impl<'a> Lower<'a> {
    /// Loads `[word0, view_offset_bytes]` for a heap-indexed buffer view slot
    /// from [`crate::emit::shader::SLOT_TAG_BASES`].
    pub(super) fn load_tag_base_at_slot(&mut self, slot: V) -> (V, V) {
        let c = self.cur;
        let last = self.s.m.i32(crate::emit::shader::SLOT_STRIDES_COUNT - 1);
        let i32t = self.s.t.i32;
        let slot = self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[slot, last]);
        self.s.m.tag(slot, Tag::Clamp);
        let three = self.s.m.i32(3);
        let byte = self.s.m.bin(c, Bin::Shl, slot, three);
        let h = self.s.root_srv_handle(crate::emit::shader::SLOT_TAG_BASES);
        let iu = self.s.m.undef(i32t);
        let mask = self.s.m.i8(3);
        let align = self.s.m.i32(4);
        let r = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[h, byte, iu, mask, align],
        );
        let f0 = self.s.m.extract(c, r, 0);
        let f1 = self.s.m.extract(c, r, 1);
        (self.as_int(f0), self.as_int(f1))
    }

    /// Resolves `[word0, view_offset_bytes]` for a buffer UAV `Source`, where
    /// `word0 & TAG_BASE_MASK` is the buffer's 64 KiB base piece index (`0` if
    /// not tracked) and `word0 >> TAG_ELEM_SHIFT` is the element byte size.
    pub(super) fn tag_source_info(&mut self, src: &Source) -> Result<Option<(V, V)>, Why> {
        match src {
            Source::Built { .. } if self.root_copy.is_some() => Ok(None),
            Source::Built { address, .. } => {
                let Some(rp) = self.x.native.layout.get(address.param).copied() else {
                    return Ok(None);
                };
                if rp.root != RootType::Descriptor {
                    return Ok(None);
                }
                let key = (self.cur_ir, rp.slot);
                if let Some(&pair) = self.root_tag_bases.get(&key) {
                    return Ok(Some(pair));
                }
                let word0 = self.host_word(
                    RootType::Other(crate::emit::shader::USER_ROOT_TAG_BASE),
                    rp.slot,
                    0,
                );
                let view_off = self.host_word(
                    RootType::Other(crate::emit::shader::USER_ROOT_TAG_OFF),
                    rp.slot,
                    0,
                );
                self.root_tag_bases.insert(key, (word0, view_off));
                Ok(Some((word0, view_off)))
            }
            Source::Loaded { load, first } => {
                // `tag_source_info` always runs on the unconditional spine of `self.cur_ir`,
                // so caching by `cur_ir` lets consecutive stores in the same IR block share
                // the same `(word0, view_off)` SSA values across `begin_guarded` splits.
                let key = (self.cur_ir, *load, *first);
                if let Some(&pair) = self.tag_bases.get(&key) {
                    return Ok(Some(pair));
                }
                let slot = self.heap_index(*load, *first, false)?;
                let pair = self.load_tag_base_at_slot(slot);
                self.tag_bases.insert(key, pair);
                Ok(Some(pair))
            }
            Source::Phi { block, args } => {
                let slot = self.descriptor_phi(*block, args, false, 8)?;
                Ok(Some(self.load_tag_base_at_slot(slot)))
            }
            Source::Select { scc, args } => {
                let [
                    Source::Loaded { load: a, first: fa },
                    Source::Loaded { load: b, first: fb },
                ] = args[..]
                else {
                    return Ok(None);
                };
                let cond = match self.get(*scc)? {
                    Val::Bit(x) => x,
                    _ => return Ok(None),
                };
                let set = self.heap_index(a, fa, false)?;
                let clear = self.heap_index(b, fb, false)?;
                let slot = self.s.m.select(self.cur, cond, set, clear);
                Ok(Some(self.load_tag_base_at_slot(slot)))
            }
            Source::Fetched { .. } | Source::Lanes { .. } | Source::LanePhi { .. } => {
                let slot = self.lane_heap_index(src, false)?;
                Ok(Some(self.load_tag_base_at_slot(slot)))
            }
            Source::Constant(_) => Ok(None),
        }
    }

    /// Emits a single clamped monotonic `atomicBinOp.i32` (`UMax`, code 7) of
    /// `stamp` into `SLOT_DIRTY_TAGS[piece]` behind a read-before-atomic filter
    /// (`cur < stamp`) so subsequent warps hitting the same 64 KiB piece skip
    /// the atomic write completely.
    pub(super) fn emit_dirty_tag_store(&mut self, tags: V, stamp: V, piece: V) {
        let c = self.cur;
        let i32t = self.s.t.i32;
        let max_piece = self.s.m.i32(crate::emit::shader::DIRTY_TAGS_COUNT - 1);
        let piece = self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[piece, max_piece]);
        self.s.m.tag(piece, Tag::Clamp);
        let k2 = self.s.m.i32(2);
        let addr = self.s.m.bin(c, Bin::Shl, piece, k2);
        let iu = self.s.m.undef(i32t);
        let mask = self.s.m.i8(1);
        let align = self.s.m.i32(4);
        let cur_r = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[tags, addr, iu, mask, align],
        );
        let cur_f = self.s.m.extract(c, cur_r, 0);
        let cur = self.as_int(cur_f);
        let need = self.s.m.cmp(c, pred::IULT, cur, stamp);
        let g = self.begin_guarded(Some(need));
        let umax = self.s.m.i32(7);
        self.s.op(
            self.cur,
            "atomicBinOp.i32",
            Attr::NoUnwind,
            i32t,
            78,
            &[tags, umax, addr, iu, iu, stamp],
        );
        self.end_guarded(g, &[]);
    }

    /// Emits a Wave32-coalesced dirty-tag update outside pixel shaders (pixel
    /// shaders store directly so helper lanes can never suppress a live pixel's
    /// tag). Used for both head and tail pieces so cross-page writes also avoid
    /// 32-lane redundant L2 UAV traffic.
    fn emit_wave_coalesced_tag(&mut self, tags: V, stamp: V, piece: V) {
        if !self.s.pixel && !self.leader_defer_to.contains_key(&self.cur_ir) {
            let bc = self.cur;
            let i32t = self.s.t.i32;
            let i1t = self.s.t.i1;
            let first_piece = self
                .s
                .op(bc, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[piece]);
            let eq = self.s.m.cmp(bc, pred::EQ, piece, first_piece);
            let all_same = self.s.op(bc, "waveAllTrue", Attr::NoUnwind, i1t, 114, &[eq]);
            let is_first = self.s.op(bc, "waveIsFirstLane", Attr::NoUnwind, i1t, 110, &[]);
            let one_i1 = self.s.m.bool(true);
            let not_same = self.s.m.bin(bc, Bin::Xor, all_same, one_i1);
            let do_store = self.s.m.bin(bc, Bin::Or, is_first, not_same);
            self.s.flags |= flags::WAVE_OPS;
            let inner = self.begin_guarded(Some(do_store));
            self.emit_dirty_tag_store(tags, stamp, piece);
            self.end_guarded(inner, &[]);
        } else {
            self.emit_dirty_tag_store(tags, stamp, piece);
        }
    }

    /// Emits a dirty-tag update for `[byte_in_view, byte_in_view + store_bytes)`
    /// on `(word0, view_off)` under `guard`.
    fn emit_dirty_tag_now(
        &mut self,
        word0: V,
        view_off: V,
        byte_in_view: V,
        store_bytes: u32,
        guard: Option<V>,
        coalesce_tail: bool,
    ) {
        let c = self.cur;
        let base_mask = self.s.m.i32(crate::emit::shader::TAG_BASE_MASK);
        let tag_base = self.s.m.bin(c, Bin::And, word0, base_mask);
        let zero = self.s.m.i32(0);
        let has_tag = self.s.m.cmp(c, pred::NE, tag_base, zero);
        let should_tag = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, has_tag, g),
            None => has_tag,
        };
        let tags = self.s.root_uav_handle(crate::emit::shader::SLOT_DIRTY_TAGS);

        let outer = self.begin_guarded(Some(should_tag));
        let bc = self.cur;
        let byte_in_shadow = self.s.m.bin(bc, Bin::Add, view_off, byte_in_view);
        let k16 = self.s.m.i32(16);
        let rel_piece = self.s.m.bin(bc, Bin::LShr, byte_in_shadow, k16);
        let piece = self.s.m.bin(bc, Bin::Add, tag_base, rel_piece);
        let stamp = self.host_word(RootType::Other(crate::emit::shader::USER_FLIGHT_STAMP), 0, 0);
        // For spans of 5..=65536 bytes, a write crosses into `piece + 1` iff
        // `(byte_in_shadow & 0xFFFF) > (65536 - store_bytes)`. Computing the
        // 1-bit predicate before the wave-coalesced store lets `byte_in_shadow`
        // and `tag_base` die immediately, shrinking VGPR pressure across the
        // branch and avoiding `Add + LShr + Add` on the 99.98% non-crossing path.
        let small_crosses = if (5..=65536).contains(&store_bytes) {
            let low_mask = self.s.m.i32(0xFFFF);
            let low16 = self.s.m.bin(bc, Bin::And, byte_in_shadow, low_mask);
            let limit = self.s.m.i32(65536 - store_bytes);
            Some(self.s.m.cmp(bc, pred::IUGT, low16, limit))
        } else {
            None
        };
        self.emit_wave_coalesced_tag(tags, stamp, piece);
        if let Some(crosses) = small_crosses {
            let tail = self.begin_guarded(Some(crosses));
            let one = self.s.m.i32(1);
            let end_piece = self.s.m.bin(self.cur, Bin::Add, piece, one);
            if coalesce_tail {
                self.emit_wave_coalesced_tag(tags, stamp, end_piece);
            } else {
                self.emit_dirty_tag_store(tags, stamp, end_piece);
            }
            self.end_guarded(tail, &[]);
        } else if store_bytes > 65536 {
            let tc = self.cur;
            let span = self.s.m.i32(store_bytes - 1);
            let end_byte = self.s.m.bin(tc, Bin::Add, byte_in_shadow, span);
            let end_rel = self.s.m.bin(tc, Bin::LShr, end_byte, k16);
            let crosses = self.s.m.cmp(tc, pred::NE, end_rel, rel_piece);
            let tail = self.begin_guarded(Some(crosses));
            let end_piece = self.s.m.bin(self.cur, Bin::Add, tag_base, end_rel);
            if coalesce_tail {
                self.emit_wave_coalesced_tag(tags, stamp, end_piece);
            } else {
                self.emit_dirty_tag_store(tags, stamp, end_piece);
            }
            self.end_guarded(tail, &[]);
        }
        self.end_guarded(outer, &[]);
    }

    /// Reconstructs `byte_in_view` for a coalesced [`PendingDirtyTag`].
    fn materialize_pending_byte(&mut self, tag: &PendingDirtyTag) -> V {
        let c = self.cur;
        match tag.addr {
            PendingTagAddr::Byte(base) => {
                if !tag.merged
                    && let Some(raw) = tag.raw_byte
                {
                    return raw;
                }
                match base {
                    TagBase::Const => self.s.m.i32(tag.min_off),
                    TagBase::Val(v) => {
                        if tag.min_off == 0 {
                            v
                        } else {
                            let k = self.s.m.i32(tag.min_off);
                            self.s.m.bin(c, Bin::Add, v, k)
                        }
                    }
                    TagBase::Scaled(idx, stride) => {
                        let scaled = if stride == 1 {
                            idx
                        } else if stride.is_power_of_two() {
                            let sh = self.s.m.i32(stride.trailing_zeros());
                            self.s.m.bin(c, Bin::Shl, idx, sh)
                        } else {
                            let s = self.s.m.i32(stride);
                            self.s.m.bin(c, Bin::Mul, idx, s)
                        };
                        if tag.min_off == 0 {
                            scaled
                        } else {
                            let k = self.s.m.i32(tag.min_off);
                            self.s.m.bin(c, Bin::Add, scaled, k)
                        }
                    }
                }
            }
            PendingTagAddr::Elem(idx) => match idx {
                Some(idx) => {
                    let sh = self.s.m.i32(crate::emit::shader::TAG_ELEM_SHIFT);
                    let elem = self.s.m.bin(c, Bin::LShr, tag.word0, sh);
                    self.s.m.bin(c, Bin::Mul, idx, elem)
                }
                None => self.s.m.i32(0),
            },
        }
    }

    /// Flushes all buffered intra-block dirty-page tags accumulated in the
    /// current IR block. Must be called before any pixel `discard` and before
    /// finishing the IR block (`self.tail[b]` / `self.exit(b)`).
    pub(super) fn flush_dirty_tags(&mut self) {
        if self.pending_tags.is_empty() {
            return;
        }
        let pending = std::mem::take(&mut self.pending_tags);
        for tag in pending {
            let byte_in_view = self.materialize_pending_byte(&tag);
            let span = tag.max_end.saturating_sub(tag.min_off).max(1);
            self.emit_dirty_tag_now(tag.word0, tag.view_off, byte_in_view, span, tag.guard, true);
        }
    }

    /// Instruments a buffer UAV store/atomic to record the monotonic flight
    /// stamp into [`crate::emit::shader::SLOT_DIRTY_TAGS`] for the touched 64 KiB
    /// piece(s). Under [`write_tag_lean`], consecutive stores in the same IR
    /// block sharing `(buffer, guard, base_address)` within a 64 KiB span merge
    /// into one dirty-tag emission flushed at block end (or before discard).
    pub(super) fn emit_dirty_tag(
        &mut self,
        src: &Source,
        byte_off: Option<V>,
        elem_index: Option<V>,
        store_bytes: u32,
        guard: Option<V>,
    ) -> Result<(), Why> {
        if !self.write_tag {
            return Ok(());
        }
        // Inside a single-leader diamond (`if (lane == first) { atomic }`), defer
        // constant-offset buffer dirty-tags to the immediate post-merge block so
        // the leader block stays a branch-free 2-way diamond before
        // `WaveReadLaneFirst` (preventing SM86 ITS multi-exit reconvergence loss).
        if guard.is_none()
            && elem_index.is_none()
            && let Some(&merge) = self.leader_defer_to.get(&self.cur_ir)
        {
            let const_off = match byte_off {
                None => Some(0u32),
                Some(b) => match self.s.m.decompose_tag_offset(b) {
                    (TagBase::Const, off) => Some(off),
                    _ => None,
                },
            };
            let src_dom = match src {
                Source::Loaded { load, .. } => Self::dominates_block(&self.idom, load.0, merge),
                Source::Built { .. } => true,
                _ => false,
            };
            if let Some(off) = const_off
                && src_dom
            {
                self.deferred_leader_tags
                    .entry(merge)
                    .or_default()
                    .push((src.clone(), off, store_bytes));
                return Ok(());
            }
        }
        let Some((word0, view_off)) = self.tag_source_info(src)? else {
            return Ok(());
        };
        if !write_tag_lean() {
            let c = self.cur;
            let zero = self.s.m.i32(0);
            let byte_in_view = match byte_off {
                Some(b) => b,
                None => match elem_index {
                    Some(idx) => {
                        let sh = self.s.m.i32(crate::emit::shader::TAG_ELEM_SHIFT);
                        let elem = self.s.m.bin(c, Bin::LShr, word0, sh);
                        self.s.m.bin(c, Bin::Mul, idx, elem)
                    }
                    None => zero,
                },
            };
            self.emit_dirty_tag_now(word0, view_off, byte_in_view, store_bytes, guard, false);
            return Ok(());
        }

        let (addr, min_off, max_end) = match byte_off {
            Some(b) => {
                let (base, off) = self.s.m.decompose_tag_offset(b);
                (PendingTagAddr::Byte(base), off, off.saturating_add(store_bytes))
            }
            None => (PendingTagAddr::Elem(elem_index), 0, store_bytes),
        };
        // Maximum span guaranteed to be covered completely by start_piece + end_piece
        // with zero intermediate 64 KiB pages skipped.
        const MAX_COALESCED_SPAN: u32 = 65_536;
        for existing in &mut self.pending_tags {
            if existing.word0 == word0
                && existing.view_off == view_off
                && existing.guard == guard
                && existing.addr == addr
            {
                let new_min = existing.min_off.min(min_off);
                let new_max = existing.max_end.max(max_end);
                if new_max.saturating_sub(new_min) <= MAX_COALESCED_SPAN {
                    existing.min_off = new_min;
                    existing.max_end = new_max;
                    existing.merged = true;
                    return Ok(());
                }
            }
        }
        self.pending_tags.push(PendingDirtyTag {
            word0,
            view_off,
            guard,
            addr,
            raw_byte: byte_off,
            min_off,
            max_end,
            merged: false,
        });
        Ok(())
    }
}
