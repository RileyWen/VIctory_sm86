use super::*;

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
                Ok(Some((word0, view_off)))
            }
            Source::Loaded { load, first } => {
                let key = (self.cur, *load, *first);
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
    /// `stamp` into `SLOT_DIRTY_TAGS[piece]` behind an L2-cached read-before-atomic
    /// filter (`cur < stamp`) so subsequent warps hitting the same 64 KiB piece
    /// skip the atomic write completely.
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

    /// Instruments a buffer UAV store/atomic to record the monotonic flight
    /// stamp into [`crate::emit::shader::SLOT_DIRTY_TAGS`] for the touched 64 KiB
    /// piece(s). Uses Wave32 coalescing outside pixel shaders (pixel shaders
    /// store directly so helper lanes can never suppress a live pixel's tag).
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
        let Some((word0, view_off)) = self.tag_source_info(src)? else {
            return Ok(());
        };
        let c = self.cur;
        let i32t = self.s.t.i32;
        let i1t = self.s.t.i1;
        let base_mask = self.s.m.i32(crate::emit::shader::TAG_BASE_MASK);
        let tag_base = self.s.m.bin(c, Bin::And, word0, base_mask);
        let zero = self.s.m.i32(0);
        let has_tag = self.s.m.cmp(c, pred::NE, tag_base, zero);
        let should_tag = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, has_tag, g),
            None => has_tag,
        };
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
        let byte_in_shadow = self.s.m.bin(c, Bin::Add, view_off, byte_in_view);
        let k16 = self.s.m.i32(16);
        let rel_piece = self.s.m.bin(c, Bin::LShr, byte_in_shadow, k16);
        let piece = self.s.m.bin(c, Bin::Add, tag_base, rel_piece);
        let stamp = self.host_word(RootType::Other(crate::emit::shader::USER_FLIGHT_STAMP), 0, 0);
        let tags = self.s.root_uav_handle(crate::emit::shader::SLOT_DIRTY_TAGS);

        let outer = self.begin_guarded(Some(should_tag));
        if !self.s.pixel {
            let bc = self.cur;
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
        if store_bytes > 4 {
            let bc = self.cur;
            let span = self.s.m.i32(store_bytes - 1);
            let end_byte = self.s.m.bin(bc, Bin::Add, byte_in_shadow, span);
            let end_rel = self.s.m.bin(bc, Bin::LShr, end_byte, k16);
            let end_piece = self.s.m.bin(bc, Bin::Add, tag_base, end_rel);
            let crosses = self.s.m.cmp(bc, pred::NE, end_piece, piece);
            let tail = self.begin_guarded(Some(crosses));
            self.emit_dirty_tag_store(tags, stamp, end_piece);
            self.end_guarded(tail, &[]);
        }
        self.end_guarded(outer, &[]);
        Ok(())
    }

}
