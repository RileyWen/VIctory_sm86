# VIctory_sm86 Performance Optimization Guidelines & Lessons Learned

Target testbed: Windows 10, i7-8700 (6C/12T, **CPU-bound**), RTX 3080 20 GiB (SM86), running GTA6 (`game_scarlett_master.exe`).

## Proven Red Lines (DO NOT REGRESS)

1. **Never enable multi-frame or long guard resting by default (`watch/guard.rs`)**:
   - `VICTORY_GUARD_HOT` and `VICTORY_GUARD_HOT_FRAMES` **must remain `0` (off) by default**, and `VICTORY_GUARD_REST` **must stay short (`3 ms`)**.
   - **Why (measured `024253.log` vs `004006.log`)**: Any resting (unprotected) 64 KiB block stays out of `g.clean` and is reported dirty on **every** `guard()` call (15–39×/frame across `descriptor::heap_sync`, `Shadow::refresh`, and `card_before`). Enabling 1–4 frame hot-rest caused descriptor-heap scans to jump **10.2×** (`298 → 3057 pages/frame`, `18.7 → 191.1 MB`, `+36.5 ms/frame`) and buffer copies/refreshes to jump **7.0×** (`29.7 → 209.0 MB`, `+64.8 ms/frame`), starving `thin` threads (`6.38 → 11.9 us/c`). Never pay **+100 ms/frame** of CPU bandwidth to chase an `~8 ms/frame` `VirtualProtect` budget.
   - Never feed non-fault writes (`writing()`, `title_memory_written()`) into `Guards::opened`.

2. **Never batch `VirtualProtect` blindly across multi-block runs (`watch/guard.rs: protect_here`)**:
   - Windows `VirtualProtect` across mixed committed / placeholder / `soft_runs` spans fails and leaves blocks misclassified or unguarded.
   - **Why (measured Wave 1 `231612.log`)**: Caused GTA6 palm tree textures to stay permanently unloaded AND regressed `VirtualProtect` by `+0.5 ms/frame`. Keep exact per-block `uncommitted_end` / `absent` / `held` / `soft_runs` semantics (optimize lookup via monotonic cursor `O(B + |soft|)` and `Blocks::all_in` 64-bit word masks instead).

3. **Strict memory, lock, & Read-vs-Write invariants (no paper optimizations on hot paths)**:
   - **Never trade global write-lock amplification for nanosecond lock-free L1 reads**: Module B's `JournalChunk::range_clean_since` checks even a 174 MiB heap in ~30–50 ns of lock-free L1 sequential `u64` loads. Adding a global `ActiveShadowIndex` / `SHADOW_STAMPS` push-stamping table inside `JOURNAL.write()` (2,500+ dirty pages/frame + `Shadow::new`/`Drop` write locks) regressed `refreshes` (`21.2 → 24.0 ms`), `desc`, and `thin` (`030101.log`).
   - **Never add small fixed-slot caches that thrash on fragmented command lists (`draw/mod.rs`)**: GTA6 records ~206 short lists/frame (20–35 draws each) touching >4–8 distinct buffers. Adding `ShadowPinCache` (4–8 slots) and per-draw VB/IB dirty-mask state machines caused double TLS scans + `Arc` eviction thrashing, regressing `thin` from `5.46–5.54 → 6.02–6.38 us/c` (8-slot W2 `004006.log`) → `7.75–8.27 us/c` (4-slot W3 `030101.log`) and starving 6-core `land` by `+5–9 ms` and `under` by `+2–3.5 ms`.
   - **Never hook `XMemVirtualAlloc` / `upload::reserve` into `REGIONS.write()` (`watch/regions.rs`)**: Lazy `RegionCache` already eliminates steady-state `GetWriteWatch` split failures (~214 calls/frame is the reservation/hole floor). Proactive hooks added `REGIONS.write()` contention and overwrote `verified_watched` back to `false`, regressing `GetWriteWatch` (`9.7 → 11.3 ms`) and `ww_find` (`1.0 → 1.4 ms`) with zero call reduction (`214 → 219`).
   - **Never store `Arc<Shadow>`** in global indices or TLS (prevents VRAM retention / `VBufPool` starvation).
   - **Never re-enable GPU `card_pass` hash compare under `VICTORY_WRITE_TAG=1` for individual zero-diff buffers (`host/card_sync.rs`)**: Even with an idle GPU, promoting zero-diff buffers back to GPU `card_pass` (`214751.log` vs `205904.log`) forced ~91 extra D3D12 `check` command lists/frame on CPU (`card` `+1.6–2.3 ms`, `card_done` `0.80 → 1.57 ms`), costing more CPU (`+2.4–3.3 ms`) than AVX2 `safecopy::differ` saved (`-1.3 to -2.7 ms` across 2 threads).
   - **Never replace `wide_chunks` wait-free `fetch_add(chunk)` with a `compare_exchange_weak` CAS-loop head claimer or add redundant pre-LPT sort/coalesce passes (`shadow/wide.rs`, `host/batch.rs`)**: `front_spans_into` already deduplicates `front_spans` per `Shadow`; adding `coalesce_refresh_spans` + `claim_lpt` (1-by-1 CAS loop over `threads * 2` head items across all `wide_chunks`/`wide_each` callers) caused cross-core cache-line contention on 6C/12T and regressed every bucket (`221642.log` vs `205904.log`: `46k+` `refreshes` `27.1 → 30.3 ms`, `copies` `28.4 → 32.8 ms`, `thin` `4.87 → 5.26 us/c`, `30k-38k` `thin` `5.69 → 6.45 us/c`).

4. **Zero-allocation `draw::State::reset()` (`draw/mod.rs`)**:
   - `State::reset()` runs **200+ times/frame**. Never use `*self = State::default()` (causes ~2,000 heap alloc/frees per frame). Reuse container capacities in-place with **4× hysteresis shrink caps** and bitmask-sparse array clearing (`vb_touched_mask`), while keeping `State` itself lean (no extra VB/IB view mirrors or `ShadowPinCache`).

5. **Long-run anti-thrashing (open-world roaming stability)**:
   - Prefer **hysteresis thresholds (2×–4×)** over hard per-insert pruning/truncation (`Guards::opened`, `RegionCache::entries`, `State` containers) to prevent sawtooth CPU spikes.
   - Do **not** free `JournalChunk::parts` whenever `has_parts == 0`; alternating partial/whole writes under `JOURNAL.write()` would cause malloc/free ping-pong.
   - `RegionCache` compaction must preserve `verified_watched` entries and drop only unverified/unwatchable lazy fragments instead of hard-clearing at 4096.

6. **SM86 Native Wave32 (`local_native32`) & `VICTORY_WRITE_TAG=1` invariants (`crates/victory-shader/`)**:
   - **Never emit `write_tag` branches or nested wave ops inside a single-leader atomic block (`if (lane == first) { atomic }`)** before a post-merge `WaveReadLaneFirst`: the resulting multi-exit CFG breaks NVIDIA SM86 ITS reconvergence (caused an `8×4`-tile horizontal dark strip around local lights in `CS_TransmissionVolumetrics_GenerateTiles`). Always defer constant-offset dirty tags out of `leader_defer_to` blocks to `B_merge` after `WaveReadLaneFirst`, and suppress wave-coalescing inside leader-only blocks.
   - In `local_native32`, always take `waveActiveBallot(true)` **once inside the active executing block** (`m == reach[cur_ir]`) and reuse that dominating ballot (loop-free `idom` chain) across `s_ff1`, `s_bcnt1`, and `v_mbcnt` so leader, count, and rank stay self-consistent under arbitrary SM86 ITS sub-warp splits.
   - Allow per-host-warp `st.host_wide` loops in `local_native32` (`!console_wide`, not `st.wide.is_empty()`), and scope prioritized direct `wave_local` in `emit/mod.rs` to zero-LDS compute shaders (`cs.lds_bytes() == 0`) so LDS-bearing shaders (e.g. `CS_Tiling_Generate_Water`) stay on their verified paths.
   - **Always verify shader edits with full gameplay switches** (`VICTORY_HOST_WAVE=32`, `VICTORY_EARLY_DEPTH=1`, `VICTORY_WRITE_TAG=1`, `VICTORY_VIRTUAL_BUF_SRV=1`) via `dxc -dumpbin` + `victory.exe translate --validate --pipelines`; default unit tests run with `VICTORY_WRITE_TAG=0` and `VICTORY_VIRTUAL_BUF_SRV=0`.

## Default Optimal Configuration & Engineering Hygiene

- **`VICTORY_VIRTUAL_BUF_SRV=1`** is default-on across `apps/victory/src/warm.rs`, `apps/victory/src/play.rs`, and `scripts/play-VIctory_sm86.ps1` (do not revert unless bisecting).
- **Zero compiler warnings**: Both `cargo check -p victory-shader -p victory-gpu -p victory-hle --tests` and `.\scripts\build-dist.ps1` must finish with **0 warnings**.
- **Fair benchmarking**: Always compare GTA6 logs **bucketed by `list calls`** (`30k-38k`, `38k-46k`, `46k+`) with PSO-compile blocks excluded; never compare raw overall FPS across different scenes.
- **Git hygiene**: Never stage `.codegraph/` or game assets. Always inspect `git status --short` first; when another session has concurrent edits in the repo, stage explicit file paths (`git add <our-files>`) instead of `git add -u`.
