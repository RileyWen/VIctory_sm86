---
name: victory-perf-bench
description: >-
  Run targeted unit tests, build the dist binary, and perform bucketed GTA6 log
  comparisons for VIctory_sm86 CPU performance optimization work. Use when
  verifying GPU/HLE changes, rebuilding victory.exe, or analyzing gameplay logs
  in D:\repos\VIctory_sm86-data\logs\.
---

# VIctory_sm86 Verification & Performance Benchmarking

## 1. Targeted Unit Tests (Windows 10)

Run all 4 core suites and require **0 compiler warnings**:

```powershell
cargo test -p victory-gpu --lib watch:: -- --test-threads=1
cargo test -p victory-gpu --lib shadow:: -- --skip land_tests --skip merge_tests::a_put_waits
cargo test -p victory-gpu --lib draw::
cargo test -p victory-hle --lib xmem:: -- --test-threads=1
```

- `land_tests` and `merge_tests::a_put_waits` require Agility SDK `D3D12Core.dll` and are skipped on Win10.
- `watch::` and `xmem::` mutate process-global memory/guard state and must run with `--test-threads=1`.
- If `apps/victory` changed, also run `cargo test -p victory --test warm_recipes`.

## 2. Build Release Distribution

```powershell
.\scripts\build-dist.ps1
```

- Output: `target\dist\victory.exe` (must finish with **0 warnings**).
- If replacing `victory.exe` fails with `os error 5` (Access Denied), check `Get-Process victory` — the game or `victory warm` is still running.

## 3. Warmup & Gameplay Launch Commands

All optimal switches (including `VICTORY_VIRTUAL_BUF_SRV=1`) are default-on:

- **Warmup** (only needed after `victory-shader` or driver changes):
  ```powershell
  .\target\dist\victory.exe warm --used --library --jobs 8
  ```
- **Launch GTA6** (Mode 1: Series X 1440p + DLSS Quality + FrameGen 2x):
  ```powershell
  .\scripts\play-framegen.ps1
  ```
- Note: F1 in-game menu saves overrides into `victory-settings.txt`; delete it to reset to pure defaults.

## 4. Bucketed Log Analysis (`D:\repos\VIctory_sm86-data\logs\`)

When comparing runs:
1. Exclude any 5-second block containing `"first bind pipeline="` or `"compiled "`.
2. Bucket clean gameplay blocks (`calls >= 20000`, `fps > 2.0`) by `list calls translated`:
   `20k-30k`, `30k-38k`, `38k-46k`, `46k+`.
3. Always report all key CPU counters side-by-side:
   - `FPS`, `ms/frame`, `p95`
   - `preparing`, `copies (ms & MB)`, `refreshes (ms, count, wide)`, `card_before take`
   - `descriptor records`: `changed heap pages`, `MB read`, `ms` (catches guard-rest regressions immediately!)
   - `GetWriteWatch` (`calls`, `groups`, `ms`, `dirty 4K`) & `VirtualProtect` (`calls`, `ms`, `fault/prot/alias/unguard`)
   - `list calls translated`: `thin ms` and `us/c`
