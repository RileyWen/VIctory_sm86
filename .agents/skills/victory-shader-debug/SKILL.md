---
name: victory-shader-debug
description: >-
  Extract GTA6 .cdxil shaders from known-shaders.bin, disassemble RDNA2 ISA,
  translate and validate DXIL/D3D12 PSOs under exact gameplay switches, inspect
  emitted DXIL IR via dxc -dumpbin, and run RTX 3080 wave64 hardware tests. Use
  when debugging rendering artifacts, Wave64/SM86 ITS issues, VICTORY_WRITE_TAG,
  or VICTORY_VIRTUAL_BUF_SRV shader lowering in victory-shader.
---

# VIctory_sm86 Shader Debugging & Verification Runbook

## 1. Extract GTA6 `.cdxil` Shaders from `known-shaders.bin`

Named shader containers live in `D:\repos\VIctory_sm86-data\cache\pipelines\known-shaders.bin`.
Extract matching `DXBC` containers by substring (e.g. `CS_TransmissionVolumetrics_GenerateTiles`):

```powershell
python -c "
import pathlib, struct
data = pathlib.Path(r'D:\repos\VIctory_sm86-data\cache\pipelines\known-shaders.bin').read_bytes()
out = pathlib.Path(r'<scratch_dir>'); out.mkdir(parents=True, exist_ok=True)
target = b'CS_TransmissionVolumetrics_GenerateTiles'
pos = 0
while (idx := data.find(b'DXBC', pos)) >= 0 and idx + 28 <= len(data):
    sz = struct.unpack_from('<I', data, idx + 24)[0]
    if 32 <= sz <= 4_000_000 and idx + sz <= len(data):
        chunk = data[idx:idx+sz]
        if target in chunk:
            (out / f'{target.decode()}_{idx:x}.cdxil').write_bytes(chunk)
        pos = idx + sz
    else:
        pos = idx + 4
"
```

- Disassemble console RDNA2 ISA: `.\target\dist\victory.exe shader-info --disasm <file.cdxil>`

## 2. Translate, Validate (`dxil.dll`), and Compile Live D3D12 PSO

Always test with **real gameplay switches** (not defaults alone):

```powershell
$env:VICTORY_HOST_WAVE = '32'
$env:VICTORY_WAVE_WHY = '1'
$env:VICTORY_EARLY_DEPTH = '1'
$env:VICTORY_WRITE_TAG = '1'
$env:VICTORY_VIRTUAL_BUF_SRV = '1'
.\target\dist\victory.exe translate --validate --pipelines <file.cdxil>
```

Confirm:
- `WAVE64-LOCAL-NATIVE32 active=true ...` (for zero-LDS allocation-idiom compute shaders)
- `1 emitted of 1 compute programs; 1 validated, 1 pipelines`

## 3. Dump & Audit Emitted DXIL IR (`dxc -dumpbin`)

Translate into a temporary `VICTORY_CACHE_DIR`, extract the embedded `DXBC` blob, and disassemble with Windows SDK `dxc.exe`:

```powershell
$tmp = '<scratch_dir>\tmp_cache'
if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }
$env:VICTORY_CACHE_DIR = $tmp
$env:VICTORY_WAVE_WHY = $null
.\target\dist\victory.exe shaders <file.cdxil> | Out-Null
$f = Get-ChildItem $tmp -Recurse -File | Sort-Object Length -Descending | Select-Object -First 1
$bytes = [System.IO.File]::ReadAllBytes($f.FullName)
for ($i = 0; $i -lt $bytes.Length - 4; $i++) {
    if ($bytes[$i] -eq 0x44 -and $bytes[$i+1] -eq 0x58 -and $bytes[$i+2] -eq 0x42 -and $bytes[$i+3] -eq 0x43) { $off = $i; break }
}
$sz = [BitConverter]::ToUInt32($bytes, $off + 24)
$dxil = New-Object byte[] $sz
[Array]::Copy($bytes, $off, $dxil, 0, $sz)
[System.IO.File]::WriteAllBytes('<scratch_dir>\out.dxil', $dxil)
& 'C:\Program Files (x86)\Windows Kits\10\bin\10.0.22621.0\x64\dxc.exe' -dumpbin '<scratch_dir>\out.dxil' > '<scratch_dir>\out.ll'
```

Key audit checks on `out.ll`:
- `addrspace(3)` (`@lds`), `dx.op.barrier`, and `atomicrmw` counts (`0` expected for `local_native32`).
- Every leader-only `atomicBinOp` block has **zero** `write_tag` branches inside it and merges via a **strict 2-predecessor diamond** before `dx.op.waveReadLaneFirst`.
- `s_ff1`, `s_bcnt1`, and `v_mbcnt` share the same in-block `dx.op.waveActiveBallot(i1 true)` mask.

## 4. Real-Hardware Unit Tests (`victory-shader`)

```powershell
cargo test -p victory-shader --lib emit::wave64_tests:: -- --nocapture
cargo check -p victory-shader -p victory-gpu -p victory-hle --tests
```

- Note: 3 pre-existing Geometry/Barycentric tests (`emit::barycentric_tests::first_half_values_render_on_hardware_and_warp`, `emit::rect::tests::*`) fail on Win10 SDK `dxil.dll` due to PSV0 version mismatch and are unrelated to Compute/Wave64 changes.
- Always include a `WRITE_TAG_FOR_TESTS = Some(true)` validation path when testing Wave32 compute lowering.

## 5. Shader & Pipeline Cache Rules

- `VICTORY_EARLY_DEPTH=1`, `VICTORY_WRITE_TAG=1`, and `VICTORY_VIRTUAL_BUF_SRV=1` are part of the shader cache fingerprint; `VICTORY_VIRTUAL_BUF_SRV=1` also uses isolated `host-pipelines-vbuf.bin` (instead of `host-pipelines.bin`).
- `.\target\dist\victory.exe warm --used --library --jobs 8` automatically applies all default optimal switches (including `VICTORY_VIRTUAL_BUF_SRV=1`) and rebuilds only invalidated fingerprints.
