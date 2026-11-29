# Build the published binary: the `dist` profile (fat LTO, one code unit) and
# the x86-64-v3 instruction set, which the title's own code needs anyway
# (AVX2, FMA and BMI instructions are in its executable). Minutes to build;
# the everyday `cargo build --release` stays as it is.
#
#   .\scripts\build-dist.ps1
#
# The binary lands in target\dist\victory.exe, beside the same add-ons a
# release build looks for (version.dll, dlssg_sm86.ini, dlssg_sm86\).
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
Push-Location $repo
try {
    $env:RUSTFLAGS = "-C target-cpu=x86-64-v3"
    cargo build --profile dist --locked -p victory
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Host "Built $repo\target\dist\victory.exe"
} finally {
    Pop-Location
}
