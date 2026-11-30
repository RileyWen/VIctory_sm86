# Analyze and symbolize a VICTORY_PROFILE capture against victory.exe + victory.pdb.
# Usage:
#   .\scripts\analyze-profile.ps1 -ProfilePath D:\repos\VIctory_sm86-data\logs\profile.txt
#   .\scripts\analyze-profile.ps1 -ProfilePath ... -ExePath .\target\dist\victory.exe -Top 25
param(
    [Parameter(Mandatory = $true)]
    [string]$ProfilePath,
    [string]$ExePath = '',
    [int]$Top = 20
)

$ErrorActionPreference = 'Stop'

$repo = Split-Path -Parent $PSScriptRoot
if (-not $ExePath) {
    $ExePath = Join-Path $repo 'target\dist\victory.exe'
}
$ExePath = (Resolve-Path $ExePath).Path
$ProfilePath = (Resolve-Path $ProfilePath).Path
$PdbDir = Split-Path -Parent $ExePath

Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
using System.Text;

public static class VictoryDbgHelp {
    public const uint SYMOPT_UNDNAME = 0x00000002;
    public const uint SYMOPT_DEFERRED_LOADS = 0x00000004;
    public const uint SYMOPT_LOAD_LINES = 0x00000010;
    public const uint SYMOPT_FAIL_CRITICAL_ERRORS = 0x00000200;

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    public struct SYMBOL_INFOW {
        public uint SizeOfStruct;
        public uint TypeIndex;
        public ulong Reserved1;
        public ulong Reserved2;
        public uint Index;
        public uint Size;
        public ulong ModBase;
        public uint Flags;
        public ulong Value;
        public ulong Address;
        public uint Register;
        public uint Scope;
        public uint Tag;
        public uint NameLen;
        public uint MaxNameLen;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 1024)]
        public string Name;
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    public struct IMAGEHLP_LINEW64 {
        public uint SizeOfStruct;
        public IntPtr Key;
        public uint LineNumber;
        public IntPtr FileName;
        public ulong Address;
    }

    [DllImport("dbghelp.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    public static extern uint SymSetOptions(uint SymOptions);

    [DllImport("dbghelp.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    public static extern bool SymInitializeW(IntPtr hProcess, string UserSearchPath, bool fInvadeProcess);

    [DllImport("dbghelp.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    public static extern ulong SymLoadModuleExW(
        IntPtr hProcess, IntPtr hFile, string ImageName, string ModuleName,
        ulong BaseOfDll, uint DllSize, IntPtr Data, uint Flags);

    [DllImport("dbghelp.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    public static extern bool SymFromAddrW(
        IntPtr hProcess, ulong Address, out ulong Displacement, ref SYMBOL_INFOW Symbol);

    [DllImport("dbghelp.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    public static extern bool SymGetLineFromAddrW64(
        IntPtr hProcess, ulong qwAddr, out uint pdwDisplacement, ref IMAGEHLP_LINEW64 Line64);

    [DllImport("dbghelp.dll", SetLastError = true)]
    public static extern bool SymCleanup(IntPtr hProcess);

    private static IntPtr _proc = new IntPtr(0x1337);
    private static ulong _base = 0x140000000UL;
    private static bool _ready = false;

    public static bool Init(string exePath, string searchPath) {
        SymSetOptions(SYMOPT_UNDNAME | SYMOPT_LOAD_LINES | SYMOPT_FAIL_CRITICAL_ERRORS);
        if (!SymInitializeW(_proc, searchPath, false)) return false;
        ulong loaded = SymLoadModuleExW(_proc, IntPtr.Zero, exePath, "victory.exe", _base, 0, IntPtr.Zero, 0);
        if (loaded == 0) {
            SymCleanup(_proc);
            return false;
        }
        _base = loaded;
        _ready = true;
        return true;
    }

    public static string Resolve(ulong rva) {
        if (!_ready) return string.Format("victory.exe+0x{0:x}", rva);
        ulong addr = _base + rva;
        var sym = new SYMBOL_INFOW();
        sym.SizeOfStruct = 88;
        sym.MaxNameLen = 1024;
        ulong disp = 0;
        string name = null;
        if (SymFromAddrW(_proc, addr, out disp, ref sym) && !string.IsNullOrEmpty(sym.Name)) {
            name = sym.Name;
        } else {
            name = string.Format("victory.exe+0x{0:x}", rva);
        }
        var line = new IMAGEHLP_LINEW64();
        line.SizeOfStruct = (uint)Marshal.SizeOf(typeof(IMAGEHLP_LINEW64));
        uint lineDisp = 0;
        if (SymGetLineFromAddrW64(_proc, addr, out lineDisp, ref line) && line.FileName != IntPtr.Zero) {
            string file = Marshal.PtrToStringUni(line.FileName);
            int idx = file.LastIndexOf('\\');
            if (idx >= 0) file = file.Substring(idx + 1);
            return string.Format("{0} ({1}:{2})", name, file, line.LineNumber);
        }
        return name;
    }

    public static void Shutdown() {
        if (_ready) {
            SymCleanup(_proc);
            _ready = false;
        }
    }
}
"@

$symReady = [VictoryDbgHelp]::Init($ExePath, $PdbDir)
if (-not $symReady) {
    Write-Warning "Failed to load symbols from $ExePath (PDB in $PdbDir). Falling back to raw RVAs."
}

$symCache = @{}
function Resolve-Frame([string]$frame) {
    if ($symCache.ContainsKey($frame)) { return $symCache[$frame] }
    $resolved = $frame
    if ($frame -match '^victory\.exe\+0x([0-9a-fA-F]+)$') {
        $rva = [Convert]::ToUInt64($Matches[1], 16)
        $resolved = [VictoryDbgHelp]::Resolve($rva)
    }
    $symCache[$frame] = $resolved
    return $resolved
}

function Strip-Line([string]$sym) {
    return ($sym -replace '\s+\([^)]+:\d+\)$', '')
}

$rounds = 0
$threads = @{}
$stacks = New-Object System.Collections.Generic.List[object]

try {
    foreach ($line in [System.IO.File]::ReadLines($ProfilePath)) {
        if ($line.StartsWith('rounds ')) {
            $rounds = [uint64]$line.Substring(7)
        } elseif ($line.StartsWith('thread ')) {
            $parts = $line.Split(' ', 6)
            if ($parts.Length -ge 5) {
                $tid = $parts[1]
                $threads[$tid] = [PSCustomObject]@{
                    Id      = $tid
                    Start   = $parts[2]
                    CpuMs   = [uint64]$parts[3]
                    Samples = [uint64]$parts[4]
                    Name    = if ($parts.Length -ge 6) { $parts[5] } else { '' }
                }
            }
        } elseif ($line.StartsWith('stack ')) {
            $parts = $line.Split(' ', 5)
            if ($parts.Length -eq 5) {
                $frames = $parts[4].TrimEnd(';').Split(';') | Where-Object { $_ -ne '' }
                $stacks.Add([PSCustomObject]@{
                    Tid    = $parts[1]
                    Phase  = [uint32]$parts[2]
                    Count  = [uint64]$parts[3]
                    Frames = $frames
                })
            }
        }
    }

    Write-Host "=== Profile Summary: $ProfilePath ==="
    Write-Host "Rounds: $rounds | Threads: $($threads.Count) | Unique Stacks: $($stacks.Count) | Symbols: $symReady"
    Write-Host ""
    Write-Host "=== Top Threads by CPU Time ==="
    $threads.Values | Sort-Object CpuMs -Descending | Select-Object -First 25 |
        Format-Table Id, CpuMs, Samples, Name, Start -AutoSize | Out-String | Write-Host

    # Classify threads into logical groups.
    $submitTids = New-Object System.Collections.Generic.HashSet[string]
    foreach ($s in $stacks) {
        foreach ($f in $s.Frames) {
            if ($f.StartsWith('victory.exe+')) {
                $r = Resolve-Frame $f
                if ($r -match 'victory_gpu::host::.*submit|card_before|refresh_front|run_deferred') {
                    [void]$submitTids.Add($s.Tid)
                    break
                }
            }
        }
    }

    function Show-Group([string]$title, [scriptblock]$filter) {
        $selfAll = @{}
        $selfVictory = @{}
        $inclVictory = @{}
        $totalSamples = [uint64]0
        $activeVictorySamples = [uint64]0

        foreach ($s in $stacks) {
            $t = $threads[$s.Tid]
            if (-not (& $filter $s $t)) { continue }
            $c = $s.Count
            $totalSamples += $c
            if ($s.Frames.Count -eq 0) { continue }

            $leaf = Resolve-Frame $s.Frames[0]
            $selfAll[$leaf] = ($selfAll[$leaf] + $c)

            # Skip OS idle waits when ranking active CPU work in victory.exe.
            $isWait = $leaf -match '^(ntdll|win32u)\.dll\+'
            if (-not $isWait) {
                foreach ($f in $s.Frames) {
                    if ($f.StartsWith('victory.exe+')) {
                        $rv = Resolve-Frame $f
                        $selfVictory[$rv] = ($selfVictory[$rv] + $c)
                        $activeVictorySamples += $c
                        break
                    }
                }
            }

            $seen = New-Object System.Collections.Generic.HashSet[string]
            foreach ($f in $s.Frames) {
                if ($f.StartsWith('victory.exe+')) {
                    $fn = Strip-Line (Resolve-Frame $f)
                    if ($seen.Add($fn)) {
                        $inclVictory[$fn] = ($inclVictory[$fn] + $c)
                    }
                }
            }
        }

        Write-Host "========================================================================"
        Write-Host "$title (total samples=$totalSamples, active victory samples=$activeVictorySamples)"
        Write-Host "------------------------------------------------------------------------"
        if ($totalSamples -eq 0) {
            Write-Host "  (no samples)"
            return
        }

        Write-Host "-- Top Inclusive victory.exe Functions --"
        $inclVictory.GetEnumerator() | Sort-Object Value -Descending | Select-Object -First $Top | ForEach-Object {
            $pct = 100.0 * $_.Value / $totalSamples
            "{0,6:F1}% ({1,6})  {2}" -f $pct, $_.Value, $_.Key
        } | Write-Host

        Write-Host "-- Top Self (Innermost Active victory.exe Frame) --"
        $denom = if ($activeVictorySamples -gt 0) { $activeVictorySamples } else { $totalSamples }
        $selfVictory.GetEnumerator() | Sort-Object Value -Descending | Select-Object -First $Top | ForEach-Object {
            $pct = 100.0 * $_.Value / $denom
            "{0,6:F1}% ({1,6})  {2}" -f $pct, $_.Value, $_.Key
        } | Write-Host
    }

    Show-Group "1. Submitting Thread (refreshes / card_copy / watch / lists' steps)" {
        param($s, $t) $submitTids.Contains($s.Tid)
    }
    Show-Group "2. VICTORY_THIN Worker Threads (victory-thin-*)" {
        param($s, $t) $t -and $t.Name -like 'victory-thin*'
    }
    Show-Group "3. Wide Refresh & Copy Pool (victory-wide-*)" {
        param($s, $t) $t -and $t.Name -like 'victory-wide*'
    }
    Show-Group "4. Under / Land / Records Pools (victory-under/land/records-*)" {
        param($s, $t) $t -and ($t.Name -like 'victory-under*' -or $t.Name -like 'victory-land*' -or $t.Name -like 'victory-records*')
    }
}
finally {
    [VictoryDbgHelp]::Shutdown()
}
