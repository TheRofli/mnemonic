# Package portable Windows x64 distribution -> dist/mnemonic-win64/ + zip + SHA256SUMS.txt
# Includes self-contained .NET 9 mnemonic.exe, all 5 patched v5.6.0 engine binaries (with mneme-kv),
# and all 4 verified VC++/OpenMP runtime DLLs (checked via llvm-objdump -p!).
$ErrorActionPreference = "Stop"

$Version   = "v5.6.0"
$RepoRoot  = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$OutDir    = Join-Path $RepoRoot "dist\mnemonic-win64"
$ZipPath   = Join-Path $RepoRoot "dist\mnemonic-win64-$Version.zip"
$ShaPath   = Join-Path $RepoRoot "dist\SHA256SUMS.txt"
$EngineDir = Join-Path $OutDir "engine"
$AppCsproj = Join-Path $RepoRoot "app\Mnemonic.App.csproj"
$ObjDump   = Join-Path $RepoRoot "tools\llvm\bin\llvm-objdump.exe"

Write-Host "=== 1. Cleaning $OutDir ==="
if (Test-Path $OutDir) {
    Remove-Item -Recurse -Force $OutDir
}
New-Item -ItemType Directory -Force -Path $EngineDir | Out-Null

Write-Host "=== 2. Publishing self-contained .NET 9 mnemonic.exe (win-x64) ==="
dotnet publish $AppCsproj -c Release -r win-x64 --self-contained true -p:PublishSingleFile=false -p:DebugType=none -p:DebugSymbols=false -o $OutDir
if ($LASTEXITCODE -ne 0) { throw "dotnet publish failed with exit code $LASTEXITCODE" }

Write-Host "=== 3. Copying patched $Version C++ engine binaries (with mneme-kv) ==="
$BinMap = @(
    @{ Src = "third_party\llama.cpp\build-mnemo-noomp\bin\llama-server.exe";   Dst = "llama-server-noomp.exe" },
    @{ Src = "third_party\llama.cpp\build-mnemo-noomp\bin\llama-cli.exe";      Dst = "llama-cli-noomp.exe" },
    @{ Src = "third_party\llama.cpp\build-mnemo-noomp\bin\llama-quantize.exe"; Dst = "llama-quantize.exe" },
    @{ Src = "third_party\llama.cpp\build-mnemo-clang\bin\llama-server.exe";   Dst = "llama-server-clang.exe" },
    @{ Src = "third_party\llama.cpp\build-mnemo-clang\bin\llama-cli.exe";      Dst = "llama-cli-clang.exe" }
)
foreach ($b in $BinMap) {
    $srcFull = Join-Path $RepoRoot $b.Src
    if (-not (Test-Path $srcFull)) { throw "Missing engine binary: $srcFull" }
    Copy-Item -Force $srcFull (Join-Path $EngineDir $b.Dst)
}

Write-Host "=== 4. Copying verified VC++ & OpenMP redistributable DLLs ==="
$RuntimeDlls = @("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll", "libomp140.x86_64.dll")
foreach ($dll in $RuntimeDlls) {
    $sysPath = Join-Path "C:\Windows\System32" $dll
    if (-not (Test-Path $sysPath)) { throw "Missing required runtime DLL: $sysPath" }
    Copy-Item -Force $sysPath (Join-Path $EngineDir $dll)
}

Write-Host "=== 5. Verifying DLL import closure via llvm-objdump -p ==="
if (-not (Test-Path $ObjDump)) { throw "Missing llvm-objdump: $ObjDump" }
$OsAllow = @("kernel32.dll", "advapi32.dll", "ws2_32.dll", "psapi.dll", "user32.dll", "shell32.dll", "ole32.dll", "ntdll.dll", "ucrtbase.dll")
$Missing = @()
foreach ($exe in (Get-ChildItem $EngineDir -Filter "*.exe")) {
    $imports = & $ObjDump -p $exe.FullName | Select-String "DLL Name:" | ForEach-Object {
        ($_ -replace ".*DLL Name:\s*", "").Trim()
    }
    foreach ($imp in $imports) {
        $low = $imp.ToLowerInvariant()
        if ($OsAllow -contains $low -or $low.StartsWith("api-ms-win-crt-")) { continue }
        if (-not (Test-Path (Join-Path $EngineDir $imp))) {
            $Missing += "$($exe.Name) -> $imp"
        }
    }
}
if ($Missing.Count -gt 0) {
    throw "DLL closure check FAILED! Missing non-OS DLLs in engine/: $($Missing -join ', ')"
}
Write-Host "DLL closure verified: 0 missing non-OS DLLs."

Write-Host "=== 6. Writing QUICKSTART.txt ==="
$qs = @"
mnemonic $Version — Portable Pure-CPU + NVMe Direct I/O MoE + mneme-kv Launcher (Windows x64)
=============================================================================================

1. Extract this folder onto your NVMe SSD (recommended: D:\mnemonic\ — avoid full C: drives).
2. Double-click mnemonic.exe — on first launch the System Analysis & Quick Setup Wizard opens automatically:
   - Detects your CPU, RAM, DDR4/DDR5 clock speed, and recommended zero-lag threads.
   - Confirms your NVMe Models & Cache folder (defaults to D:\mnemonic-models when D: exists).
   - Enables 20/80 NVMe mneme-kv automatically at >=16K context (compact RAM KV at 4K) and Auto E5 compression.
3. Click INITIALIZE mnemonic, pick one of the 3 curated MoE models (MiniCPM5-15B is recommended for 16 GB PCs -> 20+ tok/s!),
   adjust the RAM slider, and click LAUNCH ENGINE.
4. After first-run setup, mnemonic starts cleanly in the system tray at low idle RAM (0 background WebView2 processes).
   Double-click the 'm' tray icon to open CTRL, CHAT, BENCH (1-click hardware report), or CFG (KV Cache Tier, API port, GitHub Auto-Updates).

OpenAI-compatible local API endpoint: http://127.0.0.1:11435/v1/chat/completions
Zero Python, zero Visual Studio, and zero GPU required.
"@
Set-Content -Path (Join-Path $OutDir "QUICKSTART.txt") -Value $qs -Encoding UTF8

Write-Host "=== 7. Creating release archive + SHA256SUMS.txt ==="
if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
Compress-Archive -Path $OutDir -DestinationPath $ZipPath -CompressionLevel Optimal
$hash = (Get-FileHash -Path $ZipPath -Algorithm SHA256).Hash.ToLowerInvariant()
$zipName = Split-Path -Leaf $ZipPath
Set-Content -Path $ShaPath -Value "$hash  $zipName" -Encoding ASCII

$totalMb = [math]::Round(((Get-ChildItem $OutDir -Recurse -File | Measure-Object Length -Sum).Sum / 1MB), 1)
$zipMb = [math]::Round(((Get-Item $ZipPath).Length / 1MB), 1)
Write-Host "=== DONE: Portable bundle at $OutDir ($totalMb MB) | Release zip: $ZipPath ($zipMb MB) ==="
