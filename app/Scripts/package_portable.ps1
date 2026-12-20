# Package portable Windows x64 distribution + GUI Setup .exe -> dist/mnemonic-win64/ + zip + setup.exe + SHA256SUMS.txt
# Includes self-contained .NET 9 mnemonic.exe, all 5 patched v6.5.0 engine binaries (kq256 AVX2 + .prof + mnemo-kv),
# bundled .prof hot-expert profiles, and all 4 verified VC++/OpenMP runtime DLLs (checked via llvm-objdump -p!).
$ErrorActionPreference = "Stop"

$Version         = "v9.3.6"
$RepoRoot        = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$OutDir          = Join-Path $RepoRoot "dist\mnemonic-win64"
$ZipPath         = Join-Path $RepoRoot "dist\mnemonic-win64-$Version.zip"
$SetupExe        = Join-Path $RepoRoot "dist\mnemonic-setup-$Version.exe"
$InstallerStage  = Join-Path $RepoRoot "dist\_installer_stage"
$ShaPath         = Join-Path $RepoRoot "dist\SHA256SUMS.txt"
$EngineDir       = Join-Path $OutDir "engine"
$AppCsproj       = Join-Path $RepoRoot "app\Mnemonic.App.csproj"
$InstallerCsproj = Join-Path $RepoRoot "app\Installer\Mnemonic.Installer.csproj"
$ObjDump         = Join-Path $RepoRoot "tools\llvm\bin\llvm-objdump.exe"
# mnemonic (engine) sources: MNEMONIC_ENGINE_SRC, else the engine worktree next to the repo, else third_party\llama.cpp
$EngineSrc = $env:MNEMONIC_ENGINE_SRC
if (-not $EngineSrc) { $EngineSrc = Join-Path (Split-Path $RepoRoot -Parent) "mnemonic-engine-next" }
if (-not (Test-Path $EngineSrc)) { $EngineSrc = Join-Path $RepoRoot "third_party\llama.cpp" }

Write-Host "=== 1. Cleaning $OutDir ==="
if (Test-Path $OutDir) {
    Remove-Item -Recurse -Force $OutDir
}
New-Item -ItemType Directory -Force -Path $EngineDir | Out-Null

Write-Host "=== 2. Publishing self-contained .NET 9 mnemonic.exe (win-x64) ==="
dotnet publish $AppCsproj -c Release -r win-x64 --self-contained true -p:PublishSingleFile=false -p:DebugType=none -p:DebugSymbols=false -o $OutDir
if ($LASTEXITCODE -ne 0) { throw "dotnet publish failed with exit code $LASTEXITCODE" }

Write-Host "=== 3. Copying the mnemonic (engine) binaries from $EngineSrc ==="
$BinMap = @(
    @{ Src = "build-rel-noomp\bin\llama-server.exe";   Dst = "llama-server-noomp.exe" },
    @{ Src = "build-rel-noomp\bin\llama-cli.exe";      Dst = "llama-cli-noomp.exe" },
    @{ Src = "build-rel-noomp\bin\llama-quantize.exe"; Dst = "llama-quantize.exe" },
    @{ Src = "build-rel-clang\bin\llama-server.exe";   Dst = "llama-server-clang.exe" },
    @{ Src = "build-rel-clang\bin\llama-cli.exe";      Dst = "llama-cli-clang.exe" },
    # GPU Assist (Vulkan): the same two profiles built with -DGGML_VULKAN=ON; they need only the GPU driver's vulkan-1.dll
    @{ Src = "build-rel-vulkan\bin\llama-server.exe";        Dst = "llama-server-noomp-vulkan.exe" },
    @{ Src = "build-rel-clang-vulkan\bin\llama-server.exe";  Dst = "llama-server-clang-vulkan.exe" }
)
foreach ($b in $BinMap) {
    $srcFull = Join-Path $EngineSrc $b.Src
    if (-not (Test-Path $srcFull)) { throw "Missing engine binary: $srcFull" }
    Copy-Item -Force $srcFull (Join-Path $EngineDir $b.Dst)
}
$ProfilesSrc = Join-Path $RepoRoot "engine\profiles"
if (Test-Path $ProfilesSrc) {
    $ProfilesDst = Join-Path $EngineDir "profiles"
    New-Item -ItemType Directory -Force -Path $ProfilesDst | Out-Null
    Copy-Item -Force (Join-Path $ProfilesSrc "*.prof") $ProfilesDst -ErrorAction SilentlyContinue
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
# vulkan-1.dll ships with every GPU driver (Vulkan loader); without it the Vulkan engines simply do not start and GPU Assist stays locked
$OsAllow = @("kernel32.dll", "advapi32.dll", "ws2_32.dll", "psapi.dll", "user32.dll", "shell32.dll", "ole32.dll", "ntdll.dll", "ucrtbase.dll", "vulkan-1.dll")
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

Write-Host "=== 6. Writing QUICKSTART.txt & license notices ==="
Copy-Item -Force (Join-Path $RepoRoot "LICENSE") (Join-Path $OutDir "LICENSE")
Copy-Item -Force (Join-Path $RepoRoot "THIRD_PARTY_NOTICES.md") (Join-Path $OutDir "THIRD_PARTY_NOTICES.md")
$qs = @"
mnemonic $Version — Portable Pure-CPU + NVMe Direct I/O MoE + mnemo-kv Launcher (Windows x64)
=============================================================================================

1. Extract this folder onto your NVMe SSD (recommended: D:\mnemonic\ — avoid full C: drives).
2. Double-click mnemonic.exe — on first launch the System Analysis & Quick Setup Wizard opens automatically:
   - Detects your CPU, RAM, DDR4/DDR5 clock speed, and recommended zero-lag threads.
   - Confirms your NVMe Models & Cache folder (defaults to D:\mnemonic-models when D: exists).
   - Enables 20/80 NVMe mnemo-kv automatically at >=16K context (compact RAM KV at 4K) and Auto E5 compression.
3. Click INITIALIZE mnemonic, then download a model in the Hub: Saved lists the curated models (Qwen4 57B, mneme-1 Preview,
   MiniCPM5-15B, Nanbeige4.3-3B, Qwen3.8-Flash-Next) with how each quant runs on this PC; Search finds any GGUF model.
   Pick it in Control and press the launch button.
4. After first-run setup, mnemonic starts cleanly in the system tray at low idle RAM (0 background WebView2 processes).
   Double-click the 'm' tray icon to open Control, Chat, Hub, Bench, Rig or Settings (KV cache tier, API port, updates).

OpenAI-compatible local API endpoint: http://127.0.0.1:11435/v1/chat/completions
Zero Python, zero Visual Studio, and zero GPU required.
"@
Set-Content -Path (Join-Path $OutDir "QUICKSTART.txt") -Value $qs -Encoding UTF8

Write-Host "=== 7. Creating portable release archive ==="
if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
Compress-Archive -Path $OutDir -DestinationPath $ZipPath -CompressionLevel Optimal

Write-Host "=== 8. Building single-file Windows GUI Installer ($SetupExe) ==="
if (Test-Path $InstallerStage) { Remove-Item -Recurse -Force $InstallerStage }
if (Test-Path $SetupExe) { Remove-Item -Force $SetupExe }
dotnet publish $InstallerCsproj -c Release -r win-x64 --self-contained true `
    -p:PublishSingleFile=true -p:EnableCompressionInSingleFile=true `
    -p:IncludeNativeLibrariesForSelfExtract=true -p:DebugType=none -p:DebugSymbols=false `
    -p:PayloadZipPath="$ZipPath" -o $InstallerStage
if ($LASTEXITCODE -ne 0) { throw "Installer dotnet publish failed with exit code $LASTEXITCODE" }
$builtSetup = Join-Path $InstallerStage "mnemonic-setup.exe"
if (-not (Test-Path $builtSetup)) { throw "Missing built installer binary: $builtSetup" }
Copy-Item -Force $builtSetup $SetupExe
Remove-Item -Recurse -Force $InstallerStage

Write-Host "=== 9. Writing SHA256SUMS.txt ==="
$setupHash = (Get-FileHash -Path $SetupExe -Algorithm SHA256).Hash.ToLowerInvariant()
$zipHash   = (Get-FileHash -Path $ZipPath -Algorithm SHA256).Hash.ToLowerInvariant()
$setupName = Split-Path -Leaf $SetupExe
$zipName   = Split-Path -Leaf $ZipPath
$sums = @(
    "$setupHash  $setupName",
    "$zipHash  $zipName"
)
Set-Content -Path $ShaPath -Value $sums -Encoding ASCII

$totalMb = [math]::Round(((Get-ChildItem $OutDir -Recurse -File | Measure-Object Length -Sum).Sum / 1MB), 1)
$zipMb   = [math]::Round(((Get-Item $ZipPath).Length / 1MB), 1)
$setupMb = [math]::Round(((Get-Item $SetupExe).Length / 1MB), 1)
Write-Host "=== DONE: Portable $OutDir ($totalMb MB) | Zip: $ZipPath ($zipMb MB) | Installer: $SetupExe ($setupMb MB) ==="
