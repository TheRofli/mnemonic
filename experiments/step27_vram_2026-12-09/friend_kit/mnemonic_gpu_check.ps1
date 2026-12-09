# mnemonic GPU Assist check (needs mnemonic v6.7.1+). Measures prompt and generation speed of MiniCPM5 with and without the GPU,
# and the VRAM each configuration uses. It only starts the mnemonic engine on 127.0.0.1 and writes a results
# folder next to this script. Stop the mnemonic engine (STOP) and close games before running. ~10-15 min.
# Run:  powershell -ExecutionPolicy Bypass -File .\mnemonic_gpu_check.ps1
param([string]$Model = "", [string]$EngineDir = "", [int]$Port = 18099, [string]$Only = "")
$ErrorActionPreference = "Stop"
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$out = Join-Path $PSScriptRoot "gpu_check_$stamp"
New-Item -ItemType Directory -Force -Path $out | Out-Null
function Log($s) { Write-Host $s; Add-Content -Path (Join-Path $out "log.txt") -Value $s }

# ---- 1. engine + model -------------------------------------------------------------------------------------------
$engCands = @($EngineDir, "D:\mnemonic\engine", (Join-Path $env:LOCALAPPDATA "Programs\mnemonic\engine"), "C:\mnemonic\engine")
$eng = $null
foreach ($c in $engCands) { if ($c -and (Test-Path (Join-Path $c "llama-server-noomp-vulkan.exe"))) { $eng = $c; break } }
if (-not $eng) { throw "mnemonic v6.7+ engine not found. Pass -EngineDir <install>\engine" }
$srv = Join-Path $eng "llama-server-noomp-vulkan.exe"
if (-not $Model) {
    $dirs = @()
    $set = Join-Path $env:LOCALAPPDATA "mnemonic\settings.json"
    if (Test-Path $set) { try { $j = Get-Content $set -Raw | ConvertFrom-Json; if ($j.ModelsDir) { $dirs += $j.ModelsDir } } catch {} }
    $dirs += @("D:\mnemonic-models", (Join-Path $env:LOCALAPPDATA "mnemonic\models"))
    foreach ($d in $dirs) {
        if (-not (Test-Path $d)) { continue }
        $f = Get-ChildItem -Path $d -Recurse -Filter "MiniCPM5-15B-A2.5B-Q4_K*.gguf" -ErrorAction SilentlyContinue | Sort-Object Name | Select-Object -First 1
        if ($f) { $Model = $f.FullName; break }
    }
}
if (-not $Model -or -not (Test-Path $Model)) { throw "MiniCPM5 GGUF not found. Download it in mnemonic first or pass -Model <path>" }
Log "engine: $srv"
Log "model : $Model"

# ---- 2. hardware ---------------------------------------------------------------------------------------------------
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
$ramGb = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
$devs = & $srv --list-devices 2>&1 | ForEach-Object { "$_" }
Log ("cpu   : " + $cpu.Name + " (" + $cpu.NumberOfCores + "C/" + $cpu.NumberOfLogicalProcessors + "T), RAM " + $ramGb + " GB")
$devs | ForEach-Object { Log ("gpu   : " + $_) }
$gpuIdx = 0
$gpuLine = $devs | Where-Object { $_ -match "Vulkan(\d+):" -and $_ -notmatch "UHD|Iris|Radeon\(TM\) Graphics" } | Select-Object -First 1
if ($gpuLine -and ($gpuLine -match "Vulkan(\d+):")) { $gpuIdx = [int]$Matches[1] } else { Log "WARNING: no discrete Vulkan GPU listed" }
$cores = [int]$cpu.NumberOfCores
$t = 2; if ($cores -gt 4) { $t = 3 }; if ($cores -gt 8) { $t = 4 }
$tb = $cores   # the app uses the physical cores for the prompt (SMT threads slow it down)

# ---- 3. configurations (MiniCPM5, 4K context, as the app launches it) -------------------------------------------
$base = @("-m", "`"$Model`"", "-c", "4096", "-b", "2048", "--prio", "-1", "--poll", "0", "-nr", "-lm", "dio", "--moe-ssd-mb", "0", "-np", "1", "--no-webui",
          "--host", "127.0.0.1", "--port", "$Port", "-t", "$t", "-tb", "$tb")
$mkv = @{ "LLAMA_MNEME_KV" = "1"; "LLAMA_MNEME_KV_QUANT" = "k8v4"; "LLAMA_MNEME_KV_ALPHA" = "0.25"; "LLAMA_MNEME_KV_RAM_FRAC" = "1.00";
          "LLAMA_MNEME_KV_HIER" = "1"; "LLAMA_MNEME_KV_HADAMARD" = "1"; "LLAMA_MNEME_KV_BUDGET" = "0.25"; "LLAMA_MNEME_KV_DENSE_THRESH" = "2048";
          "LLAMA_MNEME_KV_STEP_REUSE" = "4"; "LLAMA_MNEME_KV_REUSE_COS" = "0.85"; "LLAMA_MNEME_KV_REUSE_MIN_COS" = "0.70";
          "LLAMA_MNEME_KV_MAX_PAGES" = "96"; "LLAMA_MNEME_KV_MIN_PAGES" = "16"; "LLAMA_MNEME_KV_ADAPTIVE_TOPP" = "0.85";
          "LLAMA_MNEME_KV_MIN_BUDGET" = "0.05"; "LLAMA_MNEME_KV_COV_TARGET" = "0.90"; "LLAMA_MNEME_KV_EXPAND_MAX" = "144" }
$configs = @(
    @{ name = "cpu_mneme_kv";         args = @("--device", "none", "-ngl", "0", "-ub", "512"); kv = $true },
    @{ name = "gpu_stream_mkv_ub512"; args = @("-ngl", "0", "-ub", "512"); kv = $true },
    @{ name = "gpu_stream_mkv_ub1024"; args = @("-ngl", "0", "-ub", "1024"); kv = $true },
    @{ name = "cpu_stock";            args = @("--device", "none", "-ngl", "0", "-ub", "2048", "-fa", "on"); kv = $false },
    @{ name = "gpu_stream_ub128";     args = @("-ngl", "0", "-ub", "128", "-fa", "on"); kv = $false },
    @{ name = "gpu_stream_ub256";     args = @("-ngl", "0", "-ub", "256", "-fa", "on"); kv = $false },
    @{ name = "gpu_stream_ub512";     args = @("-ngl", "0", "-ub", "512", "-fa", "on"); kv = $false },
    @{ name = "gpu_stream_ub1024";    args = @("-ngl", "0", "-ub", "1024", "-fa", "on"); kv = $false },
    @{ name = "gpu_dense_ub512";      args = @("-ngl", "99", "-ot", "exps=CPU", "-ub", "512", "-fa", "on"); kv = $false }
)

$words = "the engine streams expert weights through a small slice of video memory while the processor keeps the attention cache in system memory and the router picks sixteen experts for every token of the prompt".Split(" ")
function MakePrompt([int]$seed, [int]$n) {
    $sb = New-Object System.Text.StringBuilder
    $i = $seed
    for ($k = 0; $k -lt $n; $k++) {
        [void]$sb.Append($words[$i % $words.Count]).Append(" ")
        $i = ($i * 7 + 3) % 9973
        if ($i % 17 -eq 0) { [void]$sb.Append("$i ") }
    }
    return "Summarise the following notes in one sentence.`n" + $sb.ToString() + "`nSummary:"
}
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
function SmiUsedMb {
    if (-not $smi) { return -1 }
    try { $l = & $smi.Source --query-gpu=memory.used --format=csv,noheader,nounits 2>$null | Select-Object -First 1; return [int]("$l".Trim()) } catch { return -1 }
}
$script:smiBase = -1
function VramMb([int]$procId) {
    # per-process counter (English Windows); elsewhere: whole-card nvidia-smi minus the reading before the engine started
    try {
        $s = (Get-Counter "\GPU Process Memory(pid_$($procId)*)\Dedicated Usage" -ErrorAction Stop).CounterSamples
        $v = [math]::Round((($s | Measure-Object CookedValue -Sum).Sum) / 1MB, 0)
        if ($v -gt 0) { return $v }
    } catch {}
    $u = SmiUsedMb
    if ($u -ge 0 -and $script:smiBase -ge 0) { return [math]::Max(0, $u - $script:smiBase) }
    return -1
}
function Request([int]$procId, [string]$prompt, [int]$nPredict) {
    $body = @{ prompt = $prompt; n_predict = $nPredict; temperature = 0; cache_prompt = $false } | ConvertTo-Json
    $job = Start-Job -ScriptBlock { param($p, $b) Invoke-RestMethod -Uri "http://127.0.0.1:$p/completion" -Method Post -Body $b -ContentType "application/json" -TimeoutSec 900 } -ArgumentList $Port, $body
    $peak = 0
    while ($job.State -eq "Running") { $v = VramMb $procId; if ($v -gt $peak) { $peak = $v }; Start-Sleep -Milliseconds 400 }
    $r = Receive-Job $job
    Remove-Job $job
    return @{ r = $r; peak = $peak }
}

$results = @()
foreach ($c in $configs) {
    if ($Only -and (($Only -split ",") -notcontains $c.name)) { continue }
    Log ""
    Log ("=== " + $c.name)
    # Balanced routing, the app's default mode
    $envSet = @{ "LLAMA_MOE_KQ256" = "1"; "LLAMA_N_OUTPUTS_MAX" = "80"; "GGML_VK_VISIBLE_DEVICES" = "$gpuIdx";
                 "LLAMA_MOE_NORM_K2" = "16"; "LLAMA_MOE_TAIL_TOPP" = "0.85"; "LLAMA_MOE_TAIL_MIN_K" = "8" }
    if ($c.kv) { foreach ($k in $mkv.Keys) { $envSet[$k] = $mkv[$k] } }
    $envBackup = @{}
    foreach ($k in $envSet.Keys) { $envBackup[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k, $envSet[$k]) }
    $logFile = Join-Path $out ("server_" + $c.name + ".log")
    $script:smiBase = SmiUsedMb
    $p = Start-Process -FilePath $srv -ArgumentList ($base + $c.args) -PassThru -WindowStyle Hidden -RedirectStandardError $logFile -RedirectStandardOutput ($logFile + ".out")
    foreach ($k in $envBackup.Keys) { [Environment]::SetEnvironmentVariable($k, $envBackup[$k]) }
    $row = [ordered]@{ name = $c.name; ok = $false }
    try {
        $t0 = Get-Date
        $ready = $false
        while (((Get-Date) - $t0).TotalSeconds -lt 600) {
            if ($p.HasExited) { throw "engine exited (code $($p.ExitCode)), see $logFile" }
            try { $h = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 5; if ($h.status -eq "ok") { $ready = $true; break } } catch {}
            Start-Sleep -Seconds 1
        }
        if (-not $ready) { throw "engine not ready after 10 min" }
        $row.load_s = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
        $row.vram_idle_mb = VramMb $p.Id
        $null = Request $p.Id (MakePrompt 5 500) 4          # warm-up: Vulkan compiles its kernels on first use
        $m = Request $p.Id (MakePrompt 11 1500) 64
        $tm = $m.r.timings
        $row.prompt_tokens = $tm.prompt_n
        $row.prompt_tps = [math]::Round($tm.prompt_per_second, 1)
        $row.gen_tps = [math]::Round($tm.predicted_per_second, 2)
        $row.vram_peak_mb = $m.peak
        $txt = "" + $m.r.content
        $row.text = $txt.Substring(0, [math]::Min(60, $txt.Length))
        $row.ok = $true
        Log ("prompt " + $row.prompt_tps + " tok/s | gen " + $row.gen_tps + " tok/s | VRAM idle " + $row.vram_idle_mb + " MB, peak " + $row.vram_peak_mb + " MB | load " + $row.load_s + " s")
    } catch {
        $row.error = "$_"
        Log ("FAILED: " + $_)
    } finally {
        if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force; Start-Sleep -Seconds 2 }
    }
    $results += New-Object PSObject -Property $row
}

$summary = [ordered]@{ cpu = $cpu.Name; cores = $cores; threads = $cpu.NumberOfLogicalProcessors; ram_gb = $ramGb; gpus = $devs; model = $Model; results = $results }
$summary | ConvertTo-Json -Depth 5 | Set-Content -Path (Join-Path $out "results.json") -Encoding UTF8
Log ""
Log "=== SUMMARY"
$results | Format-Table name, prompt_tps, gen_tps, vram_peak_mb, ok -AutoSize | Out-String | ForEach-Object { Log $_ }
Log ("Results: " + $out + "  (send results.json and log.txt)")
