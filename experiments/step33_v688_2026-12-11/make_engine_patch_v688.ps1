# engine/kv_split_mtp.patch: the v6.8.8 engine changes against the engine source before them (applied after kv_in_ram.patch):
# three-tier KV (LLAMA_MNEME_KV_SPLIT), attention next to a KV cache in RAM on the flash path, Qwen4's indexer pooling next
# to its cache, the built-in MTP context without op offload (LLAMA_MTP_OP_OFFLOAD=0)
$ErrorActionPreference = 'Stop'
$d = 'D:\Research\moe-ssd-cpu\experiments\step33_v688_2026-12-11\_orig'
$ll = 'D:\Research\moe-ssd-cpu\third_party\llama.cpp'
$files = @(
    @('src__llama-kv-cache.h', 'src/llama-kv-cache.h'),
    @('src__llama-kv-cache.cpp', 'src/llama-kv-cache.cpp'),
    @('src__llama-graph.cpp', 'src/llama-graph.cpp'),
    @('src__models__qwen4exp.cpp', 'src/models/qwen4exp.cpp'),
    @('common__speculative.cpp', 'common/speculative.cpp'))
$tmp = Join-Path $env:TEMP 'mnemo_patch_step33'
if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
foreach ($f in $files) {
    $a = Join-Path $tmp ('a/' + $f[1]); $b = Join-Path $tmp ('b/' + $f[1])
    New-Item -ItemType Directory -Force (Split-Path $a) | Out-Null; New-Item -ItemType Directory -Force (Split-Path $b) | Out-Null
    Copy-Item (Join-Path $d $f[0]) $a; Copy-Item (Join-Path $ll $f[1]) $b
}
Push-Location $tmp
$out = & git -c core.autocrlf=false diff --no-index --no-prefix a b
Pop-Location
$text = ($out -join "`n") + "`n"
foreach ($bad in 'Co-Authored', 'Claude', 'experiments/') { if ($text.Contains($bad)) { throw "patch mentions $bad" } }
[IO.File]::WriteAllText('D:\Research\moe-ssd-cpu\engine\kv_split_mtp.patch', $text, (New-Object Text.UTF8Encoding($false)))
Push-Location $ll
git apply -R --check --ignore-whitespace D:\Research\moe-ssd-cpu\engine\kv_split_mtp.patch
if ($LASTEXITCODE -eq 0) { "reverse-apply check on the current engine source: OK" } else { "reverse-apply check FAILED" }
Pop-Location
(Get-Content D:\Research\moe-ssd-cpu\engine\kv_split_mtp.patch | Select-String '^(diff|\+\+\+|---) ').Line
"lines: " + (Get-Content D:\Research\moe-ssd-cpu\engine\kv_split_mtp.patch).Count
