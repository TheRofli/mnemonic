# Qwen4 / MiniCPM5 decode with the KV cache in RAM (mneme-kv) and dense weights on the GPU, llama-bench at a given depth.
# usage: bench_kvram.ps1 <M|Q> <depth> <tag> <extra llama-bench args...>   (env X_MKV=1 turns mneme-kv on, X_RS=1 the RS offload)
param([string]$model, [int]$depth, [string]$tag, [Parameter(ValueFromRemainingArguments = $true)] $extra)
$d = 'D:\Research\moe-ssd-cpu\experiments\step32_partial_offload_2026-12-10'
$bin = 'D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-mnemo-vulkan\bin\llama-bench.exe'
$m = @{ M = 'D:\mnemonic-models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf'; Q = 'D:\mnemonic-models\qwen4\qwen4_e6_q3k-00001-of-00002.gguf' }[$model]
$mkv = $env:X_MKV; $rs = $env:X_RS
Get-ChildItem env: | Where-Object { $_.Name -like 'LLAMA_*' -or $_.Name -like 'GGML_*' } | ForEach-Object { Remove-Item "env:$($_.Name)" }
$env:LLAMA_MOE_KQ256 = '1'; $env:LLAMA_N_OUTPUTS_MAX = '80'; $env:GGML_VK_VISIBLE_DEVICES = '0'
if ($model -eq 'M') { $env:LLAMA_MOE_NORM_K2 = '16'; $env:LLAMA_MOE_TAIL_TOPP = '0.85'; $env:LLAMA_MOE_TAIL_MIN_K = '8' }
else { $env:LLAMA_MOE_NORM_K2 = '8'; $env:LLAMA_MOE_TAIL_TOPP = '0.88'; $env:LLAMA_MOE_TAIL_MIN_K = '4' }
if ($mkv) {
    $env:LLAMA_MNEME_KV = '1'; $env:LLAMA_MNEME_KV_QUANT = 'k8v4'; $env:LLAMA_MNEME_KV_ALPHA = '0.25'; $env:LLAMA_MNEME_KV_RAM_FRAC = '1.00'
    $env:LLAMA_MNEME_KV_HIER = '0'; $env:LLAMA_MNEME_KV_BUDGET = '0.125'; $env:LLAMA_MNEME_KV_DENSE_THRESH = '2048'
    $env:LLAMA_MNEME_KV_STEP_REUSE = '4'; $env:LLAMA_MNEME_KV_REUSE_COS = '0.85'; $env:LLAMA_MNEME_KV_REUSE_MIN_COS = '0.70'
    $env:LLAMA_MNEME_KV_MAX_PAGES = '96'; $env:LLAMA_MNEME_KV_MIN_PAGES = '16'; $env:LLAMA_MNEME_KV_ADAPTIVE_TOPP = '0.85'
    $env:LLAMA_MNEME_KV_MIN_BUDGET = '0.05'; $env:LLAMA_MNEME_KV_COV_TARGET = '0.90'; $env:LLAMA_MNEME_KV_EXPAND_MAX = '144'
}
if ($rs) { $env:LLAMA_RS_OFFLOAD = '1' }
$fa = if ($mkv) { 'off' } else { 'on' }
$a = @('-m', $m, '-p', '0', '-n', '48', '-d', "$depth", '-r', '2', '-fa', $fa, '-lm', 'dio', '-t', '4', '-ub', '512') + $extra
$l = & $bin @a 2>&1 | ForEach-Object { "$_" }
$l | Out-File -Encoding utf8 "$d\bench_kvram_$tag.txt"
$l | Where-Object { $_ -match '\| +tg48|\| +tg 48|ACTIVE|error' } | ForEach-Object { "$tag : " + $_.Substring(0, [Math]::Min(230, $_.Length)) }
