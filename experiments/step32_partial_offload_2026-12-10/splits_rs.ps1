# Split layout of the decode graph (last graph llama-bench builds with -n 1): splits.ps1 <M|Q> <tag> <args...>
param([string]$model, [string]$tag, [Parameter(ValueFromRemainingArguments = $true)] $extra)
$d = 'D:\Research\moe-ssd-cpu\experiments\step32_partial_offload_2026-12-10'
$bin = 'D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-mnemo-vulkan\bin\llama-bench.exe'
$m = @{ M = 'D:\mnemonic-models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf'; Q = 'D:\mnemonic-models\qwen4\qwen4_e6_q3k-00001-of-00002.gguf' }[$model]
Get-ChildItem env: | Where-Object { $_.Name -like 'LLAMA_*' -or $_.Name -like 'GGML_*' } | ForEach-Object { Remove-Item "env:$($_.Name)" }
$env:LLAMA_MOE_KQ256 = '1'; $env:LLAMA_N_OUTPUTS_MAX = '80'; $env:GGML_VK_VISIBLE_DEVICES = '0'; $env:GGML_SCHED_DEBUG = '1'; if ($env:X_RS) { $env:LLAMA_RS_OFFLOAD = '1' }
if ($model -eq 'M') { $env:LLAMA_MOE_NORM_K2 = '16'; $env:LLAMA_MOE_TAIL_TOPP = '0.85'; $env:LLAMA_MOE_TAIL_MIN_K = '8' }
else { $env:LLAMA_MOE_NORM_K2 = '8'; $env:LLAMA_MOE_TAIL_TOPP = '0.88'; $env:LLAMA_MOE_TAIL_MIN_K = '4' }
$a = @('-m', $m, '-p', '0', '-n', '1', '-r', '1', '-fa', 'on', '-lm', 'dio', '-t', '4', '-v') + $extra
$l = & $bin @a 2>&1 | ForEach-Object { "$_" }
$l | Out-File -Encoding utf8 "$d\splits_$tag.txt"
$starts = @(for ($i = 0; $i -lt $l.Count; $i++) { if ($l[$i] -like '## SPLIT #0:*') { $i } })
$blk = $l[$starts[-1]..($l.Count - 1)] | Where-Object { $_ -like '## SPLIT*' }
"$tag : $($blk.Count) splits in the decode graph"
$blk | ForEach-Object { $_.Substring(0, [Math]::Min(170, $_.Length)) } | Select-Object -First 16

