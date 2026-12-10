# One decode bench (tg) with the scheduler profile on: prof_run.ps1 <M|Q> <cpu|dense> <threads> [extra args...]
param([string]$model, [string]$place, [int]$t = 4, [Parameter(ValueFromRemainingArguments = $true)] $extra)
$bin = 'D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-mnemo-vulkan\bin\llama-bench.exe'
$m = @{ M = 'D:\mnemonic-models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf'; Q = 'D:\mnemonic-models\qwen4\qwen4_e6_q3k-00001-of-00002.gguf' }[$model]
Get-ChildItem env: | Where-Object { $_.Name -like 'LLAMA_*' -and $_.Name -ne 'LLAMA_OP_OFFLOAD_MIN_TOKENS' } | ForEach-Object { Remove-Item "env:$($_.Name)" }
$env:LLAMA_MOE_KQ256 = '1'; $env:LLAMA_N_OUTPUTS_MAX = '80'; $env:GGML_VK_VISIBLE_DEVICES = '0'
if ($model -eq 'M') { $env:LLAMA_MOE_NORM_K2 = '16'; $env:LLAMA_MOE_TAIL_TOPP = '0.85'; $env:LLAMA_MOE_TAIL_MIN_K = '8' }
else { $env:LLAMA_MOE_NORM_K2 = '8'; $env:LLAMA_MOE_TAIL_TOPP = '0.88'; $env:LLAMA_MOE_TAIL_MIN_K = '4' }
if (-not $env:GGML_SCHED_PROF) { $env:GGML_SCHED_PROF = '64' }
$pl = if ($place -eq 'cpu') { @('-ngl', '0') } elseif ($place -eq 'raw') { @() } else { @('-ngl', '99', '-ot', 'exps=CPU') }
$a = @('-m', $m, '-p', '0', '-n', '64', '-r', '2', '-fa', 'on', '-lm', 'dio', '-t', "$t", '--poll', '50') + $pl + $extra
$lines = & $bin @a 2>&1 | ForEach-Object { "$_" }
$cp = @($lines | Where-Object { $_ -match '^CPU_PROF graphs=' })
if ($cp.Count -ge 2) {   # print only the last CPU_PROF block (the earlier ones include warm-up graphs)
    $start = [array]::LastIndexOf($lines, $cp[-1]); $lines[$start..($start + 40)] | Where-Object { $_ -match '^CPU_PROF' }
}
$lines | Where-Object { $_ -match 'SCHED_PROF|\| +tg|error|failed' }
