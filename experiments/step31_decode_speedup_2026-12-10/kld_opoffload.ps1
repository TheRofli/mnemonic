# Teacher-forced KL divergence of Qwen4 decode-size ubatches (16 tokens) against a pure-CPU reference (-dev none):
# fix (op offload off below 32 tokens, the new default) and old (LLAMA_OP_OFFLOAD_MIN_TOKENS=0). 2 chunks x 512 tokens.
$ErrorActionPreference = 'Continue'
$d = 'D:\Research\moe-ssd-cpu\experiments\step31_decode_speedup_2026-12-10'
$bin = 'D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-mnemo-clang-vulkan\bin\llama-perplexity.exe'
$m = 'D:\mnemonic-models\qwen4\qwen4_e6_q3k-00001-of-00002.gguf'
$txt = "$d\kld_text.txt"
(Get-Content D:\Research\moe-ssd-cpu\README.md -Raw) + "`n" + (Get-Content D:\Research\moe-ssd-cpu\UPDATES.md -Raw) | Out-File -Encoding utf8 $txt
Get-ChildItem env: | Where-Object { $_.Name -like 'LLAMA_*' -or $_.Name -like 'GGML_*' } | ForEach-Object { Remove-Item "env:$($_.Name)" }
$env:LLAMA_MOE_KQ256 = '1'; $env:KMP_BLOCKTIME = '1'; $env:GGML_VK_VISIBLE_DEVICES = '0'
$env:LLAMA_MOE_NORM_K2 = '8'; $env:LLAMA_MOE_TAIL_TOPP = '0.88'; $env:LLAMA_MOE_TAIL_MIN_K = '4'
$common = @('-m', $m, '-f', $txt, '-c', '512', '-b', '512', '-ub', '16', '-t', '4', '-fa', 'on', '-lm', 'dio', '--chunks', '2', '-ngl', '0')
"== base (no GPU device)"
& $bin @common -dev none --kl-divergence-base "$d\kld_base.bin" 2>&1 | Select-String -Pattern 'Final estimate|PPL|error' | Select-Object -Last 3
foreach ($arm in 'fix', 'old', 'fix_again') {
    "== $arm"
    if ($arm -eq 'old') { $env:LLAMA_OP_OFFLOAD_MIN_TOKENS = '0' } else { Remove-Item env:LLAMA_OP_OFFLOAD_MIN_TOKENS -ErrorAction SilentlyContinue }
    & $bin @common --kl-divergence-base "$d\kld_base.bin" --kl-divergence 2>&1 | Out-File -Encoding utf8 "$d\kld_$arm.txt"
    Select-String "$d\kld_$arm.txt" -Pattern 'Mean    KLD|Mean KLD|Same top|Mean PPL\(Q\)|RMS Δp|Maximum KLD|99.9%   KLD|Mean    Δp' | ForEach-Object { $_.Line.Trim() }
}
Remove-Item "$d\kld_base.bin" -ErrorAction SilentlyContinue
