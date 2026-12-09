# step28: quality of quantized GPU KV vs f16 KV (GPU Assist generate: dense weights + KV on the GPU, experts in RAM).
# llama-perplexity --kl-divergence on wiki_demo.txt (LlamaFactory demo Wikipedia text), ctx 8192.
$ErrorActionPreference = "Continue"
$PPL = "D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-mnemo-clang-vulkan\bin\llama-perplexity.exe"
$TXT = "D:\Research\MemBit\library\artifacts\code\2026\posttraining\opd-mechanism\LlamaFactory\data\wiki_demo.txt"
$OUT = "D:\Research\moe-ssd-cpu\experiments\step28_kv_vram_2026-12-09"
$KLD = Join-Path $OUT "_kld"
New-Item -ItemType Directory -Force -Path $KLD | Out-Null
$env:LLAMA_N_OUTPUTS_MAX = $null
$env:LLAMA_MOE_KQ256 = "1"
$models = @(
  @{ n = "MiniCPM5"; m = "D:\mnemonic-models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf"; chunks = "2" },
  @{ n = "Qwen4"; m = "D:\mnemonic-models\qwen4\qwen4_e6_q3k-00001-of-00002.gguf"; chunks = "1" }
)
foreach ($md in $models) {
  $base = Join-Path $KLD ("base_f16_" + $md.n + ".kld")
  $common = @("-m", $md.m, "-f", $TXT, "-c", "8192", "--chunks", $md.chunks, "-b", "2048", "-ub", "2048", "-ngl", "99", "-ot", "exps=CPU", "-fa", "on", "-t", "8", "-lm", "dio")
  & $PPL @common -ctk f16 -ctv f16 --kl-divergence-base $base *> (Join-Path $OUT ("kld_" + $md.n + "_f16_base.log"))
  "base $($md.n) exit $LASTEXITCODE"
  foreach ($kv in @(@("q8", "q8_0", "q8_0"), @("k8v4", "q8_0", "q4_0"))) {
    & $PPL @common -ctk $kv[1] -ctv $kv[2] --kl-divergence-base $base --kl-divergence *> (Join-Path $OUT ("kld_" + $md.n + "_" + $kv[0] + ".log"))
    "kld $($md.n) $($kv[0]) exit $LASTEXITCODE"
  }
  Remove-Item $base -ErrorAction SilentlyContinue
}
"DONE"
