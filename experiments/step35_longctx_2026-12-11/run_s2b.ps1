# Stage 2b: mnemo-kv v5.1 decode (scoring on the pool, P*V in registers, split-K attention) on MiniCPM5 32K / 128K and
# Qwen4 MAX 32K. Waits for stage 2a, rebuilds the engines, 128K fills kept in a scratch prompt cache.
Set-Location D:\Research\moe-ssd-cpu\experiments\step35_longctx_2026-12-11
while (-not (Test-Path s2a.done)) { Start-Sleep 10 }
Remove-Item s2b.done -ErrorAction SilentlyContinue
cmd /c "D:\Research\moe-ssd-cpu\experiments\step31_decode_speedup_2026-12-10\build_all_engines.bat" *> build_s2b.log
$env:MB_OUT = 'diag_s2b.jsonl'
$env:MB_PLANS = 'D:\Research\moe-ssd-cpu\experiments\step35_longctx_2026-12-11\plans_v691.json'
$env:MB_ENV = 'LLAMA_MNEMO_KV_PROF=1;LLAMA_MNEMO_KV_DECODE_THREADS=8'; $env:MB_TAG = '_s2b_dt8'
python diag_bench.py M_ram@32 *> s2b_1.log
$env:MB_ENV = 'LLAMA_MNEMO_KV_PROF=1;LLAMA_MNEMO_KV_DECODE_THREADS=8;MNEMO_KV_SPLITK=0'; $env:MB_TAG = '_s2b_nosk'
python diag_bench.py M_ram@32 *> s2b_2.log
$env:MB_ENV = 'LLAMA_MNEMO_KV_PROF=1;LLAMA_MNEMO_KV_DECODE_THREADS=8'; $env:MB_TAG = '_s2b_dt8'
python diag_bench.py Q_max@32 *> s2b_3.log
$env:MB_CACHE = 'D:\tmp\mb_cache'
$env:MB_ENV = 'GGML_SCHED_PROF=16;LLAMA_MNEMO_KV_PROF=1;LLAMA_MNEMO_KV_DECODE_THREADS=8'; $env:MB_TAG = '_s2b_dt8'
python diag_bench.py M_max@128 *> s2b_4.log
$env:MB_ENV = 'LLAMA_MNEMO_KV_PROF=1;LLAMA_MNEMO_KV_DECODE_THREADS=8'; $env:MB_TAG = '_s2b_dt8'
python diag_bench.py M_ram@128 *> s2b_5.log
"done" | Set-Content s2b.done
