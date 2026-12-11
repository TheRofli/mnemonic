# Stage 2a: mnemo-kv attention on its own thread pool (LLAMA_MNEMO_KV_DECODE_THREADS), full split list of Qwen4 MAX @32K,
# MiniCPM5 MAX @128K profile (fill kept in a scratch prompt cache for the next 128K diagnostics).
Set-Location D:\Research\moe-ssd-cpu\experiments\step35_longctx_2026-12-11
Remove-Item s2a.done -ErrorAction SilentlyContinue
$env:MB_OUT = 'diag_s2a.jsonl'
$env:MB_PLANS = 'D:\Research\moe-ssd-cpu\experiments\step35_longctx_2026-12-11\plans_v691.json'
$env:MB_ENV = 'LLAMA_MNEMO_KV_PROF=1;LLAMA_MNEMO_KV_DECODE_THREADS=8'; $env:MB_TAG = '_dt8'
python diag_bench.py M_ram@32 *> s2a_1.log
$env:MB_ENV = 'LLAMA_MNEMO_KV_PROF=1;LLAMA_MNEMO_KV_DECODE_THREADS=6'; $env:MB_TAG = '_dt6'
python diag_bench.py M_ram@32 *> s2a_2.log
$env:MB_ENV = 'GGML_SCHED_PROF=16;GGML_SCHED_PROF_ALL=1;LLAMA_MNEMO_KV_PROF=1'; $env:MB_TAG = '_profall'
python diag_bench.py Q_max@32 *> s2a_3.log
$env:MB_CACHE = 'D:\tmp\mb_cache'
$env:MB_ENV = 'GGML_SCHED_PROF=16;LLAMA_MNEMO_KV_PROF=1'; $env:MB_TAG = '_v691_prof'
python diag_bench.py M_max@128 *> s2a_4.log
"done" | Set-Content s2a.done
