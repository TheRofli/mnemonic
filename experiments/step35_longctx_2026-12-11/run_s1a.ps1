# Stage 1a: KV in RAM in Full RAM plans (plans_v691) and the MTP layer reading only the picked cells (LLAMA_QSA_ROWS).
# A/B at 32K, one run at a time; generated token ids are recorded to compare outputs.
Set-Location D:\Research\moe-ssd-cpu\experiments\step35_longctx_2026-12-11
Remove-Item s1a.done -ErrorAction SilentlyContinue
$env:MB_OUT = 'diag_s1a.jsonl'
$env:MB_ENV = 'LLAMA_MNEMO_KV_PROF=1'
# Qwen4 GPU MAX: old plan, rows off / rows on; then the new plan (KV in RAM) with rows
$env:MB_TAG = '_v690_rows0'; $env:MB_ENV = 'LLAMA_MNEMO_KV_PROF=1;LLAMA_QSA_ROWS=0'
python diag_bench.py Q_max@32 *> s1a_1.log
$env:MB_TAG = '_v690_rows1'; $env:MB_ENV = 'LLAMA_MNEMO_KV_PROF=1'
python diag_bench.py Q_max@32 *> s1a_2.log
$env:MB_PLANS = 'D:\Research\moe-ssd-cpu\experiments\step35_longctx_2026-12-11\plans_v691.json'
$env:MB_TAG = '_v691'
python diag_bench.py Q_max@32 *> s1a_3.log
python diag_bench.py Q_ram@32 *> s1a_4.log
# MiniCPM5 Full RAM: KV 20% RAM (old plan) vs all in RAM (new plan), same build
python diag_bench.py M_ram@32 *> s1a_5.log
Remove-Item Env:MB_PLANS; $env:MB_TAG = '_v690'
python diag_bench.py M_ram@32 *> s1a_6.log
"done" | Set-Content s1a.done
