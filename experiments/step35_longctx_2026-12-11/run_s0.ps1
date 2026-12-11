# Stage 0 diagnostics, one run at a time (started through WMI, outside the Claude app's process tree).
# GGML_SCHED_PROF synchronizes after every split: the tok/s of these runs are not comparable, the breakdown is the point.
Set-Location D:\Research\moe-ssd-cpu\experiments\step35_longctx_2026-12-11
Remove-Item s0.done -ErrorAction SilentlyContinue
$env:MB_OUT = 'diag_s0.jsonl'
$env:MB_ENV = 'GGML_SCHED_PROF=16;LLAMA_MNEMO_KV_PROF=1'
$env:MB_TAG = '_prof'
python diag_bench.py Q_max@32 *> s0_q_max_console.log
$env:MB_NOSPEC = '1'; $env:MB_TAG = '_prof_nomtp'
python diag_bench.py Q_max@32 *> s0_q_max_nomtp_console.log
Remove-Item Env:MB_NOSPEC; $env:MB_TAG = '_prof'
python diag_bench.py Q_ram@32 *> s0_q_ram_console.log
$env:MB_ENV = 'LLAMA_MNEMO_KV_PROF=1'
python diag_bench.py M_ram@32 *> s0_m_ram_console.log
"done" | Set-Content s0.done
