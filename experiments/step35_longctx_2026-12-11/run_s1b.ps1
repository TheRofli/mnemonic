# Stage 1b: where Qwen4's GPU path still loses time at 32K against its short-context plan (split profiles, new plans).
Set-Location D:\Research\moe-ssd-cpu\experiments\step35_longctx_2026-12-11
while (-not (Test-Path s1a.done)) { Start-Sleep 10 }
Remove-Item s1b.done -ErrorAction SilentlyContinue
$env:MB_OUT = 'diag_s1b.jsonl'
$env:MB_PLANS = 'D:\Research\moe-ssd-cpu\experiments\step35_longctx_2026-12-11\plans_v691.json'
$env:MB_ENV = 'GGML_SCHED_PROF=16;LLAMA_MNEMO_KV_PROF=1'
$env:MB_TAG = '_v691_prof'
python diag_bench.py Q_max@short *> s1b_1.log
python diag_bench.py Q_max@32 *> s1b_2.log
"done" | Set-Content s1b.done
