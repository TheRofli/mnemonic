# Stage 2c: pool spin, Qwen4 indexer/attention ordering; MiniCPM5 MAX at 128K with and without the KV split; Qwen4 MAX
# with all blocks on the GPU / more graph threads; quality gate (KLD at 128K) of mnemo-kv 5.1.
Set-Location D:\Research\moe-ssd-cpu\experiments\step35_longctx_2026-12-11
while (-not (Test-Path s2b.done)) { Start-Sleep 10 }
Remove-Item s2c.done -ErrorAction SilentlyContinue
cmd /c "D:\Research\moe-ssd-cpu\experiments\step31_decode_speedup_2026-12-10\build_all_engines.bat" *> build_s2c.log
$env:MB_OUT = 'diag_s2c.jsonl'
$env:MB_PLANS = 'D:\Research\moe-ssd-cpu\experiments\step35_longctx_2026-12-11\plans_v691.json'
$dt = 'LLAMA_MNEMO_KV_DECODE_THREADS=8'
$env:MB_ENV = "GGML_SCHED_PROF=16;$dt"; $env:MB_TAG = '_s2c_prof'
python diag_bench.py M_max@short *> s2c_1.log
$env:MB_CACHE = 'D:\tmp\mb_cache'
$env:MB_ENV = "GGML_SCHED_PROF=16;LLAMA_MNEMO_KV_PROF=1;$dt"; $env:MB_TAG = '_s2c_split7'
python diag_bench.py M_max@128 *> s2c_2.log
$env:MB_CACHE = 'D:\tmp\mb_cache_nosplit'
$env:MB_ENV = "GGML_SCHED_PROF=16;LLAMA_MNEMO_KV_PROF=1;$dt;LLAMA_KV_GPU_LAYERS=0;LLAMA_MNEMO_KV_SPLIT=0"; $env:MB_TAG = '_s2c_split0'
python diag_bench.py M_max@128 *> s2c_3.log
Remove-Item Env:MB_CACHE
$env:MB_ENV = "LLAMA_MNEMO_KV_PROF=1;$dt"; $env:MB_TAG = '_s2c'
python diag_bench.py Q_max@32 *> s2c_4.log
$env:MB_ARGS = '-ngl=41'; $env:MB_TAG = '_s2c_ngl41'
python diag_bench.py Q_max@32 *> s2c_5.log
$env:MB_ARGS = '-t=8'; $env:MB_TAG = '_s2c_t8'
python diag_bench.py Q_max@32 *> s2c_6.log
Remove-Item Env:MB_ARGS
$env:MB_CACHE = 'D:\tmp\mb_cache'
$env:MB_ENV = "LLAMA_MNEMO_KV_PROF=1;$dt"; $env:MB_TAG = '_s2c'
python diag_bench.py M_ram@128 *> s2c_7.log
Remove-Item Env:MB_CACHE
$env:KLD_ENV = $dt
python kld_s2.py base128 *> s2c_8.log
"done" | Set-Content s2c.done
