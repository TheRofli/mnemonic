# Stage 2d: MiniCPM5 on the SSD at 128K: the plan as is (20% of the KV pages in RAM), the whole KV cache in RAM next to
# the same expert pool, and the whole KV cache in RAM with the pool smaller by the same amount (same total RAM).
# The 128K fill comes from the full-RAM plan's scratch prompt cache (same model, context and KV format).
Set-Location D:\Research\moe-ssd-cpu\experiments\step35_longctx_2026-12-11
while (-not (Test-Path s2c.done)) { Start-Sleep 10 }
Remove-Item s2d.done -ErrorAction SilentlyContinue
cmd /c "D:\Research\moe-ssd-cpu\experiments\step31_decode_speedup_2026-12-10\build_all_engines.bat" *> build_s2d.log
if (-not (Select-String -Path build_s2d.log -Pattern 'ALL ENGINES BUILT' -Quiet)) { "build failed" | Set-Content s2d.done; exit 1 }
if (-not (Test-Path D:\tmp\mb_cache\M128_ssd)) { Copy-Item D:\tmp\mb_cache\M128_ram D:\tmp\mb_cache\M128_ssd -Recurse }
$env:MB_OUT = 'diag_s2d.jsonl'
$env:MB_PLANS = 'D:\Research\moe-ssd-cpu\experiments\step35_longctx_2026-12-11\plans_v691.json'
$env:MB_CACHE = 'D:\tmp\mb_cache'
$dt = 'LLAMA_MNEMO_KV_DECODE_THREADS=8;LLAMA_MNEMO_KV_PROF=1'
$env:MB_ENV = $dt; $env:MB_TAG = '_s2d_plan'
python diag_bench.py M_ssd@128 *> s2d_1.log
$env:MB_ENV = "$dt;LLAMA_MNEMO_KV_RAM_FRAC=1.00;LLAMA_MNEMO_KV_MAX_RAM_PAGES=0"; $env:MB_TAG = '_s2d_kvram'
python diag_bench.py M_ssd@128 *> s2d_2.log
# the full KV cache is 1904 MiB at 128K (28 layers x 4096 pages x 16 KiB), of which the plan keeps ~112 MiB in RAM
$env:MB_ARGS = '--moe-ssd-mb=2970'; $env:MB_TAG = '_s2d_kvram_pool2970'
python diag_bench.py M_ssd@128 *> s2d_3.log
Remove-Item Env:MB_ARGS; Remove-Item Env:MB_CACHE
# Qwen4 with the tiled lightning indexer (prompts too): MAX at 32K and 128K
$env:MB_ENV = $dt; $env:MB_TAG = '_s2d'
python diag_bench.py Q_max@32 *> s2d_4.log
$env:MB_ENV = "GGML_SCHED_PROF=16;$dt"; $env:MB_TAG = '_s2d_prof'
python diag_bench.py Q_max@128 *> s2d_5.log
"done" | Set-Content s2d.done
