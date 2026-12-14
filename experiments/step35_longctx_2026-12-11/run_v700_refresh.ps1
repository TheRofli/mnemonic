$ErrorActionPreference = 'Continue'
$DIR = 'D:\Research\moe-ssd-cpu\experiments\step35_longctx_2026-12-11'
Set-Location $DIR
$PY = 'C:\Users\kanal\AppData\Local\Programs\Python\Python311\python.exe'

foreach ($v in @('MB_ENV','MB_ARGS','MB_TAG','MB_NOSPEC','MB_CACHE','MB_EXE','GGML_SCHED_PROF','GGML_SCHED_PROF_ALL','LLAMA_MNEMO_KV_PROF','LLAMA_MNEMO_KV_VK_PROF')) {
    Remove-Item "Env:$v" -ErrorAction SilentlyContinue
}
$env:MB_PLANS = "$DIR\plans_v700.json"
$env:MB_OUT   = 'models_v700_refresh.jsonl'

Remove-Item "$DIR\models_v700_refresh.jsonl", "$DIR\v700_refresh.done", "$DIR\v700_refresh_progress.log" -ErrorAction SilentlyContinue

# 37 clean arms on truly idle PC (after restarting hung logioptionsplus_agent + fixing N32_max VRAM ceiling):
$arms = @(
    # Phase 1: MiniCPM5 all 16 arms (short + 32K + 128K)
    'M_ssd@short', 'M_ram@short', 'M_lite@short', 'M_prompt@short', 'M_gen@short', 'M_max@short',
    'M_ssd@32', 'M_ram@32', 'M_lite@32', 'M_prompt@32', 'M_gen@32', 'M_max@32',
    'M_max@128', 'M_gen@128', 'M_ram@128', 'M_ssd@128',

    # Phase 2: mneme-1 Preview (8 arms incl. fixed N_max@32 q8_0/q4_0 <= 2048 MiB)
    'N_ssd@short', 'N_ram@short', 'N_max@short',
    'N_ssd@32', 'N_ram@32', 'N_gen@32', 'N_max@32',
    'N_max@128',

    # Phase 3: Qwen4 short + 32K + Q_max@128 (13 arms)
    'Q_ssd@short', 'Q_ram@short', 'Q_lite@short', 'Q_prompt@short', 'Q_gen@short', 'Q_max@short',
    'Q_ssd@32', 'Q_ram@32', 'Q_lite@32', 'Q_prompt@32', 'Q_gen@32', 'Q_max@32',
    'Q_max@128'
)

$i = 0
foreach ($arm in $arms) {
    $i++
    $ts = Get-Date -Format 'HH:mm:ss'
    "[$ts] ($i/$($arms.Count)) START $arm" | Out-File -Append "$DIR\v700_refresh_progress.log" -Encoding utf8
    $safe = $arm.Replace('@', '_')
    & $PY "$DIR\diag_bench.py" $arm *> "$DIR\v700_ref_${safe}.log"
    $ts2 = Get-Date -Format 'HH:mm:ss'
    "[$ts2] ($i/$($arms.Count)) END   $arm (rc=$LASTEXITCODE)" | Out-File -Append "$DIR\v700_refresh_progress.log" -Encoding utf8
}

"DONE $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Out-File "$DIR\v700_refresh.done" -Encoding utf8
