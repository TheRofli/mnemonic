$ErrorActionPreference = 'Continue'
$DIR = 'D:\Research\moe-ssd-cpu\experiments\step35_longctx_2026-12-11'
Set-Location $DIR
$PY = 'C:\Users\kanal\AppData\Local\Programs\Python\Python311\python.exe'

# Strict clean environment: zero profilers, zero overrides, zero prompt-cache shortcuts
foreach ($v in @('MB_ENV','MB_ARGS','MB_TAG','MB_NOSPEC','MB_CACHE','MB_EXE','GGML_SCHED_PROF','GGML_SCHED_PROF_ALL','LLAMA_MNEMO_KV_PROF','LLAMA_MNEMO_KV_VK_PROF')) {
    Remove-Item "Env:$v" -ErrorAction SilentlyContinue
}
$env:MB_PLANS = "$DIR\plans_v700.json"
$env:MB_OUT   = 'models_v700.jsonl'

Remove-Item "$DIR\models_v700.jsonl", "$DIR\v700_matrix.done", "$DIR\v700_matrix_progress.log" -ErrorAction SilentlyContinue

# 42 clean fresh arms:
# - All 30 MiniCPM5 + Qwen4 arms from v6.9.0 matrix + M_gen@128 + Q_gen@128 (32 arms)
# - 10 mneme-1 Preview arms (short, 32K, 128K across SSD / Full-RAM / GENERATE / MAX)
$arms = @(
    # Phase 1A: MiniCPM5 short + 32K + 128K (16 arms)
    'M_ssd@short', 'M_ram@short', 'M_lite@short', 'M_prompt@short', 'M_gen@short', 'M_max@short',
    'M_ssd@32', 'M_ram@32', 'M_lite@32', 'M_prompt@32', 'M_gen@32', 'M_max@32',
    'M_max@128', 'M_gen@128', 'M_ram@128', 'M_ssd@128',

    # Phase 1B: Qwen4 short + 32K + 128K (16 arms)
    'Q_ssd@short', 'Q_ram@short', 'Q_lite@short', 'Q_prompt@short', 'Q_gen@short', 'Q_max@short',
    'Q_ssd@32', 'Q_ram@32', 'Q_lite@32', 'Q_prompt@32', 'Q_gen@32', 'Q_max@32',
    'Q_max@128', 'Q_gen@128', 'Q_ram@128', 'Q_ssd@128',

    # Phase 2: mneme-1 Preview (15B-A2.5B) short + 32K + 128K (10 arms)
    'N_ssd@short', 'N_ram@short', 'N_max@short',
    'N_ssd@32', 'N_ram@32', 'N_gen@32', 'N_max@32',
    'N_max@128', 'N_ram@128', 'N_ssd@128'
)

$i = 0
foreach ($arm in $arms) {
    $i++
    $ts = Get-Date -Format 'HH:mm:ss'
    "[$ts] ($i/$($arms.Count)) START $arm" | Out-File -Append "$DIR\v700_matrix_progress.log" -Encoding utf8
    $safe = $arm.Replace('@', '_')
    & $PY "$DIR\diag_bench.py" $arm *> "$DIR\v700_${safe}.log"
    $ts2 = Get-Date -Format 'HH:mm:ss'
    "[$ts2] ($i/$($arms.Count)) END   $arm (rc=$LASTEXITCODE)" | Out-File -Append "$DIR\v700_matrix_progress.log" -Encoding utf8
}

"DONE $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Out-File "$DIR\v700_matrix.done" -Encoding utf8
