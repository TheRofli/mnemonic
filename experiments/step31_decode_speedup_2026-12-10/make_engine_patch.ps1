# engine/decode_sync.patch: the step31 engine fixes as a patch against the engine source before them (applied after gpu_mode.patch)
$ErrorActionPreference = 'Stop'
$d = 'D:\Research\moe-ssd-cpu\experiments\step31_decode_speedup_2026-12-10'
$ll = 'D:\Research\moe-ssd-cpu\third_party\llama.cpp'
$tmp = Join-Path $env:TEMP 'mnemo_patch_step31'
if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
$files = @(@('_orig_ggml-backend.h', 'ggml/include/ggml-backend.h'), @('_orig_ggml-backend.cpp', 'ggml/src/ggml-backend.cpp'), @('_orig_llama-context.cpp', 'src/llama-context.cpp'))
foreach ($f in $files) {
    $a = Join-Path $tmp ('a/' + $f[1]); $b = Join-Path $tmp ('b/' + $f[1])
    New-Item -ItemType Directory -Force (Split-Path $a) | Out-Null; New-Item -ItemType Directory -Force (Split-Path $b) | Out-Null
    Copy-Item (Join-Path $d $f[0]) $a; Copy-Item (Join-Path $ll $f[1]) $b
}
Push-Location $tmp
$out = & git -c core.autocrlf=false diff --no-index --no-prefix a b
Pop-Location
# headers come out as "a/<path>" / "b/<path>" already (the folders are named a and b)
$out = $out -replace '^(diff --git )a/(\S+) b/(\S+)$', '$1a/$2 b/$3'
[IO.File]::WriteAllText('D:\Research\moe-ssd-cpu\engine\decode_sync.patch', (($out -join "`n") + "`n"), (New-Object Text.UTF8Encoding($false)))
Push-Location $ll
git apply -R --check --ignore-whitespace D:\Research\moe-ssd-cpu\engine\decode_sync.patch
if ($LASTEXITCODE -eq 0) { "reverse-apply check on the current engine source: OK" } else { "reverse-apply check FAILED" }
Pop-Location
(Get-Content D:\Research\moe-ssd-cpu\engine\decode_sync.patch | Select-String '^(diff|\+\+\+|---) ').Line
