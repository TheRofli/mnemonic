# Does engine/ (patch series + copied sources) reproduce the engine source tree in third_party/llama.cpp?
# A clean worktree of the upstream commit, the patches applied in the README order, the engine files copied, then every
# changed / added file compared with the working tree.
param([string]$Tag = "check")
$ErrorActionPreference = "Continue"
$R = "D:\Research\moe-ssd-cpu"
$ll = "$R\third_party\llama.cpp"
$wt = "D:\tmp\llama_patchcheck_$Tag"
Push-Location $ll
if (Test-Path $wt) { git worktree remove --force $wt 2>$null; if (Test-Path $wt) { Remove-Item -Recurse -Force $wt } }
git worktree add -q --detach $wt HEAD
Pop-Location
$readme = Get-Content "$R\engine\README.md" -Raw
$order = [regex]::Match($readme, 'Apply order: (.+?)\.\s*\r?\n').Groups[1].Value -split ',\s*' | ForEach-Object { $_.Trim('` ') }
Push-Location $wt
foreach ($p in $order) {
    $out = git apply --whitespace=nowarn "$R\engine\$p" 2>&1
    if ($LASTEXITCODE -ne 0) { "APPLY FAILED: $p"; $out | Select-Object -First 5; Pop-Location; exit 1 }
}
Pop-Location
"applied: $($order -join ', ')"
# engine sources (README step 3)
$kvName = if (Test-Path "$R\engine\llama-mnemo-kv.cpp") { "mnemo" } else { "mneme" }
Copy-Item "$R\engine\ggml-moe-ssd.h" "$wt\ggml\include\" -Force
Copy-Item "$R\engine\ggml-moe-ssd.h" "$wt\ggml\src\ggml-cpu\" -Force
Copy-Item "$R\engine\ggml-moe-ssd.cpp" "$wt\ggml\src\ggml-cpu\" -Force
Copy-Item "$R\engine\minicpm5-moe.cpp" "$wt\src\models\" -Force
Copy-Item "$R\engine\llama-$kvName-kv.h", "$R\engine\llama-$kvName-kv.cpp" "$wt\src\" -Force
if (Test-Path "$R\engine\llama-$kvName-kv-vk.cpp") {
    Copy-Item "$R\engine\llama-$kvName-kv-vk.h", "$R\engine\llama-$kvName-kv-vk.cpp" "$wt\src\" -Force
}
if (Test-Path "$R\engine\${kvName}_kv_vk") {
    Copy-Item "$R\engine\${kvName}_kv_vk" "$wt\src\" -Recurse -Force
}
Copy-Item "$R\engine\${kvName}_kv" "$wt\src\" -Recurse -Force
# compare: every file the working tree changed or added (sources only)
Push-Location $ll
$changed = @(git diff --name-only HEAD) + @(git ls-files -o --exclude-standard | Where-Object { $_ -notmatch '^build' })
Pop-Location
$bad = 0
foreach ($f in $changed) {
    $a = "$ll\$f"; $b = "$wt\$f"
    if (-not (Test-Path $b)) { "MISSING in patched tree: $f"; $bad++; continue }
    $ha = (Get-FileHash $a).Hash; $hb = (Get-FileHash $b).Hash
    if ($ha -ne $hb) {
        $ta = ([IO.File]::ReadAllText($a)).Replace("`r`n", "`n"); $tb = ([IO.File]::ReadAllText($b)).Replace("`r`n", "`n")
        if ($ta -ne $tb) { "DIFFERS: $f"; $bad++ }
    }
}
Push-Location $wt
$extra = @(git diff --name-only HEAD) + @(git ls-files -o --exclude-standard)
Pop-Location
foreach ($f in $extra) { if (-not (Test-Path "$ll\$f")) { "EXTRA in patched tree: $f"; $bad++ } }
"compared $($changed.Count) files: $bad problems"
Push-Location $ll; git worktree remove --force $wt; Pop-Location
