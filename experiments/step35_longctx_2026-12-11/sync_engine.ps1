# Bring engine/ (and the mnemo-kv library repo) in line with the working tree of third_party/llama.cpp:
#  1. copied sources (mnemo-kv, llama-mnemo-kv.*, ggml-moe-ssd.*, minicpm5-moe.cpp) from the tree to engine/ and the library;
#  2. every upstream file whose tree state differs from "series applied" goes into engine/$Patch (appended to the
#     README apply order if new). The patch is regenerated from scratch on each call.
param([string]$Patch = "longctx_decode.patch")
$ErrorActionPreference = "Continue"
$R = "D:\Research\moe-ssd-cpu"
$ll = "$R\third_party\llama.cpp"
$lib = "D:\Research\mneme-kv"
$wt = "D:\tmp\llama_stagepatch"

# 1. copied sources
$kvt = "$ll\src\mnemo_kv"
Get-ChildItem $kvt -Recurse -File | ForEach-Object {
    $rel = $_.FullName.Substring($kvt.Length + 1)
    Copy-Item $_.FullName "$R\engine\mnemo_kv\$rel" -Force
    $dst = if ($rel -like "include\*") { "$lib\$rel" } else { "$lib\src\$rel" }
    Copy-Item $_.FullName $dst -Force
}
Copy-Item "$ll\src\llama-mnemo-kv.cpp", "$ll\src\llama-mnemo-kv.h", "$ll\src\llama-mnemo-kv-vk.cpp", "$ll\src\llama-mnemo-kv-vk.h" "$R\engine\" -Force
$vkSrc = "$ll\src\mnemo_kv_vk"
if (Test-Path $vkSrc) {
    $vkDst = "$R\engine\mnemo_kv_vk"
    New-Item -ItemType Directory -Force -Path "$vkDst\shaders" | Out-Null
    Get-ChildItem $vkSrc -Recurse -File | ForEach-Object {
        $rel = $_.FullName.Substring($vkSrc.Length + 1)
        $dst = Join-Path $vkDst $rel
        New-Item -ItemType Directory -Force -Path (Split-Path $dst -Parent) | Out-Null
        Copy-Item $_.FullName $dst -Force
    }
}
Copy-Item "$ll\ggml\src\ggml-cpu\ggml-moe-ssd.cpp", "$ll\ggml\src\ggml-cpu\ggml-moe-ssd.h" "$R\engine\" -Force
Copy-Item "$ll\src\models\minicpm5-moe.cpp" "$R\engine\" -Force
"copied sources synced"

# 2. the stage patch: series (without $Patch) applied in a clean worktree, then diff against the tree
$readmePath = "$R\engine\README.md"
$readme = [IO.File]::ReadAllText($readmePath)
$order = [regex]::Match($readme, 'Apply order: (.+?)\.\s*\r?\n').Groups[1].Value -split ',\s*' | ForEach-Object { $_.Trim('` ') }
$base = @($order | Where-Object { $_ -ne $Patch })
Push-Location $ll
if (Test-Path $wt) { git worktree remove --force $wt 2>$null; if (Test-Path $wt) { Remove-Item -Recurse -Force $wt } }
git worktree add -q --detach $wt HEAD
Pop-Location
Push-Location $wt
foreach ($p in $base) {
    $out = git apply --whitespace=nowarn "$R\engine\$p" 2>&1
    if ($LASTEXITCODE -ne 0) { "APPLY FAILED: $p"; $out | Select-Object -First 5; Pop-Location; exit 1 }
}
git add -A 2>$null; git -c user.name=x -c user.email=x@x commit -q -m series 2>$null
Pop-Location
Push-Location $ll
$tracked = @(git diff --name-only HEAD)
Pop-Location
$n = 0
foreach ($f in $tracked) {
    $ta = ([IO.File]::ReadAllText("$ll\$f")).Replace("`r`n", "`n")
    $tb = if (Test-Path "$wt\$f") { ([IO.File]::ReadAllText("$wt\$f")).Replace("`r`n", "`n") } else { "" }
    if ($ta -ne $tb) {
        # keep the line endings the patched worktree file has, so the patch holds only real changes
        $raw = if (Test-Path "$wt\$f") { [IO.File]::ReadAllText("$wt\$f") } else { "" }
        $out = if ($raw.Contains("`r`n")) { $ta.Replace("`n", "`r`n") } else { $ta }
        [IO.File]::WriteAllText("$wt\$f", $out, (New-Object System.Text.UTF8Encoding($false)))
        $n++; "  stage change: $f"
    }
}
if ($n -gt 0) {
    Push-Location $wt
    git diff --no-color "--output=$R\engine\$Patch" HEAD
    Pop-Location
    if ($order -notcontains $Patch) {
        $newOrder = (($order + $Patch) | ForEach-Object { '`' + $_ + '`' }) -join ", "
        $rx = [regex]'Apply order: (.+?)\.(\s*\r?\n)'
        $readme = $rx.Replace($readme, { param($m) "Apply order: $newOrder." + $m.Groups[2].Value }, 1)
        [IO.File]::WriteAllText($readmePath, $readme)
        "README apply order: $newOrder"
    }
    "wrote engine\$Patch ($n files)"
} else { "no stage changes" }
Push-Location $ll; git worktree remove --force $wt; Pop-Location
