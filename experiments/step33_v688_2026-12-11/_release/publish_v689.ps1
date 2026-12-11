$ErrorActionPreference = "Continue"
Set-Location D:\Research\moe-ssd-cpu
$S = "experiments/step33_v688_2026-12-11"
$R = "$S/_release"
# release notes: the UPDATES entry without heading / date, absolute links
$u = [IO.File]::ReadAllText("$PWD\UPDATES.md")
$a = $u.IndexOf("## v6.8.9"); $b = $u.IndexOf("## v6.8.8")
$body = $u.Substring($a, $b - $a).Replace("`r`n", "`n")
$body = $body.Substring($body.IndexOf("*2026-12-11*") + 12).Trim("`n")
$notes = "GPU Assist forecasts match the measured speeds; Qwen4 downloads 2 GB less.`n`n" + $body + "`n`nFull history: [UPDATES.md](https://github.com/TheRofli/mnemonic/blob/main/UPDATES.md).`n`nFiles: mnemonic-setup-v6.8.9.exe (installer), mnemonic-win64-v6.8.9.zip (portable), SHA256SUMS.txt.`n"
[IO.File]::WriteAllText("$PWD\$R\notes_v689.md", $notes, (New-Object Text.UTF8Encoding($false)))
git add app UPDATES.md docs
git add -f "$S/apply_no_qwen_draft.py" "$S/apply_forecast_calib.py" "$R/docs_v689.py" "$R/msg_v689.txt" "$R/notes_v689.md" `
    "$R/package_v689.log" "$R/publish_v689.ps1"
git commit -q -F "$R/msg_v689.txt"
"local commit: " + (git rev-parse HEAD)
git log -1 --format=%B | Select-String -Pattern "Co-Authored|Claude-Session" | ForEach-Object { "TRAILER FOUND: $_" }
git fetch -q origin
$env:GIT_INDEX_FILE = Join-Path $env:TEMP "mnemo_pub_index"
if (Test-Path $env:GIT_INDEX_FILE) { Remove-Item $env:GIT_INDEX_FILE }
git read-tree HEAD
git rm --cached -r -q experiments
$tree = git write-tree
Remove-Item env:GIT_INDEX_FILE
$c = git commit-tree $tree -p origin/main -F "$R/msg_v689.txt"
"public commit: $c"
git diff --stat origin/main $c | Select-Object -Last 15
"experiments in public tree: " + ((git ls-tree -r --name-only $c | Select-String -Pattern "^experiments/" | Measure-Object).Count)
git push -q origin "${c}:refs/heads/main" 2>&1 | ForEach-Object { "$_" }
git fetch -q origin
"origin/main: " + (git rev-parse origin/main)
gh release create v6.8.9 dist\mnemonic-setup-v6.8.9.exe dist\mnemonic-win64-v6.8.9.zip dist\SHA256SUMS.txt --target $c --title "mnemonic v6.8.9 - GPU Assist forecasts match the measured speeds; Qwen4 downloads 2 GB less" --notes-file "$R/notes_v689.md" 2>&1 | ForEach-Object { "$_" }
gh release view v6.8.9 --json tagName,assets --jq '{tag: .tagName, assets: [.assets[] | {name, size, state}]}' 2>&1
