$ErrorActionPreference = "Continue"
Set-Location D:\Research\moe-ssd-cpu
$S = "experiments/step29_m0_selection_2026-12-09"
$R = "$S/_release"
git add app README.md UPDATES.md
git add -f "$S/hier_speed.py" "$S/hier_speed.jsonl" "$S/hier_speed_0.log" "$S/hier_speed_1.log" "$R/notes_v682.md" "$R/msg_v682.txt" "$R/package_v682.log" "$R/publish_v682.ps1"
git commit -q -F "$R/msg_v682.txt"
"local commit: " + (git rev-parse HEAD)
git log -1 --format=%B | Select-String -Pattern "Co-Authored|Claude-Session" | ForEach-Object { "TRAILER FOUND: $_" }
git fetch -q origin
$env:GIT_INDEX_FILE = Join-Path $env:TEMP "mnemo_pub_index"
if (Test-Path $env:GIT_INDEX_FILE) { Remove-Item $env:GIT_INDEX_FILE }
git read-tree HEAD
git rm --cached -r -q experiments
$tree = git write-tree
Remove-Item env:GIT_INDEX_FILE
$c = git commit-tree $tree -p origin/main -F "$R/msg_v682.txt"
"public commit: $c"
git diff --stat origin/main $c | Select-Object -Last 15
"experiments in public tree: " + ((git ls-tree -r --name-only $c | Select-String -Pattern "^experiments/" | Measure-Object).Count)
git push -q origin "${c}:refs/heads/main" 2>&1 | ForEach-Object { "$_" }
git fetch -q origin
"origin/main: " + (git rev-parse origin/main)
gh release create v6.8.2 dist\mnemonic-setup-v6.8.2.exe dist\mnemonic-win64-v6.8.2.zip dist\SHA256SUMS.txt --target $c --title "mnemonic v6.8.2 - better answers at long contexts" --notes-file "$R/notes_v682.md" 2>&1 | ForEach-Object { "$_" }
gh release view v6.8.2 --json tagName,isDraft,isPrerelease,assets -q '.tagName + " draft=" + (.isDraft|tostring) + " assets=" + ([.assets[].name]|join(","))'
