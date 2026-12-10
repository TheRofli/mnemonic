$ErrorActionPreference = "Continue"
Set-Location D:\Research\moe-ssd-cpu
$S = "experiments/step31_decode_speedup_2026-12-10"
$R = "$S/_release"
git add app README.md UPDATES.md engine/README.md engine/decode_sync.patch
git add -f "$S/srv_bench.py" "$S/srv_release.jsonl" "$S/run_srv_release.log" "$S/make_engine_patch.ps1" "$S/build_all_engines.bat" "$S/build_all.log" `
    "$R/bump_version.py" "$R/check_bins.py" "$R/notes_v683.md" "$R/msg_v683.txt" "$R/package_v683.log" "$R/publish_v683.ps1"
git commit -q -F "$R/msg_v683.txt"
"local commit: " + (git rev-parse HEAD)
git log -1 --format=%B | Select-String -Pattern "Co-Authored|Claude-Session" | ForEach-Object { "TRAILER FOUND: $_" }
git fetch -q origin
$env:GIT_INDEX_FILE = Join-Path $env:TEMP "mnemo_pub_index"
if (Test-Path $env:GIT_INDEX_FILE) { Remove-Item $env:GIT_INDEX_FILE }
git read-tree HEAD
git rm --cached -r -q experiments
$tree = git write-tree
Remove-Item env:GIT_INDEX_FILE
$c = git commit-tree $tree -p origin/main -F "$R/msg_v683.txt"
"public commit: $c"
git diff --stat origin/main $c | Select-Object -Last 16
"experiments in public tree: " + ((git ls-tree -r --name-only $c | Select-String -Pattern "^experiments/" | Measure-Object).Count)
git push -q origin "${c}:refs/heads/main" 2>&1 | ForEach-Object { "$_" }
git fetch -q origin
"origin/main: " + (git rev-parse origin/main)
gh release create v6.8.3 dist\mnemonic-setup-v6.8.3.exe dist\mnemonic-win64-v6.8.3.zip dist\SHA256SUMS.txt --target $c --title "mnemonic v6.8.3 - faster generation with GPU Assist" --notes-file "$R/notes_v683.md" 2>&1 | ForEach-Object { "$_" }
gh release view v6.8.3 2>&1 | Select-Object -First 12
