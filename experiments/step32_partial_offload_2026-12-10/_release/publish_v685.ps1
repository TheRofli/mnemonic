$ErrorActionPreference = "Continue"
Set-Location D:\Research\moe-ssd-cpu
$S = "experiments/step32_partial_offload_2026-12-10"
$R = "$S/_release"
$S31 = "experiments/step31_decode_speedup_2026-12-10"
git add app README.md UPDATES.md
git add -f "$S/RESULTS.md" "$S/srv_tiers.jsonl" "$S/splits.ps1" "$S/gguf_info.py" "$S/plan_dump.fsx" "$S/plan_dump.txt" `
    "$S/pinned_logits.diff" "$S31/srv_bench.py" "$S/srv_128k.jsonl" "$S/export_plans.fsx" "$S/plans_128k.json" "$S/bench_kvram.ps1" `
    "$S/srv_splits.py" "$S/rs_offload.diff" "$S/plan_dump2.fsx" "$S/splits_rs.ps1" "$R/bump_version_685.py" `
    "$R/bump_version.py" "$R/msg_v685.txt" "$R/notes_v685.md" "$R/package_v685.log" "$R/publish_v685.ps1"
git commit -q -F "$R/msg_v685.txt"
"local commit: " + (git rev-parse HEAD)
git log -1 --format=%B | Select-String -Pattern "Co-Authored|Claude-Session" | ForEach-Object { "TRAILER FOUND: $_" }
git fetch -q origin
$env:GIT_INDEX_FILE = Join-Path $env:TEMP "mnemo_pub_index"
if (Test-Path $env:GIT_INDEX_FILE) { Remove-Item $env:GIT_INDEX_FILE }
git read-tree HEAD
git rm --cached -r -q experiments
$tree = git write-tree
Remove-Item env:GIT_INDEX_FILE
$c = git commit-tree $tree -p origin/main -F "$R/msg_v685.txt"
"public commit: $c"
git diff --stat origin/main $c | Select-Object -Last 20
"experiments in public tree: " + ((git ls-tree -r --name-only $c | Select-String -Pattern "^experiments/" | Measure-Object).Count)
git push -q origin "${c}:refs/heads/main" 2>&1 | ForEach-Object { "$_" }
git fetch -q origin
"origin/main: " + (git rev-parse origin/main)
gh release create v6.8.5 dist\mnemonic-setup-v6.8.5.exe dist\mnemonic-win64-v6.8.5.zip dist\SHA256SUMS.txt --target $c --title "mnemonic v6.8.5 - GENERATE and MAX at long contexts" --notes-file "$R/notes_v685.md" 2>&1 | ForEach-Object { "$_" }
gh release view v6.8.5 2>&1 | Select-Object -First 12
