$ErrorActionPreference = "Continue"
Set-Location D:\Research\moe-ssd-cpu
$S = "experiments/step32_partial_offload_2026-12-10"
$R = "$S/_release"
$S31 = "experiments/step31_decode_speedup_2026-12-10"
git add app README.md UPDATES.md docs engine
git add -f "$S/RESULTS.md" "$S/srv_matrix.jsonl" "$S/srv_matrix_ceiling.jsonl" "$S/srv_mtp.jsonl" "$S/srv_mtp_fixed.jsonl" `
    "$S/kld_v686.jsonl" "$S/kld_v686.py" "$S/plans_matrix.json" "$S/plans_mtp.json" "$S/export_plans_matrix.fsx" "$S/export_plans_mtp.fsx" `
    "$S/docs_tables.py" "$S/fill_docs.py" "$S/docs_section9.md" "$S/text_check_v686.log" "$S31/srv_bench.py" "$S31/kvram_text.py" `
    "$S31/kvram_text.jsonl" "$R/bump_version_687.py" "$R/msg_v687.txt" "$R/notes_v687.md" "$R/msg_docs_v686_kv.txt" `
    "$R/package_v687.log" "$R/publish_v687.ps1"
git commit -q -F "$R/msg_v687.txt"
"local commit: " + (git rev-parse HEAD)
git log -1 --format=%B | Select-String -Pattern "Co-Authored|Claude-Session" | ForEach-Object { "TRAILER FOUND: $_" }
git fetch -q origin
$env:GIT_INDEX_FILE = Join-Path $env:TEMP "mnemo_pub_index"
if (Test-Path $env:GIT_INDEX_FILE) { Remove-Item $env:GIT_INDEX_FILE }
git read-tree HEAD
git rm --cached -r -q experiments
$tree = git write-tree
Remove-Item env:GIT_INDEX_FILE
$c = git commit-tree $tree -p origin/main -F "$R/msg_v687.txt"
"public commit: $c"
git diff --stat origin/main $c | Select-Object -Last 20
"experiments in public tree: " + ((git ls-tree -r --name-only $c | Select-String -Pattern "^experiments/" | Measure-Object).Count)
git push -q origin "${c}:refs/heads/main" 2>&1 | ForEach-Object { "$_" }
git fetch -q origin
"origin/main: " + (git rev-parse origin/main)
gh release create v6.8.7 dist\mnemonic-setup-v6.8.7.exe dist\mnemonic-win64-v6.8.7.zip dist\SHA256SUMS.txt --target $c --title "mnemonic v6.8.7 - GPU Assist stays within its VRAM with the Qwen4 MTP draft" --notes-file "$R/notes_v687.md" 2>&1 | ForEach-Object { "$_" }
gh release view v6.8.7 --json tagName,assets --jq '{tag: .tagName, assets: [.assets[] | {name, size, state}]}' 2>&1

# mneme-kv: docs only
Set-Location D:\Research\mneme-kv
git add README.md UPDATES.md docs/BENCHMARKS.md
git commit -q -F "D:\Research\moe-ssd-cpu\$R\msg_docs_v686_kv.txt"
git log -1 --format=%B | Select-String -Pattern "Co-Authored|Claude-Session" | ForEach-Object { "TRAILER FOUND: $_" }
git show --stat --format="%h %s" HEAD | Select-Object -First 8
git push -q origin HEAD:main 2>&1 | ForEach-Object { "$_" }
git fetch -q origin
"mneme-kv origin/main: " + (git rev-parse origin/main) + "  HEAD: " + (git rev-parse HEAD)
