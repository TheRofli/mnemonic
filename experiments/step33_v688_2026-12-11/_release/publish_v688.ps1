$ErrorActionPreference = "Continue"
Set-Location D:\Research\moe-ssd-cpu
$S = "experiments/step33_v688_2026-12-11"
$R = "$S/_release"
git add app README.md UPDATES.md docs engine
git add -f "$S/RESULTS.md" "$S/srv_mtp_self.jsonl" "$S/srv_v688_nomtp.jsonl" "$S/srv_v688_mtp_crop.jsonl" "$S/srv_split.jsonl" `
    "$S/srv_kvgpu.jsonl" "$S/srv_v688_matrix.jsonl" "$S/srv_m8_ab.jsonl" "$S/kld_v688.jsonl" "$S/cache_check.jsonl" `
    "$S/plans_v688.json" "$S/export_plans_v688.fsx" "$S/make_self_mtp_plans.py" "$S/make_noff_plans.py" "$S/make_split_plans.py" `
    "$S/make_kvgpu_plans.py" "$S/mtp_loadlog.py" "$S/cache_check.py" "$S/kld_v688.py" "$S/make_engine_patch_v688.ps1" `
    "$S/apply_kv_split.py" "$S/apply_mtp_cpu_attn.py" "$S/apply_mtp_crop.py" "$S/apply_kv_gpu_layers.py" `
    "$R/bump_version_688.py" "$R/check_bins.py" "$R/msg_v688.txt" "$R/notes_v688.md" "$R/msg_docs_v688_kv.txt" `
    "$R/package_v688.log" "$R/publish_v688.ps1" "$R/fill_docs_v688.py" "$R/fill_mnemekv_v688.py"
git commit -q -F "$R/msg_v688.txt"
"local commit: " + (git rev-parse HEAD)
git log -1 --format=%B | Select-String -Pattern "Co-Authored|Claude-Session" | ForEach-Object { "TRAILER FOUND: $_" }
git fetch -q origin
$env:GIT_INDEX_FILE = Join-Path $env:TEMP "mnemo_pub_index"
if (Test-Path $env:GIT_INDEX_FILE) { Remove-Item $env:GIT_INDEX_FILE }
git read-tree HEAD
git rm --cached -r -q experiments
$tree = git write-tree
Remove-Item env:GIT_INDEX_FILE
$c = git commit-tree $tree -p origin/main -F "$R/msg_v688.txt"
"public commit: $c"
git diff --stat origin/main $c | Select-Object -Last 25
"experiments in public tree: " + ((git ls-tree -r --name-only $c | Select-String -Pattern "^experiments/" | Measure-Object).Count)
git push -q origin "${c}:refs/heads/main" 2>&1 | ForEach-Object { "$_" }
git fetch -q origin
"origin/main: " + (git rev-parse origin/main)
gh release create v6.8.8 dist\mnemonic-setup-v6.8.8.exe dist\mnemonic-win64-v6.8.8.zip dist\SHA256SUMS.txt --target $c --title "mnemonic v6.8.8 - Qwen4 drafts with its own MTP block, MAX up to 2.5 GB for Qwen4, three-tier KV cache" --notes-file "$R/notes_v688.md" 2>&1 | ForEach-Object { "$_" }
gh release view v6.8.8 --json tagName,assets --jq '{tag: .tagName, assets: [.assets[] | {name, size, state}]}' 2>&1

# mneme-kv: docs only
Set-Location D:\Research\mneme-kv
git add README.md UPDATES.md docs/BENCHMARKS.md
git commit -q -F "D:\Research\moe-ssd-cpu\$R\msg_docs_v688_kv.txt"
git log -1 --format=%B | Select-String -Pattern "Co-Authored|Claude-Session" | ForEach-Object { "TRAILER FOUND: $_" }
git show --stat --format="%h %s" HEAD | Select-Object -First 8
git push -q origin HEAD:main 2>&1 | ForEach-Object { "$_" }
git fetch -q origin
"mneme-kv origin/main: " + (git rev-parse origin/main) + "  HEAD: " + (git rev-parse HEAD)
