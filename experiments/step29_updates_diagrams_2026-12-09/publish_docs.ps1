$ErrorActionPreference = "Continue"
$S = "experiments/step29_updates_diagrams_2026-12-09"
$msg = Join-Path $env:TEMP "mnemo_docs_msg.txt"
@"
docs: How it works diagrams, release notes move to UPDATES.md

README keeps the overview: two diagrams (where the model lives, one layer of one token) in light and dark
variants. Every version's changes, v5.5 to v6.8.1, are in UPDATES.md.
"@ | Out-File -Encoding ascii $msg

# --- mneme-kv: direct commit ---
Set-Location D:\Research\mneme-kv
git add README.md UPDATES.md assets/diagrams
$kvmsg = Join-Path $env:TEMP "mnemekv_docs_msg.txt"
@"
docs: How it works diagrams, release notes move to UPDATES.md

README keeps the overview: two diagrams (where the KV cache lives, one decode step) in light and dark variants.
Changes of every version, v2.1 to v4.3, are in UPDATES.md.
"@ | Out-File -Encoding ascii $kvmsg
git commit -q -F $kvmsg
"mneme-kv commit: " + (git rev-parse HEAD)
git log -1 --format=%B | Select-String -Pattern "Co-Authored|Claude-Session" | ForEach-Object { "TRAILER FOUND: $_" }
git push -q origin main 2>&1 | ForEach-Object { "$_" }
"mneme-kv origin/main: " + (git rev-parse origin/main)

# --- mnemonic: local commit, then public commit without experiments ---
Set-Location D:\Research\moe-ssd-cpu
git add README.md UPDATES.md assets/diagrams
git add -f "$S/make_diagrams.py" "$S/render.ps1" "$S/edit_readmes.py" "$S/publish_docs.ps1"
git commit -q -F $msg
"local commit: " + (git rev-parse HEAD)
git fetch -q origin
$env:GIT_INDEX_FILE = Join-Path $env:TEMP "mnemo_pub_index"
if (Test-Path $env:GIT_INDEX_FILE) { Remove-Item $env:GIT_INDEX_FILE }
git read-tree HEAD
git rm --cached -r -q experiments
$tree = git write-tree
Remove-Item env:GIT_INDEX_FILE
$c = git commit-tree $tree -p origin/main -F $msg
"public commit: $c"
git diff --stat origin/main $c | Select-Object -Last 15
"experiments in public tree: " + ((git ls-tree -r --name-only $c | Select-String -Pattern "^experiments/" | Measure-Object).Count)
git push -q origin "${c}:refs/heads/main" 2>&1 | ForEach-Object { "$_" }
git fetch -q origin
"mnemonic origin/main: " + (git rev-parse origin/main)
