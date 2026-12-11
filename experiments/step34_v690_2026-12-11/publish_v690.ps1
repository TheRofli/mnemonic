$ErrorActionPreference = "Continue"
Set-Location D:\Research\moe-ssd-cpu
$S = "experiments/step34_v690_2026-12-11"
# release notes: the UPDATES entry without heading / date, absolute links
$u = [IO.File]::ReadAllText("$PWD\UPDATES.md")
$a = $u.IndexOf("## v6.9.0"); $b = $u.IndexOf("## v6.8.9")
$body = $u.Substring($a, $b - $a).Replace("`r`n", "`n")
$body = $body.Substring($body.IndexOf("*2026-12-11*") + 12).Trim("`n")
$notes = "mneme-kv is now mnemo-kv; LFM2.5 leaves the model list; README numbers measured on a filled context.`n`n" + $body +
  "`n`nEvery run: [docs/BENCHMARKS.md, section 11](https://github.com/TheRofli/mnemonic/blob/main/docs/BENCHMARKS.md). " +
  "Full history: [UPDATES.md](https://github.com/TheRofli/mnemonic/blob/main/UPDATES.md).`n`n" +
  "Files: mnemonic-setup-v6.9.0.exe (installer), mnemonic-win64-v6.9.0.zip (portable), SHA256SUMS.txt.`n"
[IO.File]::WriteAllText("$PWD\$S\notes_v690.md", $notes, (New-Object Text.UTF8Encoding($false)))
git add -u
git add app/Tests/V690Tests.cs docs/benchmarks/v690_filled_context.jsonl
git add -f $S
git commit -q -F "$S/msg_v690.txt"
"local commit: " + (git rev-parse HEAD)
git log -1 --format=%B | Select-String -Pattern "Co-Authored|Claude-Session" | ForEach-Object { "TRAILER FOUND: $_" }
git fetch -q origin
$env:GIT_INDEX_FILE = Join-Path $env:TEMP "mnemo_pub_index"
if (Test-Path $env:GIT_INDEX_FILE) { Remove-Item $env:GIT_INDEX_FILE }
git read-tree HEAD
git rm --cached -r -q experiments
$tree = git write-tree
Remove-Item env:GIT_INDEX_FILE
$c = git commit-tree $tree -p origin/main -F "$S/msg_v690.txt"
"public commit: $c"
git diff --stat origin/main $c | Select-Object -Last 3
"experiments in public tree: " + ((git ls-tree -r --name-only $c | Select-String -Pattern "^experiments/" | Measure-Object).Count)
"old names in public tree (outside raw logs and UPDATES history): " + ((git grep -I -l -i "mneme" $c -- . ":!docs/benchmarks" ":!UPDATES.md" | Measure-Object).Count)
git push -q origin "${c}:refs/heads/main" 2>&1 | ForEach-Object { "$_" }
git fetch -q origin
"origin/main: " + (git rev-parse origin/main)
gh release create v6.9.0 dist\mnemonic-setup-v6.9.0.exe dist\mnemonic-win64-v6.9.0.zip dist\SHA256SUMS.txt --target $c --title "mnemonic v6.9.0 - mneme-kv is now mnemo-kv; LFM2.5 leaves the list; README numbers on a filled context" --notes-file "$S/notes_v690.md" 2>&1 | ForEach-Object { "$_" }
gh release view v6.9.0 --json tagName,url,assets --jq '{tag: .tagName, url: .url, assets: [.assets[] | {name, size, state}]}' 2>&1
gh repo edit TheRofli/mnemonic --description "Run 15B–80B+ MoE AI models straight from NVMe SSD on a regular 16 GB Windows PC — pure CPU, zero GPU, zero UI lag, integrated 256K mnemo-kv." 2>&1 | ForEach-Object { "$_" }
