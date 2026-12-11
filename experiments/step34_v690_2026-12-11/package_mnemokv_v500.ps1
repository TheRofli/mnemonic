# mnemo-kv v5.0.0 Windows x64 release zip from the out-of-tree build (build_lib_v5.bat): bin/, lib/, include/, python/.
$ErrorActionPreference = "Stop"
$L = "D:\Research\mneme-kv"
$B = "D:\tmp\mnemo_kv_v5_build\Release"
$D = "D:\tmp\mnemo_kv_v5_dist"
$name = "mnemo-kv-v5.0.0-win64"
if (Test-Path $D) { Remove-Item $D -Recurse -Force }
$S = "$D\$name"
New-Item -ItemType Directory -Force "$S\bin", "$S\lib", "$S\include\mnemo_kv", "$S\python", "$S\examples" | Out-Null
Copy-Item "$B\mnemo_kv.dll", "$B\bench_mnemo_kv.exe", "$B\bench_prefill.exe" "$S\bin"
Copy-Item "$B\mnemo_kv.lib", "$B\mnemo_kv_static.lib" "$S\lib"
Copy-Item "$L\include\mnemo_kv\*" "$S\include\mnemo_kv"
Copy-Item "$L\python\mnemo_kv.py" "$S\python"
Copy-Item "$L\examples\quickstart.py" "$S\examples"
Copy-Item "$L\LICENSE", "$L\README.md", "$L\UPDATES.md" $S
Compress-Archive -Path $S -DestinationPath "$D\$name.zip" -Force
$h = (Get-FileHash "$D\$name.zip" -Algorithm SHA256).Hash.ToLower()
[IO.File]::WriteAllText("$D\SHA256SUMS.txt", "$h  $name.zip`n", (New-Object Text.UTF8Encoding($false)))
Get-ChildItem $D -File | Select-Object Name, Length
Get-Content "$D\SHA256SUMS.txt"
