cd D:\Research\moe-ssd-cpu\experiments\step26_overnight_2026-12-09
Start-Sleep 10
while (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { ($_.CommandLine -like '*-File run_batch11.ps1*') -or ($_.CommandLine -like '*-File q_chain.ps1*') }) { Start-Sleep 5 }
Copy-Item _real_claude_gwnative_0.log _real_claude_gwnative_0_pinbug.log -ErrorAction SilentlyContinue
Copy-Item _real_claude_gwnative_1.log _real_claude_gwnative_1_pinbug.log -ErrorAction SilentlyContinue
Copy-Item gw_claude_gwnative.jsonl gw_claude_gwnative_pinbug.jsonl -ErrorAction SilentlyContinue
cmd /c D:\Research\moe-ssd-cpu\tools\build_step26.bat *> _build_s26c.log
python -u harness\real_harness.py claude gwnative step26 *> real_claude_gwnative2_console.log
