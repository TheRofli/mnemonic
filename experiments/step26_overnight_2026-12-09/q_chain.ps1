cd D:\Research\moe-ssd-cpu\experiments\step26_overnight_2026-12-09
Start-Sleep 5
while (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -like '*-File run_batch11.ps1*' }) { Start-Sleep 5 }
python -u mcp_e2e.py *> mcp_e2e2_console.log
python -u policy_tax.py *> policy_tax_console.log
python -u harness\real_harness.py codex native *> real_codex_native_console.log
