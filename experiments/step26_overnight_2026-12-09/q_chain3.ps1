cd D:\Research\moe-ssd-cpu\experiments\step26_overnight_2026-12-09
Start-Sleep 15
while (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { ($_.CommandLine -like '*-File run_batch11.ps1*') -or ($_.CommandLine -like '*-File q_chain.ps1*') -or ($_.CommandLine -like '*-File q_chain2.ps1*') }) { Start-Sleep 5 }
python -u policy_tax.py ship_t4_tb16_mask_idle_eco ship_repeat *> policy_tax2_console.log
