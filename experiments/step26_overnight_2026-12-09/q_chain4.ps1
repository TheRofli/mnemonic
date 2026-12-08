cd D:\Research\moe-ssd-cpu\experiments\step26_overnight_2026-12-09
Start-Sleep 10
while (Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { ($_.CommandLine -like '*-File q_chain2.ps1*') -or ($_.CommandLine -like '*-File q_chain3.ps1*') }) { Start-Sleep 5 }
cd D:\Research\moe-ssd-cpu\app
dotnet test Tests\Mnemonic.Tests.csproj --nologo *> D:\Research\moe-ssd-cpu\experiments\step26_overnight_2026-12-09\_dotnet_test.log
cd D:\Research\moe-ssd-cpu\experiments\step26_overnight_2026-12-09
python -u harness\real_harness.py claude gwnative step26 *> real_claude_gwnative3_console.log
