# Bare Vulkan device: compare VK_EXT_memory_budget's process usage with Windows' own per-process GPU memory counters.
$d = 'D:\Research\moe-ssd-cpu\experiments\step27_vram_2026-12-09\vk_bench'
$env:HOLD_MS = '9000'
$p = Start-Process -FilePath "$d\vk_bench.exe" -ArgumentList "$d\sum.spv" -PassThru -NoNewWindow -RedirectStandardOutput "$d\_hold_out.txt"
Start-Sleep 5
$c = Get-Counter -Counter "\GPU Process Memory(pid_$($p.Id)*)\Dedicated Usage", "\GPU Process Memory(pid_$($p.Id)*)\Shared Usage", "\GPU Process Memory(pid_$($p.Id)*)\Local Usage", "\GPU Process Memory(pid_$($p.Id)*)\Committed Usage" -ErrorAction SilentlyContinue
$c.CounterSamples | ForEach-Object { "{0,-14} {1,8:N1} MiB  {2}" -f ($_.Path -replace '.*\\',''), ($_.CookedValue/1MB), $_.InstanceName }
$p.WaitForExit(); Get-Content "$d\_hold_out.txt" | Select-Object -First 6
