@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b %errorlevel%
set "VK=C:\VulkanSDK\1.4.363.0"
cd /d "%~dp0"
for %%W in (2 4 8) do ( "%VK%\Bin\glslc.exe" -O --target-env=vulkan1.2 -DPAGES_PER_WG=%%W paged_attn.comp -o attn_p%%W.spv || exit /b 1 )
for %%W in (2 4 8) do ( "%VK%\Bin\glslc.exe" -O --target-env=vulkan1.2 -DPAGES_PER_WG=%%W paged_attn2.comp -o attn2_p%%W.spv || exit /b 1 )
for %%W in (2 4 8) do ( "%VK%\Bin\glslc.exe" -O --target-env=vulkan1.2 -DPAGES_PER_WG=%%W paged_attn3.comp -o attn3_p%%W.spv || exit /b 1 )
"%VK%\Bin\glslc.exe" -O --target-env=vulkan1.2 paged_reduce.comp -o reduce.spv || exit /b 1
cl /nologo /O2 /EHsc /std:c++17 bench_paged_attn.cpp /I "%VK%\Include" /link "%VK%\Lib\vulkan-1.lib" /out:bench_paged_attn.exe || exit /b 1
echo BUILD OK
