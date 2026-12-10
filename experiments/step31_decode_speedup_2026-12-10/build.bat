@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b %errorlevel%
set "VK=C:\VulkanSDK\1.4.363.0"
cd /d "%~dp0"
cl /nologo /O2 /arch:AVX2 /EHsc /std:c++17 bw.cpp /link /out:bw.exe || exit /b 1
"%VK%\Bin\glslc.exe" -O --target-env=vulkan1.2 rt.comp -o rt.spv || exit /b 1
cl /nologo /O2 /EHsc /std:c++17 vk_rt.cpp /I "%VK%\Include" /link "%VK%\Lib\vulkan-1.lib" /out:vk_rt.exe || exit /b 1
"%VK%\Bin\glslc.exe" -O --target-env=vulkan1.2 gate.comp -o gate.spv || exit /b 1
cl /nologo /O2 /EHsc /std:c++17 vk_rt2.cpp /I "%VK%\Include" /link "%VK%\Lib\vulkan-1.lib" /out:vk_rt2.exe || exit /b 1
cl /nologo /O2 /EHsc /std:c++17 vk_rt3.cpp /I "%VK%\Include" /link "%VK%\Lib\vulkan-1.lib" /out:vk_rt3.exe || exit /b 1
echo BUILD OK
