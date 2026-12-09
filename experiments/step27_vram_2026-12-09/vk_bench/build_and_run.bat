@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "VULKAN_SDK=C:\VulkanSDK\1.4.363.0"
set "PATH=%VULKAN_SDK%\Bin;D:\Research\moe-ssd-cpu\tools\llvm\bin;%PATH%"
cd /d D:\Research\moe-ssd-cpu\experiments\step27_vram_2026-12-09\vk_bench
glslc -O --target-env=vulkan1.2 sum.comp -o sum.spv || exit /b 1
clang-cl /nologo /O2 /EHsc /std:c++17 vk_bench.cpp /I "%VULKAN_SDK%\Include" /link "%VULKAN_SDK%\Lib\vulkan-1.lib" /out:vk_bench.exe || exit /b 1
vk_bench.exe sum.spv
