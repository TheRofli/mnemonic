@echo off
rem Incremental build of one engine directory (llama-server only): build_one.bat build-mnemo-noomp
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b %errorlevel%
set "VULKAN_SDK=C:\VulkanSDK\1.4.363.0"
set "PATH=%VULKAN_SDK%\Bin;D:\Research\moe-ssd-cpu\tools\llvm\bin;C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;C:\Program Files\CMake\bin;%PATH%"
cmake --build "D:\Research\moe-ssd-cpu\third_party\llama.cpp\%~1" --target llama-server -j 14 || exit /b 1
echo BUILT %~1
