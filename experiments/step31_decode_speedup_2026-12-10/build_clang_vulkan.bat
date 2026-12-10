@echo off
rem Incremental rebuild of build-mnemo-clang-vulkan, targets in %* (default: llama-server llama-perplexity)
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b %errorlevel%
set "VULKAN_SDK=C:\VulkanSDK\1.4.363.0"
set "PATH=%VULKAN_SDK%\Bin;D:\Research\moe-ssd-cpu\tools\llvm\bin;C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;C:\Program Files\CMake\bin;%PATH%"
set "T=%*"
if "%T%"=="" set "T=llama-server llama-perplexity"
cmake --build "D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-mnemo-clang-vulkan" --target %T% -j 14
exit /b %errorlevel%
