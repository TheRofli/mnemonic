@echo off
rem Rebuild every engine binary the package ships (incremental, Ninja): noomp, clang (OpenMP), and their Vulkan builds.
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b %errorlevel%
set "VULKAN_SDK=C:\VulkanSDK\1.4.363.0"
set "PATH=%VULKAN_SDK%\Bin;D:\Research\moe-ssd-cpu\tools\llvm\bin;C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;C:\Program Files\CMake\bin;%PATH%"
set "B=D:\Research\moe-ssd-cpu\third_party\llama.cpp"
cmake --build "%B%\build-mnemo-noomp" --target llama-server llama-cli llama-quantize -j 14 || exit /b 1
cmake --build "%B%\build-mnemo-clang" --target llama-server llama-cli -j 14 || exit /b 1
cmake --build "%B%\build-mnemo-vulkan" --target llama-server llama-bench -j 14 || exit /b 1
cmake --build "%B%\build-mnemo-clang-vulkan" --target llama-server llama-perplexity -j 14 || exit /b 1
echo ALL ENGINES BUILT
