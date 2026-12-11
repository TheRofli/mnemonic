@echo off
rem attn_bench against a kernel source (default: the engine tree's avx2_kernels.cpp), clang-cl as the engine builds it.
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=D:\Research\moe-ssd-cpu\tools\llvm\bin;%PATH%"
set "INC=D:\Research\moe-ssd-cpu\third_party\llama.cpp\src\mnemo_kv\include"
set "KSRC=%~1"
if "%KSRC%"=="" set "KSRC=D:\Research\moe-ssd-cpu\third_party\llama.cpp\src\mnemo_kv\avx2_kernels.cpp"
set "OUT=%~2"
if "%OUT%"=="" set "OUT=attn_bench.exe"
cd /d %~dp0
clang-cl /nologo /O2 /Ob2 /DNDEBUG /arch:AVX2 /EHsc /DNOMINMAX /DWIN32_LEAN_AND_MEAN /DMNEMO_KV_STATIC /std:c++17 %~3 /I"%INC%" attn_bench.cpp "%KSRC%" /Fe:%OUT% || exit /b 1
echo BUILT %OUT%
