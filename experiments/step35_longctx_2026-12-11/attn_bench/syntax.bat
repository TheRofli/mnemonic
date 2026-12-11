@echo off
rem Compile-only check of the engine tree's mnemo-kv sources (no link), clang-cl as the engine builds them.
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=D:\Research\moe-ssd-cpu\tools\llvm\bin;%PATH%"
set "S=D:\Research\moe-ssd-cpu\third_party\llama.cpp\src\mnemo_kv"
cd /d %TEMP%
clang-cl /nologo /c /O2 /arch:AVX2 /EHsc /DNOMINMAX /DWIN32_LEAN_AND_MEAN /DMNEMO_KV_STATIC /std:c++17 /I"%S%\include" "%S%\kv_engine.cpp" "%S%\avx2_kernels.cpp" "%S%\mnemo_kv_c_api.cpp" || exit /b 1
echo SYNTAX OK
