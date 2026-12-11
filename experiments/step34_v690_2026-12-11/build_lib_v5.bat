@echo off
rem Build and test the renamed library (mnemo-kv v5.0.0) out of tree.
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b %errorlevel%
set "PATH=C:\Program Files\CMake\bin;%PATH%"
set "BD=D:\tmp\mnemo_kv_v5_build"
cmake -S D:\Research\mneme-kv -B %BD% -DCMAKE_BUILD_TYPE=Release || exit /b 1
cmake --build %BD% --config Release --parallel || exit /b 1
ctest --test-dir %BD% -C Release --output-on-failure || exit /b 1
echo LIB OK
