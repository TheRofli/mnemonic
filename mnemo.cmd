@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
if exist "C:\Users\kanal\.claude-science\conda\envs\python\python.exe" (
    "C:\Users\kanal\.claude-science\conda\envs\python\python.exe" "%SCRIPT_DIR%mnemo.py" %*
) else (
    python "%SCRIPT_DIR%mnemo.py" %*
)
