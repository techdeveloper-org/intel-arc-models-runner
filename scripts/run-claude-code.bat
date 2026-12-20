@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run-claude-code.ps1" %*
set "launcher_exit=%ERRORLEVEL%"
if not "%launcher_exit%"=="0" (
    echo.
    echo Claude Code launcher failed with exit code %launcher_exit%.
    pause
)
exit /b %launcher_exit%
