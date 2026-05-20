@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
set "PAUSE_ON_EXIT=0"
if "%~1"=="" (
    set "PAUSE_ON_EXIT=1"
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_DIR%resume_fixed_volume_decisive_experiment.ps1"
) else (
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_DIR%run_fixed_volume_decisive_experiment.ps1" %*
)
set "RUN_EXIT=%ERRORLEVEL%"
if "%PAUSE_ON_EXIT%"=="1" (
    echo.
    echo Fixed-volume suite exited with code %RUN_EXIT%.
    echo Press any key to close this window.
    pause >nul
)
exit /b %RUN_EXIT%
