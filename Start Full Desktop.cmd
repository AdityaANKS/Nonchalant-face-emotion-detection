@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo The project environment is missing. See docs\DESKTOP.md for setup.
    pause
    exit /b 1
)
set "NONCHALANT_LOCAL_KEV=1"
set "PYTHONPATH=%CD%\src"
start "" ".venv\Scripts\pythonw.exe" -m nonchalant_affect desktop
