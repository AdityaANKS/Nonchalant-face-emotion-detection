@echo off
setlocal
cd /d "%~dp0"
if not exist "..\kev\kev\serve.py" (
    echo Kev is missing. See docs\KEV_DECISION_GUIDE.md for setup.
    pause
    exit /b 1
)
cd /d "..\kev"
set "UV_HTTP_TIMEOUT=600"
set "HF_HUB_DOWNLOAD_TIMEOUT=600"
uv run --extra serve python -m kev.serve --run jaredpalmer/kev-0.8b --port 8009
if errorlevel 1 pause
