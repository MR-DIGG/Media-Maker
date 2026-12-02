@echo off
setlocal
cd /d "%~dp0"
where python >nul 2>nul || (echo Python 3.11+ is required. Install it from https://www.python.org/downloads/windows/ and tick "Add python.exe to PATH". & pause & exit /b 1)
python -m pip install -q -r requirements.txt
python mediamaker.py setup %*
pause
