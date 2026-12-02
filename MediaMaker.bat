@echo off
setlocal
cd /d "%~dp0"
python mediamaker.py ui %*
pause
