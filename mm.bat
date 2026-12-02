@echo off
:: shorthand: mm gen "a cat"   /  mm models  /  mm doctor
cd /d "%~dp0"
python mediamaker.py %*
