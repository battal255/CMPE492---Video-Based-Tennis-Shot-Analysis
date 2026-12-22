@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>&1
if errorlevel 1 goto usepython
py -3 upgrade.py
if errorlevel 1 pause
exit /b
:usepython
python upgrade.py
if errorlevel 1 pause
