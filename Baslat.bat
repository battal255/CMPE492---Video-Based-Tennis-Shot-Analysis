@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if exist ".venv\Scripts\python.exe" goto install
where py >nul 2>&1
if errorlevel 1 goto python
py -3 -m venv .venv
if errorlevel 1 goto python
goto install
:python
python -m venv .venv
if errorlevel 1 goto problem
:install
if exist ".venv\lens-ready" goto launch
echo Ilk kurulum. Paketler indiriliyor...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto problem
echo ready>".venv\lens-ready"
:launch
echo TennisLens - Bu pencereyi acik tutun.
".venv\Scripts\python.exe" -X utf8 launch.py
if errorlevel 1 goto problem
exit /b 0
:problem
echo Baslatma hatasi. Python 3.11 veya 3.12 64-bit ve internet baglantisini kontrol edin.
pause
exit /b 1
