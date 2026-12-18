@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.11 -m venv .venv
    if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -q -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" run_app.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo Startup failed. Check the message above and confirm Python 3.11 is installed.
pause
exit /b 1
