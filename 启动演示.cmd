@echo off
setlocal
cd /d "%~dp0"
echo Starting Newspaper NER. Keep this window open during the demo.
set "PYTHON=python.exe"
if exist ".venv\Scripts\python.exe" set "PYTHON=.venv\Scripts\python.exe"
if exist "runtime\python.exe" set "PYTHON=runtime\python.exe"
"%PYTHON%" -B server.py
if errorlevel 1 pause
