@echo off
title SteelDefectVA — Interactive Visual Analytics Server
cd /d "%~dp0"

if exist "venv_laptop\Scripts\python.exe" (
    set PYEXE=venv_laptop\Scripts\python.exe
) else if exist "venv\Scripts\python.exe" (
    set PYEXE=venv\Scripts\python.exe
) else (
    echo Virtual environment not found! Please run setup_laptop.bat first.
    pause
    exit /b 1
)

echo ======================================================================
echo Launching SteelDefectVA Visual Analytics Workspace...
echo Using Python: %PYEXE%
echo URL: http://localhost:8000
echo ======================================================================
start "" http://localhost:8000
"%PYEXE%" va_app\server.py
pause
