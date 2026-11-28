@echo off
title SteelDefectVA — Portable Laptop Setup (CPU Mode)
cd /d "%~dp0"
echo ======================================================================
echo SteelDefectVA — Setting up Portable Python Environment for Laptop
echo ======================================================================
echo.
echo [1/3] Checking Python installation...
py -3.10 --version >nul 2>&1
if %errorlevel%==0 (
    set PYCMD=py -3.10
) else (
    python --version >nul 2>&1
    if %errorlevel%==0 (
        set PYCMD=python
    ) else (
        echo ERROR: Python 3.10+ not found. Please install Python 3.10 or 3.11 first.
        pause
        exit /b 1
    )
)
echo Using: %PYCMD%

echo.
echo [2/3] Creating local virtual environment (venv_laptop)...
%PYCMD% -m venv venv_laptop

echo.
echo [3/3] Installing dependencies (CPU PyTorch + Ultralytics + FastAPI)...
venv_laptop\Scripts\python.exe -m pip install --upgrade pip
venv_laptop\Scripts\pip.exe install -r va_app\requirements_portable.txt

echo.
echo ======================================================================
echo Setup Complete! Double-click start_va_app.bat to launch the VA System.
echo ======================================================================
pause
