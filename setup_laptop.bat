@echo off
title SteelDefectVA — Portable Laptop Setup
cd /d "%~dp0"
echo ======================================================================
echo SteelDefectVA — Setting up Portable Python Environment
echo ======================================================================
echo.
echo [1/4] Checking Python installation...
py -3.10 --version >nul 2>&1
if %errorlevel%==0 (
    set PYCMD=py -3.10
) else (
    py -3.11 --version >nul 2>&1
    if %errorlevel%==0 (
        set PYCMD=py -3.11
    ) else (
        python --version >nul 2>&1
        if %errorlevel%==0 (
            set PYCMD=python
        ) else (
            echo ERROR: Python 3.10 or 3.11 not found. Please install Python 3.10/3.11 first.
            pause
            exit /b 1
        )
    )
)
echo Using: %PYCMD%

echo.
echo [2/4] Creating local virtual environment (venv_laptop)...
%PYCMD% -m venv venv_laptop

echo.
echo [3/4] Installing lightweight CPU PyTorch (fast download for laptops without GPU)...
venv_laptop\Scripts\python.exe -m pip install --upgrade pip
nvidia-smi >nul 2>&1
if %errorlevel%==0 (
    echo NVIDIA GPU detected, installing standard PyTorch...
    venv_laptop\Scripts\pip.exe install torch torchvision
) else (
    echo No NVIDIA GPU detected, installing compact CPU-only PyTorch...
    venv_laptop\Scripts\pip.exe install torch torchvision --index-url https://download.pytorch.org/whl/cpu
)

echo.
echo [4/4] Installing Ultralytics, FastAPI, OpenCV, and UMAP...
venv_laptop\Scripts\pip.exe install -r va_app\requirements_portable.txt

echo.
echo ======================================================================
echo Setup Complete! Double-click start_va_app.bat to launch SteelDefectVA.
echo ======================================================================
pause
