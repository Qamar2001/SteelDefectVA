@echo off
title SteelDefectVA - Portable Laptop Setup
cd /d "%~dp0"
echo ======================================================================
echo SteelDefectVA - Setting up Portable Python Environment
echo ======================================================================
echo.
echo [1/4] Checking Python installation...

set PYCMD=
py -3.10 --version >nul 2>&1
if not errorlevel 1 (
    set PYCMD=py -3.10
    goto :found_py
)
py -3.11 --version >nul 2>&1
if not errorlevel 1 (
    set PYCMD=py -3.11
    goto :found_py
)
py -3.12 --version >nul 2>&1
if not errorlevel 1 (
    set PYCMD=py -3.12
    goto :found_py
)
python --version >nul 2>&1
if not errorlevel 1 (
    set PYCMD=python
    goto :found_py
)

echo ERROR: Python 3.10-3.12 not found. Please install Python 3.10, 3.11, or 3.12 first.
pause
exit /b 1

:found_py
echo Using: %PYCMD%
%PYCMD% --version

echo.
echo [2/4] Creating local virtual environment (venv_laptop)...
%PYCMD% -m venv venv_laptop

echo.
echo [3/4] Installing PyTorch (compact CPU build if no NVIDIA GPU)...
venv_laptop\Scripts\python.exe -m pip install --upgrade pip
nvidia-smi >nul 2>&1
if not errorlevel 1 (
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
