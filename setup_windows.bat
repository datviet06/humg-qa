@echo off
setlocal
cd /d "%~dp0"

echo [1/4] Checking Python 3.12...
py -3.12 --version
if errorlevel 1 (
    echo ERROR: Chua cai Python 3.12. Cai Python 3.12.x va chay lai.
    pause
    exit /b 1
)

echo [2/4] Creating virtual environment...
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv
    if errorlevel 1 exit /b 1
)

echo [3/4] Installing pinned requirements...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 exit /b 1

echo [4/4] Checking environment and serialized models...
".venv\Scripts\python.exe" check_environment.py
if errorlevel 1 (
    echo Environment check failed. Read the error above.
    pause
    exit /b 1
)

echo.
echo Setup completed. To start the app:
echo .venv\Scripts\python.exe -m streamlit run app.py
pause
