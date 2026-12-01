@echo off
setlocal
cd /d "%~dp0"

echo.
echo  ============================================
echo       CINEMA OS STUDIO - LOCAL LAUNCHER
echo  ============================================
echo.

where py >nul 2>&1
if errorlevel 1 (
    echo Python Launcher was not found.
    echo Install Python 3.11 or 3.12 from https://www.python.org/downloads/windows/
    echo Make sure the Python Launcher is selected during installation.
    pause
    exit /b 1
)

py -3.11 --version >nul 2>&1
if not errorlevel 1 (
    set "PYTHON_CMD=py -3.11"
) else (
    py -3.12 --version >nul 2>&1
    if not errorlevel 1 (
        set "PYTHON_CMD=py -3.12"
    ) else (
        echo CINEMA OS Studio requires Python 3.11 or 3.12.
        echo Install Python 3.11 or 3.12, then run this launcher again.
        pause
        exit /b 1
    )
)

if not exist ".venv-studio\Scripts\python.exe" (
    echo Creating an isolated Python environment...
    %PYTHON_CMD% -m venv .venv-studio
    if errorlevel 1 goto :error
)

call ".venv-studio\Scripts\activate.bat"
if errorlevel 1 goto :error

echo Installing or updating CINEMA OS Studio...
python -m pip install --upgrade pip
if errorlevel 1 goto :error
python -m pip install -e ".[vision,studio]"
if errorlevel 1 goto :error

echo.
echo Opening CINEMA OS Studio in your browser.
echo Local-only address: http://127.0.0.1:8501
echo Keep this window open while using the app.
echo Press Ctrl+C in this window to stop the server.
echo.
python -m streamlit run studio_app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
goto :end

:error
echo.
echo Setup or launch failed. Read the error message above.
pause
exit /b 1

:end
endlocal
