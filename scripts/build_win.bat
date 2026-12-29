@echo off
setlocal

echo ============================================
echo PhotoCull Windows --onedir Portable Build
echo ============================================

set "ROOT=%~dp0.."
set "PY=%ROOT%\.venv\Scripts\python.exe"

if not exist "%PY%" (
    echo [ERROR] Virtual environment not found: %PY%
    exit /b 1
)

echo [1/4] Checking PyInstaller...
"%PY%" -m pip show pyinstaller >nul 2>&1
if errorlevel 1 (
    echo Installing PyInstaller...
    "%PY%" -m pip install pyinstaller
    if errorlevel 1 exit /b 1
)

echo [2/4] Verifying offline AI models...
"%PY%" "%ROOT%\scripts\download_models.py" --verify-only
if errorlevel 1 (
    echo [ERROR] Offline models verification failed. Run scripts\download_models.py first.
    exit /b 1
)

echo [3/4] Running PyInstaller --onedir build...
pushd "%ROOT%"
"%PY%" -m PyInstaller --noconfirm --clean scripts\build_win.spec
if errorlevel 1 (
    popd
    exit /b 1
)
popd

echo [4/4] Copying external offline models to dist\PhotoCull\models\ ...
if not exist "%ROOT%\dist\PhotoCull\models" mkdir "%ROOT%\dist\PhotoCull\models"
xcopy /Y /I "%ROOT%\models\*.onnx" "%ROOT%\dist\PhotoCull\models\" >nul
xcopy /Y /I "%ROOT%\models\*.task" "%ROOT%\dist\PhotoCull\models\" >nul

echo.
echo ============================================
echo Build succeeded! Portable folder: %ROOT%\dist\PhotoCull\
echo Double-click PhotoCull.exe to launch on any Windows 10/11 PC.
echo ============================================
endlocal
