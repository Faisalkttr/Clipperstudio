@echo off
setlocal
cd /d "%~dp0"
echo ===== Clipper Studio setup =====

where python >nul 2>nul
if errorlevel 1 (
  echo.
  echo Python was not found. Install Python 3.10 - 3.12 from https://www.python.org/downloads/
  echo Tick "Add python.exe to PATH" in the installer, then run this file again.
  pause
  exit /b 1
)

python -c "import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else 1)"
if errorlevel 1 (
  echo.
  echo Clipper Studio needs Python 3.10 - 3.12. You have:
  python --version
  echo Install a supported version from https://www.python.org/downloads/
  echo Tick "Add python.exe to PATH" in the installer, then run this file again.
  pause
  exit /b 1
)

if not exist venv\Scripts\activate.bat (
  echo Creating virtual environment...
  python -m venv venv
  if errorlevel 1 (
    echo Could not create the virtual environment.
    pause
    exit /b 1
  )
)

call venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo Package install failed. Check your internet connection and try again.
  pause
  exit /b 1
)

where ffmpeg >nul 2>nul
if errorlevel 1 (
  echo.
  echo FFmpeg not found. Installing it with winget...
  winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
  echo.
  echo If FFmpeg was just installed, CLOSE this window and open a new one so Windows picks it up.
)

where deno >nul 2>nul
if errorlevel 1 (
  echo Installing Deno, which helps YouTube downloads...
  winget install --id DenoLand.Deno -e --accept-source-agreements --accept-package-agreements
)

echo.
echo ===== Setup complete. Double-click run.bat to start. =====
pause
