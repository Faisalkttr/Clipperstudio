@echo off
cd /d "%~dp0"
if not exist venv\Scripts\activate.bat (
  echo First run: installing everything...
  call setup.bat
)
call venv\Scripts\activate.bat
where ffmpeg >nul 2>nul || echo WARNING: FFmpeg is not on PATH yet. Close this window, reopen run.bat, or run setup.bat.
echo Starting Clipper Studio... your browser will open at http://localhost:8501
streamlit run app.py --server.address 127.0.0.1
pause
