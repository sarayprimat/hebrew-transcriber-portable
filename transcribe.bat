@echo off
chcp 65001 >nul
setlocal
set "HERE=%~dp0"
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "PYTHONHOME="
if "%~1"=="" (
  echo Drag an audio file onto transcribe.bat, or run:
  echo   transcribe.bat "C:\path\to\recording.wav"
  echo   transcribe.bat --accurate "C:\path\to\recording.wav"
  pause
  exit /b 1
)
"%HERE%python\python.exe" "%HERE%app\transcribe_he.py" %*
echo.
pause
