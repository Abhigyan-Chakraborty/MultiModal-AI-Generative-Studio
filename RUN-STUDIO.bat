@echo off
setlocal
cd /d "%~dp0"
if not exist "%~dp0ai-worker\.venv\Scripts\python.exe" (
  echo Python virtual environment not found.
  echo Double-click INSTALL.bat first.
  pause
  exit /b 1
)
if not exist "%~dp0start-dev.ps1" (
  echo start-dev.ps1 was not found. Keep this file in the repository root.
  pause
  exit /b 1
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-dev.ps1"
endlocal
