@echo off
setlocal
cd /d "%~dp0"
where powershell.exe >nul 2>nul
if errorlevel 1 (
  echo Windows PowerShell could not be found.
  pause
  exit /b 1
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Install-NaysImaginations.ps1"
if errorlevel 1 (
  echo.
  echo The installer exited with an error. Check the installer log in this folder.
  pause
)
endlocal
