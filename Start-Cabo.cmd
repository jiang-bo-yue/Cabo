@echo off
setlocal
cd /d "%~dp0"
echo Preparing Cabo. First launch downloads Python and CPU libraries...
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
where uv.exe >nul 2>&1
if errorlevel 1 (
  powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
  if errorlevel 1 goto failed
)
uv.exe run --no-project --python 3.12 --with numpy --with torch --torch-backend cpu -m cabo.web_play --device cpu --open-browser
if not errorlevel 1 exit /b 0
:failed
echo Could not start Cabo. Check the network and the message above.
pause
exit /b 1
