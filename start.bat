@echo off
setlocal
cd /d "%~dp0"

set "PYTHON=C:\venvs\pokerRL\Scripts\python.exe"
if not exist "%PYTHON%" (
  if exist ".venv\Scripts\python.exe" (
    set "PYTHON=.venv\Scripts\python.exe"
  ) else (
    set "PYTHON=python"
  )
)

set "OLLAMA_EXE=ollama"
where ollama >nul 2>&1
if errorlevel 1 (
  if exist "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" (
    set "OLLAMA_EXE=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"
  ) else (
    set "OLLAMA_EXE="
  )
)

if defined OLLAMA_EXE (
  powershell -NoProfile -Command "try { Invoke-WebRequest -Uri http://127.0.0.1:11434/api/tags -UseBasicParsing -TimeoutSec 1 | Out-Null; exit 0 } catch { exit 1 }" >nul 2>&1
  if errorlevel 1 start "" /b "%OLLAMA_EXE%" serve >nul 2>&1
)

start "" cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:8000"
"%PYTHON%" -m poker_agent.server
