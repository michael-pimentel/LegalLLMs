@echo off
rem One-command local start: activates .venv, defaults ENV to development, serves on :8000.
rem Kept simple on purpose (no labels or goto), so it also runs if checked out with LF endings.
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
  echo No .venv here. Create it first:
  echo   python -m venv .venv
  echo   .venv\Scripts\pip install -r requirements.txt
  exit /b 1
)
call ".venv\Scripts\activate.bat"

rem ENV=development unless the shell or .env already sets ENV (the app fails safe to production).
if not defined ENV (
  findstr /b /c:"ENV=" .env >nul 2>&1 || set "ENV=development"
)
set "PORT=8000"

echo Starting LegalLLMs on http://localhost:8000 (open that URL, not the HTML file)
python server.py
