@echo off
cd /d "%~dp0"
echo === PawFund setup ===

where python >nul 2>nul
if errorlevel 1 (
  echo Python was not found. Install it from https://www.python.org/downloads/
  echo and tick "Add Python to PATH" during install, then run this file again.
  pause
  exit /b 1
)

if not exist venv (
  echo Creating virtual environment...
  python -m venv venv
)
call venv\Scripts\activate

if not exist venv\.installed (
  echo Installing packages, this can take a few minutes...
  pip install -r requirements.txt
  if errorlevel 1 (
    echo Install failed. Copy the error above and send it to Claude.
    pause
    exit /b 1
  )
  echo done> venv\.installed
)

if not exist .env (
  copy .env.example .env >nul
  echo.
  echo Notepad will open now. Put your NEW Groq key after GROQ_API_KEY=  then save and close.
  notepad .env
)

echo.
echo Starting PawFund at http://127.0.0.1:8000  (close this window to stop)
start "" http://127.0.0.1:8000
python -m uvicorn app.main:app
pause
