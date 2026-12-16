@echo off
cd /d "%~dp0backend"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
if not exist .venv\Scripts\python.exe (
  echo Setting up - takes about 1 minute, please wait...
  %PY% -m venv .venv
  .venv\Scripts\python.exe -m pip install -r requirements.txt
)
if not exist .env (
  copy .env.example .env >nul
  echo.
  echo Notepad will open. Paste your TMDB token after TMDB_READ_ACCESS_TOKEN= , save, close.
  notepad .env
)
start "" http://127.0.0.1:8000
.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
pause
