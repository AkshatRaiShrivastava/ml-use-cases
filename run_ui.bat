@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
  set "PYTHON=.venv\Scripts\python.exe"
) else (
  set "PYTHON=python"
)

%PYTHON% -m streamlit run app.py --server.address 127.0.0.1 --server.port 8504 --server.fileWatcherType none
endlocal
