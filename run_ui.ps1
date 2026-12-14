$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }

& $python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8504 --server.fileWatcherType none
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
