$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }

& $python q45_simulation.py @args
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
