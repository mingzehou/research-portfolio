$ErrorActionPreference = "Stop"
$env:PYTHONPATH = Join-Path $PSScriptRoot "..\src"
python -m uvicorn xiaoman.api:app --reload --host 127.0.0.1 --port 8000
