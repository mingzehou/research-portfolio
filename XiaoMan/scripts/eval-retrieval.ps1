$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$sourceRoot = Join-Path $projectRoot "src"
$existingPythonPath = $env:PYTHONPATH
$env:PYTHONPATH = if ($existingPythonPath) { "$sourceRoot;$existingPythonPath" } else { $sourceRoot }
python -m xiaoman.retrieval.benchmark
