param(
    [ValidateSet("agriculture-core", "agriculture-hard")]
    [string]$Dataset = "agriculture-core"
)
$ErrorActionPreference = "Stop"
$env:PYTHONPATH = Join-Path $PSScriptRoot "..\src"
longshang eval --dataset $Dataset
exit $LASTEXITCODE
