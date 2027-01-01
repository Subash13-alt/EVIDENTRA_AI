# EVIDENTRA AI — Windows Test & Evaluation Runner
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Root "backend\.venv\Scripts\python.exe"

Write-Host "=== Running backend pytest suite ===" -ForegroundColor Cyan
& $Py -m pytest (Join-Path $Root "backend\tests") -v --tb=short

Write-Host "`n=== Running Agent 8 read-only dataset validation ===" -ForegroundColor Cyan
& $Py (Join-Path $Root "scripts\validate_datasets.py")

Write-Host "`n=== Running Agent 9 real model evaluation ===" -ForegroundColor Cyan
& $Py (Join-Path $Root "scripts\evaluate_models.py")
