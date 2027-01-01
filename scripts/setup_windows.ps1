# EVIDENTRA AI Windows 11 Setup Script
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$Backend = Join-Path $Root "backend"
$Frontend = Join-Path $Root "frontend"

Write-Host "=== EVIDENTRA AI Windows Setup ===" -ForegroundColor Cyan

if (-not (Test-Path (Join-Path $Backend ".venv"))) {
    Write-Host "Creating Python 3.11 virtual environment..."
    python -m venv (Join-Path $Backend ".venv")
}

$VenvPython = Join-Path $Backend ".venv\Scripts\python.exe"
$VenvPip = Join-Path $Backend ".venv\Scripts\pip.exe"

Write-Host "Upgrading pip and installing backend requirements..."
& $VenvPython -m pip install --upgrade pip
& $VenvPip install -r (Join-Path $Backend "requirements.txt")

if (-not (Test-Path (Join-Path $Backend ".env")) -and (Test-Path (Join-Path $Backend ".env.example"))) {
    Copy-Item (Join-Path $Backend ".env.example") (Join-Path $Backend ".env")
    Write-Host "Created backend\.env from .env.example"
}

if (-not (Test-Path (Join-Path $Frontend ".env")) -and (Test-Path (Join-Path $Frontend ".env.example"))) {
    Copy-Item (Join-Path $Frontend ".env.example") (Join-Path $Frontend ".env")
    Write-Host "Created frontend\.env from .env.example"
}

Write-Host "Installing frontend dependencies..."
Push-Location $Frontend
npm install
Pop-Location

Write-Host "`nRunning environment check..."
& $VenvPython (Join-Path $Root "scripts\check_environment.py")

Write-Host "`nSetup complete. Next steps:" -ForegroundColor Green
Write-Host "  1. Download pretrained models:  backend\.venv\Scripts\python.exe scripts\download_models.py --all"
Write-Host "  2. Attach external datasets and validate: backend\.venv\Scripts\python.exe scripts\validate_datasets.py"
Write-Host "  3. Start backend: .\scripts\run_backend.ps1"
Write-Host "  4. Start frontend: .\scripts\run_frontend.ps1"
