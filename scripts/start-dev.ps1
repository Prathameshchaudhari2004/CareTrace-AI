# Start CareTrace AI locally on Windows PowerShell (FastAPI backend + Vite React frontend).
# Does NOT modify PowerShell execution policy or kill unrelated processes.

param(
    [int]$BackendPort = 8000,
    [int]$FrontendPort = 5173,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$PidFile = Join-Path $RepoRoot "data\.caretrace_dev_pids.json"
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$FrontendDir = Join-Path $RepoRoot "frontend"

if (-not (Test-Path $PythonExe)) {
    Write-Error "Virtual environment not found at $PythonExe. Create .venv with Python 3.11 first."
}
if (-not (Get-Command npm.cmd -ErrorAction SilentlyContinue)) {
    Write-Error "npm.cmd not found. Install Node.js 20+ and retry."
}
if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
    Write-Host "[CareTrace] Installing frontend dependencies via npm.cmd..."
    Push-Location $FrontendDir
    npm.cmd install --no-audit --no-fund
    Pop-Location
}

function Test-PortInUse([int]$Port) {
    $conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    return $null -ne $conn
}

if (Test-PortInUse $BackendPort) {
    Write-Warning "Port $BackendPort is already in use. Stop existing process or pass -BackendPort <port>."
    exit 1
}
if (Test-PortInUse $FrontendPort) {
    Write-Warning "Port $FrontendPort is already in use. Stop existing process or pass -FrontendPort <port>."
    exit 1
}

Write-Host "[CareTrace] Starting FastAPI backend on http://127.0.0.1:$BackendPort ..."
$BackendProc = Start-Process -FilePath $PythonExe `
    -ArgumentList @("-m", "uvicorn", "app.main:app", "--app-dir", "backend", "--host", "127.0.0.1", "--port", "$BackendPort") `
    -WorkingDirectory $RepoRoot `
    -WindowStyle Hidden `
    -PassThru

Write-Host "[CareTrace] Starting React frontend on http://localhost:$FrontendPort ..."
$FrontendProc = Start-Process -FilePath "npm.cmd" `
    -ArgumentList @("run", "dev", "--", "--host", "127.0.0.1", "--port", "$FrontendPort") `
    -WorkingDirectory $FrontendDir `
    -WindowStyle Hidden `
    -PassThru

New-Item -ItemType Directory -Force -Path (Split-Path $PidFile) | Out-Null
@{
    backend_pid  = $BackendProc.Id
    frontend_pid = $FrontendProc.Id
    backend_port = $BackendPort
    frontend_port = $FrontendPort
} | ConvertTo-Json | Set-Content -Path $PidFile -Encoding UTF8

# Wait for backend health endpoint
$Healthy = $false
for ($i = 0; $i -lt 30; $i++) {
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:$BackendPort/health" -TimeoutSec 2
        if ($resp.status -eq "ok") {
            $Healthy = $true
            break
        }
    } catch {
        Start-Sleep -Milliseconds 500
    }
}

Write-Host ""
Write-Host "CareTrace AI Local Environment" -ForegroundColor Cyan
Write-Host "  Frontend : http://127.0.0.1:$FrontendPort"
Write-Host "  Backend  : http://127.0.0.1:$BackendPort ($(if ($Healthy) { 'healthy' } else { 'still starting' }))"
Write-Host "  API Docs : http://127.0.0.1:$BackendPort/docs"
Write-Host "  Stop     : .\scripts\stop-dev.ps1"
Write-Host ""

if (-not $NoBrowser) {
    Start-Process "http://127.0.0.1:$FrontendPort"
}
