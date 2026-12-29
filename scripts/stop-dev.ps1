# Stop only the CareTrace AI dev processes recorded by scripts/start-dev.ps1.

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$PidFile = Join-Path $RepoRoot "data\.caretrace_dev_pids.json"

if (-not (Test-Path $PidFile)) {
    Write-Host "[CareTrace] No active PID file found at $PidFile."
    exit 0
}

$info = Get-Content $PidFile -Raw | ConvertFrom-Json
foreach ($entry in @(@("backend", $info.backend_pid), @("frontend", $info.frontend_pid))) {
    $label = $entry[0]
    $pidVal = $entry[1]
    if ($pidVal) {
        $proc = Get-Process -Id $pidVal -ErrorAction SilentlyContinue
        if ($proc) {
            Stop-Process -Id $pidVal -Force -ErrorAction SilentlyContinue
            Write-Host "[CareTrace] Stopped $label (PID $pidVal)."
        } else {
            Write-Host "[CareTrace] $label (PID $pidVal) already exited."
        }
    }
}
Remove-Item -Path $PidFile -Force -ErrorAction SilentlyContinue
Write-Host "[CareTrace] Cleaned up PID file."
