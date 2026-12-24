param([string]$StudyId = '6467fa8d4c61772668098782')
$ErrorActionPreference = 'Stop'
if ($StudyId -notmatch '^[0-9a-f]{24}$') { throw 'Exact large study ID required.' }
$taskRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $taskRoot
$pythonExe = Join-Path $taskRoot '.venv\Scripts\python.exe'
& (Join-Path $PSScriptRoot 'start_local_model.ps1')
& $pythonExe -X utf8 -m research.large_local_study prepare --id $StudyId
if ($LASTEXITCODE -ne 0) { throw 'Dataset preparation incomplete; preserved source pages allow resume.' }
& $pythonExe -X utf8 -m research.large_local_study run --id $StudyId
if ($LASTEXITCODE -ne 0) { throw 'Primary study interrupted; resume from saved results.' }
& $pythonExe -X utf8 -m research.large_diagnostics --id $StudyId
if ($LASTEXITCODE -ne 0) { throw 'Local input-dependence diagnostics failed.' }
$spec = Get-Content -LiteralPath (Join-Path $taskRoot 'research\large_study\secondary_model.json') -Raw | ConvertFrom-Json
& $pythonExe -X utf8 -m research.local_range_download --spec research/large_study/secondary_model.json
if ($LASTEXITCODE -ne 0) { throw 'Secondary model checksum preparation failed.' }
$modelFile = Join-Path $taskRoot ('data\local_runtime\secondary\' + $spec.filename)
if (-not (Get-NetTCPConnection -LocalPort 8778 -State Listen -ErrorAction SilentlyContinue)) {
    $serverExe = Join-Path $taskRoot 'data\local_runtime\b12143\llama-server.exe'
    $server = Start-Process -FilePath $serverExe -ArgumentList @('-m', $modelFile, '--alias','qwen25-3b-q4km','--host','127.0.0.1','--port','8778','--ctx-size','8192','--parallel','1','--n-gpu-layers','all','--threads','6','--batch-size','256','--ubatch-size','128','--jinja','--reasoning','off','--reasoning-budget','0','--no-webui') -WorkingDirectory $taskRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $taskRoot 'tmp\large-secondary-server.log') -RedirectStandardError (Join-Path $taskRoot 'tmp\large-secondary-server-error.log') -PassThru
    for ($attempt = 0; $attempt -lt 60; $attempt++) {
        try {
            $health = Invoke-RestMethod 'http://127.0.0.1:8778/health' -TimeoutSec 3
            if ($health.status -eq 'ok') { break }
        } catch {}
        Start-Sleep -Seconds 2
    }
}
& $pythonExe -X utf8 -m research.large_local_study secondary --id $StudyId
if ($LASTEXITCODE -ne 0) { throw 'Secondary model subset interrupted.' }
Write-Output 'Large local primary, diagnostic and secondary experiments complete.'
