param([int]$Port = 8777)
$ErrorActionPreference = 'Stop'
if ($Port -ne 8777) { throw 'The frozen pilot requires loopback port 8777.' }
$taskRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $taskRoot
$pythonExe = Join-Path $taskRoot '.venv\Scripts\python.exe'
& $pythonExe -X utf8 -m research.local_runtime
if ($LASTEXITCODE -ne 0) { throw 'Pinned local runtime verification failed.' }
$modelFile = Join-Path $taskRoot 'data\local_runtime\Qwen3-4B-Q4_K_M.gguf'
$listener = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($listener) {
    $properties = Invoke-RestMethod ('http://127.0.0.1:' + $Port + '/props') -TimeoutSec 10
    if ($properties.model_path -ne $modelFile -or $properties.model_alias -ne 'qwen3-4b-q4km') { throw 'Port 8777 belongs to another model.' }
    Write-Output 'The matching local model is already running.'
    return
}
$serverExe = Join-Path $taskRoot 'data\local_runtime\b12143\llama-server.exe'
$server = Start-Process -FilePath $serverExe -ArgumentList @('-m', $modelFile, '--alias','qwen3-4b-q4km','--host','127.0.0.1','--port','8777','--ctx-size','8192','--parallel','1','--n-gpu-layers','all','--threads','6','--batch-size','256','--ubatch-size','128','--jinja','--reasoning','off','--reasoning-budget','0','--no-webui') -WorkingDirectory $taskRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $taskRoot 'tmp\local-llama-server.log') -RedirectStandardError (Join-Path $taskRoot 'tmp\local-llama-server-error.log') -PassThru
for ($attempt = 0; $attempt -lt 60; $attempt++) {
    try {
        $health = Invoke-RestMethod 'http://127.0.0.1:8777/health' -TimeoutSec 3
        if ($health.status -eq 'ok') { Write-Output ('Local model ready; parent PID ' + $server.Id); return }
    } catch {}
    Start-Sleep -Seconds 2
}
throw 'Local model failed to start; inspect tmp/local-llama-server.log.'
