param([int]$Port = 8780)
$ErrorActionPreference = 'Stop'
if ($Port -ne 8780) { throw 'The teaching reader uses loopback port 8780.' }
$taskRoot = Split-Path -Parent $PSScriptRoot
$modelFile = Join-Path $taskRoot 'data/local_runtime/secondary/qwen2.5-3b-instruct-q4_k_m.gguf'
if (-not (Test-Path -LiteralPath $modelFile)) { throw 'The local teaching model is missing.' }
$listeners = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)
if ($listeners.Count) {
    $props = Invoke-RestMethod ('http://127.0.0.1:' + $Port + '/props') -TimeoutSec 5
    if ($props.model_alias -ne 'qwen25-3b-instruct-q4km' -or $props.model_path -ne $modelFile) {
        throw 'Port 8780 belongs to another model.'
    }
    Write-Output 'The local teaching reader is ready.'
    return
}
$serverExe = Join-Path $taskRoot 'data/local_runtime/b12143/llama-server.exe'
$null = New-Item -ItemType Directory -Path (Join-Path $taskRoot 'tmp') -Force
$reader = Start-Process -FilePath $serverExe -ArgumentList @('-m', ('"' + $modelFile + '"'), '--alias', 'qwen25-3b-instruct-q4km', '--host', '127.0.0.1', '--port', '8780', '--ctx-size', '8192', '--parallel', '1', '--n-gpu-layers', '20', '--threads', '6', '--batch-size', '256', '--ubatch-size', '128', '--jinja', '--no-webui') -WorkingDirectory $taskRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $taskRoot 'tmp/course-explanation-model.log') -RedirectStandardError (Join-Path $taskRoot 'tmp/course-explanation-model-error.log') -PassThru
for ($attempt = 0; $attempt -lt 25; $attempt++) {
    try {
        $health = Invoke-RestMethod ('http://127.0.0.1:' + $Port + '/health') -TimeoutSec 2
        if ($health.status -eq 'ok') { Write-Output ('Local teaching reader ready; PID ' + $reader.Id); return }
    } catch {}
    Start-Sleep -Milliseconds 500
}
throw 'Teaching reader failed to start; check tmp/course-explanation-model-error.log.'
