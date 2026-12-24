$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $taskRoot
$spec = Get-Content -LiteralPath 'research/completion/local_embedding_spec.json' -Raw | ConvertFrom-Json
$model = Join-Path $taskRoot ('data/local_runtime/embedding/' + $spec.filename)
$serverExe = Join-Path $taskRoot 'data/local_runtime/b12143/llama-server.exe'
$listeners = @(Get-NetTCPConnection -LocalPort 8779 -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique)
if ($listeners.Count) {
    $props = Invoke-RestMethod 'http://127.0.0.1:8779/props' -TimeoutSec 10
    if ($listeners.Count -ne 1 -or $props.model_path -ne $model -or $props.model_alias -ne 'bge-m3-fp16-local') { throw 'Port8779 belongs to another service.' }
    Write-Output 'Pinned local BGE service is already running.'
    return
}
if ((Get-FileHash -LiteralPath $model -Algorithm SHA256).Hash.ToLowerInvariant() -ne $spec.sha256) { throw 'Pinned local embedding bytes changed.' }
$stamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfff')
$child = Start-Process -FilePath $serverExe -ArgumentList @('-m',('"' + $model + '"'),'--alias','bge-m3-fp16-local','--host','127.0.0.1','--port','8779','--embedding','--pooling','cls','--ctx-size','8192','--parallel','1','--batch-size','8192','--ubatch-size','8192','--n-gpu-layers','all','--threads','4','--no-webui') -WorkingDirectory $taskRoot -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $taskRoot ('tmp/bge-server-' + $stamp + '.log')) -RedirectStandardError (Join-Path $taskRoot ('tmp/bge-server-' + $stamp + '.error.log'))
for ($attempt=0; $attempt -lt 90; $attempt++) {
    $child.Refresh()
    if ($child.HasExited) { throw ('BGE process exited ' + $child.ExitCode + '; inspect its retained logs.') }
    try {
        $health = Invoke-RestMethod 'http://127.0.0.1:8779/health' -TimeoutSec 2
        if ($health.status -eq 'ok') { Write-Output ('Pinned BGE service ready; PID ' + $child.Id); return }
    } catch { }
    Start-Sleep -Seconds 1
}
throw 'BGE startup has not become ready; inspect the existing process before any restart.'
