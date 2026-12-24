param([switch]$ReplaceQwen)
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $taskRoot
if (Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^python' -and $_.CommandLine -match '-m research\.(public_full_index|shared_graph_validation|shared_graph_development|graphrag_local_run|rq_local_run)(\s|$)' }) { throw 'Finish the active inference worker before replacing its model.' }
$state = Get-Content 'research/completion/preflight_pipeline.json' -Raw | ConvertFrom-Json
if ($state.state -notin @('complete_except_rq', 'complete')) { throw 'Finish the supervised Qwen preflight before replacing its model.' }
$modelSpec = Get-Content 'research/completion/rq_runtime_model.json' -Raw | ConvertFrom-Json
$modelFile = Join-Path $taskRoot $modelSpec.file
if ((Get-FileHash -LiteralPath $modelFile -Algorithm SHA256).Hash.ToLowerInvariant() -ne $modelSpec.sha256) { throw 'RQ trained model hash differs.' }
$qwen = Get-NetTCPConnection -LocalPort 8777 -State Listen -ErrorAction SilentlyContinue
if ($qwen) {
    if (-not $ReplaceQwen) { throw 'Use -ReplaceQwen after the Qwen stage has completed.' }
    $props = Invoke-RestMethod 'http://127.0.0.1:8777/props' -TimeoutSec 10
    $expected = Join-Path $taskRoot 'data/local_runtime/Qwen3-4B-Q4_K_M.gguf'
    if ($props.model_path -ne $expected -or $props.model_alias -ne 'qwen3-4b-q4km') { throw 'Port 8777 is not this workspace Qwen service.' }
    $modelPid = @($qwen.OwningProcess | Select-Object -Unique)
    if ($modelPid.Count -ne 1) { throw 'Unexpected Qwen listener ownership.' }
    Stop-Process -Id $modelPid[0]
}
$listener = Get-NetTCPConnection -LocalPort 8776 -State Listen -ErrorAction SilentlyContinue
if ($listener) {
    $props = Invoke-RestMethod 'http://127.0.0.1:8776/props' -TimeoutSec 10
    if ($props.model_path -ne $modelFile -or $props.model_alias -ne 'rq-rag-q4km') { throw 'Port 8776 belongs to another service.' }
    Write-Output 'Matching RQ model is already running.'
    return
}
$serverExe = Join-Path $taskRoot 'data/local_runtime/b12143/llama-server.exe'
$server = Start-Process -FilePath $serverExe -ArgumentList @('-m', $modelFile, '--alias', 'rq-rag-q4km', '--host', '127.0.0.1', '--port', '8776', '--ctx-size', '4096', '--parallel', '1', '--n-gpu-layers', '24', '--threads', '6', '--batch-size', '256', '--ubatch-size', '128', '--no-webui') -WorkingDirectory $taskRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $taskRoot 'tmp/rq-server.log') -RedirectStandardError (Join-Path $taskRoot 'tmp/rq-server-error.log') -PassThru
Write-Output ('Starting trained RQ model; PID ' + $server.Id + '. Check http://127.0.0.1:8776/health before inference.')
