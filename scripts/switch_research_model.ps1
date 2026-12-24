param([Parameter(Mandatory=$true)][ValidateSet('primary','rq','secondary')][string]$Model, [switch]$KeepCourseReader)
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $taskRoot
$workers = @(Get-CimInstance Win32_Process | Where-Object {
    $_.Name -match '^python' -and $_.CommandLine -match '-m research\.(public_full_index|shared_graph_validation|shared_graph_development|graphrag_local_run|graphrag_public|paper_local_questions|paper_local_study|rq_local_run|legal_incremental|secondary_reader_preflight|confirmation_study|course_component|course_silver|course_study|course_grade)(\s|$)'
})
if ($workers.Count) { throw 'A verified inference worker is active; model replacement must wait for its component boundary.' }
$primary = (Get-Content -LiteralPath 'data/local_runtime/runtime_spec.json' -Raw | ConvertFrom-Json).model
$rq = Get-Content -LiteralPath 'research/completion/rq_runtime_model.json' -Raw | ConvertFrom-Json
$secondary = Get-Content -LiteralPath 'research/completion/secondary_model_preselection.json' -Raw | ConvertFrom-Json
$profiles = @{
    primary = @{port=8777; alias='qwen3-4b-q4km'; file=('data/local_runtime/' + $primary.filename); sha256=$primary.sha256; context='8192'; layers='all'}
    rq = @{port=8776; alias='rq-rag-q4km'; file=$rq.file; sha256=$rq.sha256; context='4096'; layers='24'}
    secondary = @{port=8780; alias='phi4-mini-q4km'; file=$secondary.file; sha256=$secondary.sha256; context='8192'; layers='all'}
}
$profile = $profiles[$Model]
$serverExe = Join-Path $taskRoot 'data/local_runtime/b12143/llama-server.exe'
$runningDesired = $false
$toStop = @()
foreach ($name in @('primary','rq','secondary')) {
    $known = $profiles[$name]
    $listeners = @(Get-NetTCPConnection -LocalPort $known.port -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique)
    if (-not $listeners.Count) { continue }
    if ($listeners.Count -ne 1) { throw 'Unexpected local model listener ownership.' }
    $props = Invoke-RestMethod ('http://127.0.0.1:' + $known.port + '/props') -TimeoutSec 10
    $process = Get-CimInstance Win32_Process -Filter ('ProcessId=' + $listeners[0])
    if ($KeepCourseReader -and $name -eq 'secondary' -and $Model -ne 'secondary' -and
        $props.model_alias -eq 'qwen25-3b-instruct-q4km' -and
        $props.model_path -eq (Join-Path $taskRoot 'data/local_runtime/secondary/qwen2.5-3b-instruct-q4_k_m.gguf') -and
        $process.ExecutablePath -eq $serverExe) {
        continue
    }
    if ($props.model_alias -ne $known.alias -or $props.model_path -ne (Join-Path $taskRoot $known.file) -or $process.ExecutablePath -ne $serverExe) {
        throw ('Port ' + $known.port + ' is not the expected workspace model; no process was stopped.')
    }
    if ($name -eq $Model) { $runningDesired = $true } else { $toStop += $listeners[0] }
}
$modelFile = Join-Path $taskRoot $profile.file
if (-not $runningDesired -and (Get-FileHash -LiteralPath $modelFile -Algorithm SHA256).Hash.ToLowerInvariant() -ne $profile.sha256) { throw 'Pinned local model SHA256 differs.' }
foreach ($modelProcessId in $toStop) { Stop-Process -Id $modelProcessId }
if ($runningDesired) { Write-Output ('Verified model is already serving: ' + $profile.alias); return }
$arguments = @('-m', ('"' + $modelFile + '"'), '--alias', $profile.alias, '--host', '127.0.0.1', '--port', $profile.port.ToString(), '--ctx-size', $profile.context,
               '--parallel', '1', '--n-gpu-layers', $profile.layers, '--threads', '6', '--batch-size', '256', '--ubatch-size', '128', '--no-webui')
if ($Model -ne 'rq') { $arguments += @('--jinja', '--reasoning', 'off', '--reasoning-budget', '0') }
$stamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfff')
$server = Start-Process -FilePath $serverExe -ArgumentList $arguments -WorkingDirectory $taskRoot -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $taskRoot ('tmp/' + $Model + '-server-' + $stamp + '.log')) `
    -RedirectStandardError (Join-Path $taskRoot ('tmp/' + $Model + '-server-' + $stamp + '.error.log'))
for ($attempt=0; $attempt -lt 90; $attempt++) {
    $server.Refresh()
    if ($server.HasExited) { throw ('Local model process exited ' + $server.ExitCode + '; its startup logs were retained.') }
    try {
        $health = Invoke-RestMethod ('http://127.0.0.1:' + $profile.port + '/health') -TimeoutSec 2
        if ($health.status -eq 'ok') {
            Write-Output ('Loaded pinned model ' + $profile.alias + '; PID ' + $server.Id)
            return
        }
    } catch { }
    Start-Sleep -Seconds 1
}
throw 'Local model startup did not become ready; inspect the retained process and logs before retrying.'
