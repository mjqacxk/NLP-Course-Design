param([int]$ExistingGraphProcessId = 0)
$ErrorActionPreference = 'Stop'
$reproRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $reproRoot
$localPython = Join-Path $reproRoot '.venv\Scripts\python.exe'
$graphPython = Join-Path $reproRoot 'data\public_benchmarks\environments\graphrag-0.3.6\Scripts\python.exe'
$stateFile = Join-Path $reproRoot 'research\completion\preflight_pipeline.json'
$state = @{ state = 'running'; current_stage = 'waiting_for_shared_graph'; completed_stages = @(); started_at = [DateTime]::UtcNow.ToString('o'); paid_api_requests = 0 }
function Save-ReproState {
    $state.updated_at = [DateTime]::UtcNow.ToString('o')
    $tempState = $stateFile + '.tmp'
    [System.IO.File]::WriteAllText($tempState, ($state | ConvertTo-Json -Depth 8), [System.Text.UTF8Encoding]::new($false))
    Move-Item -LiteralPath $tempState -Destination $stateFile -Force
}
function Run-ReproStep([string]$StepName, [string]$Interpreter, [string[]]$StepArguments) {
    $state.current_stage = $StepName
    Save-ReproState
    $stepLog = Join-Path $reproRoot ('tmp\completion-pipeline-' + $StepName + '.log')
    & $Interpreter @StepArguments *> $stepLog
    if ($LASTEXITCODE -ne 0) { throw "Local preflight stage failed: $StepName. Raw results retained in $stepLog" }
    $state.completed_stages += $StepName
    Save-ReproState
}
try {
    Save-ReproState
    if ($ExistingGraphProcessId -gt 0) {
        $graphProcess = Get-CimInstance Win32_Process -Filter "ProcessId = $ExistingGraphProcessId" -ErrorAction SilentlyContinue
        if ($graphProcess) {
            if ($graphProcess.CommandLine -notlike '*research.reproduction_preflight*graph*' -or $graphProcess.CommandLine -notlike "*$reproRoot*") { throw 'Existing process identity differs; no restart performed.' }
            Wait-Process -Id $ExistingGraphProcessId -ErrorAction SilentlyContinue
        }
    }
    $pointer = Get-Content -LiteralPath (Join-Path $reproRoot 'research\completion\preflight_pointer.json') -Raw | ConvertFrom-Json
    $indexed = Join-Path $reproRoot ($pointer.folder + '/indexed')
    if (@(Get-ChildItem -LiteralPath $indexed -Filter '*.json').Count -ne 200) { throw 'Shared graph did not finish all200 source chunks; inspect its original job.' }
    $state.completed_stages += 'shared_graph200'
    Run-ReproStep 'schema' $localPython @('-X','utf8','-m','research.reproduction_preflight','schema')
    Run-ReproStep 'five_modes' $localPython @('-X','utf8','-m','research.reproduction_preflight','query')
    Run-ReproStep 'context_profile' $localPython @('-X','utf8','-m','research.reproduction_query_profile')
    Run-ReproStep 'graph_audit_answers' $localPython @('-X','utf8','-m','research.reproduction_preflight_audit')
    Run-ReproStep 'representative1200' $localPython @('-X','utf8','-m','research.public_local_index','--scope','representative12')
    Run-ReproStep 'graphrag_real' $graphPython @('-X','utf8','-m','research.graphrag_local_run','--limit','8')
    $state.state = 'complete_except_rq'
    $state.current_stage = 'rq_weight_runtime_probe_pending'
    Save-ReproState
} catch {
    $state.state = 'failed'
    $state.error = $_.Exception.Message
    Save-ReproState
    throw
}
