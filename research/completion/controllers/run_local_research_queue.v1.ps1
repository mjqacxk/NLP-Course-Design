param([int]$MaxCycles = 1000)
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $taskRoot
if (Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^python' -and $_.CommandLine -match '-m research\.(public_full_index|shared_graph_validation|shared_graph_development|graphrag_local_run|rq_local_run)(\s|$)' }) { throw 'Another research inference worker is active; wait for it before starting the serialized queue.' }
$pythonExe = Join-Path $taskRoot '.venv/Scripts/python.exe'
$runId = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfff')
$logFolder = Join-Path $taskRoot ('tmp/local-scheduler/' + $runId)
New-Item -ItemType Directory -Path $logFolder -Force | Out-Null
$statePath = Join-Path $taskRoot 'research/completion/local_scheduler.json'
$queue = [ordered]@{run_id=$runId; state='starting'; process_id=$PID; current_stage='initializing'; completed_invocations=0; paid_api_requests=0; source_sha256=(Get-FileHash -LiteralPath $PSCommandPath -Algorithm SHA256).Hash.ToLowerInvariant(); log_folder=$logFolder; started_at=[DateTime]::UtcNow.ToString('o')}
function Save-Queue {
    $queue.updated_at = [DateTime]::UtcNow.ToString('o')
    $temporary = $statePath + '.tmp'
    [IO.File]::WriteAllText($temporary, ($queue | ConvertTo-Json -Depth 6), [Text.UTF8Encoding]::new($false))
    Move-Item -LiteralPath $temporary -Destination $statePath -Force
}
function Read-Status([string]$Name) {
    $path = Join-Path $taskRoot ('research/completion/' + $Name + '.json')
    if (Test-Path -LiteralPath $path) { return Get-Content -LiteralPath $path -Raw | ConvertFrom-Json }
    return $null
}
function Invoke-Stage([string]$Name, [string[]]$Arguments) {
    if (Test-Path -LiteralPath (Join-Path $taskRoot 'research/completion/STOP_LOCAL_WORK')) { throw 'STOP_LOCAL_WORK exists; queue stopped before another model request.' }
    $queue.current_stage = $Name
    $queue.state = 'running'
    $queue.stage_started_at = [DateTime]::UtcNow.ToString('o')
    Save-Queue
    $logName = $queue.completed_invocations.ToString('D5') + '-' + $Name
    $child = Start-Process -FilePath $pythonExe -ArgumentList (@('-X', 'utf8', '-m') + $Arguments) -WorkingDirectory $taskRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $logFolder ($logName + '.log')) -RedirectStandardError (Join-Path $logFolder ($logName + '.error.log')) -PassThru
    $queue.child_process_id = $child.Id
    while (-not $child.WaitForExit(2000)) { Save-Queue }
    $child.Refresh()
    if ($child.ExitCode -ne 0) { throw ($Name + ' exited ' + $child.ExitCode + '; see ' + $logFolder) }
    $queue.completed_invocations++
    Save-Queue
}
Add-Type -TypeDefinition 'using System; using System.Runtime.InteropServices; public static class ResearchQueueAwake { [DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags); }'
[ResearchQueueAwake]::SetThreadExecutionState([uint32]2147483649) | Out-Null
try {
    # A single child at a time: graph, embedding and answers never compete for
    # the same GPU or bypass each workspace's persistent token reservations.
    for ($cycle = 0; $cycle -lt $MaxCycles; $cycle++) {
        $validation = Read-Status 'validation_study_status'
        if (-not $validation -or $validation.dense_documents -lt $validation.documents_planned) {
            Invoke-Stage 'validation-dense' @('research.shared_graph_validation', 'dense', '--limit', '32')
        }
        $validation = Read-Status 'validation_study_status'
        if (-not $validation.graph_complete) {
            Invoke-Stage 'validation-graph' @('research.shared_graph_validation', 'graph', '--limit', '32')
        } elseif (-not $validation.complete) {
            Invoke-Stage 'validation-answers' @('research.shared_graph_validation', 'answers', '--limit', '90')
        }
        $pending = $false
        foreach ($domain in @('mix', 'agriculture', 'cs', 'legal')) {
            $graph = Read-Status ('public_index_' + $domain + '_graph')
            if (-not $graph -or -not $graph.complete) {
                $dense = Read-Status ('public_index_' + $domain + '_dense')
                if (-not $dense -or -not $dense.complete) {
                    Invoke-Stage ($domain + '-dense') @('research.public_full_index', 'run', '--domain', $domain, '--kind', 'dense', '--limit-batches', '4')
                }
                Invoke-Stage ($domain + '-graph') @('research.public_full_index', 'run', '--domain', $domain, '--kind', 'graph', '--limit-batches', '4')
                $pending = $true
                break
            }
        }
        $validation = Read-Status 'validation_study_status'
        if (-not $pending -and $validation.complete) {
            $queue.state = 'indexing_and_validation_complete'
            $queue.current_stage = 'paper-main-and-independent-confirmation-still-required'
            Save-Queue
            return
        }
    }
    $queue.state = 'cycle_limit_reached'
    Save-Queue
} catch {
    $queue.state = 'failed'
    $queue.error = $_.Exception.Message
    Save-Queue
    throw
} finally {
    [ResearchQueueAwake]::SetThreadExecutionState([uint32]2147483648) | Out-Null
}
