param([int]$MaxCycles = 1000, [int]$ExistingWorkerProcessId = 0)
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $taskRoot
$activeWorkers = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^python' -and $_.CommandLine -match '-m research\.(public_full_index|shared_graph_validation|shared_graph_development|graphrag_local_run|graphrag_public|paper_local_questions|paper_local_study|rq_local_run|legal_incremental|secondary_reader_preflight)(\s|$)' })
$adopted = $null
if ($ExistingWorkerProcessId) {
    $adopted = $activeWorkers | Where-Object ProcessId -EQ $ExistingWorkerProcessId
    if (-not $adopted -or -not $adopted.CommandLine.Contains((Join-Path $taskRoot '.venv\Scripts\python.exe'))) { throw 'The specified live worker does not belong to this workspace.' }
    if ($activeWorkers | Where-Object CommandLine -NE $adopted.CommandLine) { throw 'An unrelated inference worker is also active.' }
} elseif ($activeWorkers.Count) { throw 'Another research inference worker is active; wait for it or explicitly adopt its verified PID.' }
. (Join-Path $PSScriptRoot 'local_queue_io.ps1')
$pythonExe = Join-Path $taskRoot '.venv/Scripts/python.exe'
$runId = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfff')
$logFolder = Join-Path $taskRoot ('tmp/local-scheduler/' + $runId)
New-Item -ItemType Directory -Path $logFolder -Force | Out-Null
$statePath = Join-Path $taskRoot 'research/completion/local_scheduler.json'
$queue = [ordered]@{run_id=$runId; state='starting'; process_id=$PID; current_stage='initializing'; completed_invocations=0; paid_api_requests=0; source_sha256=(Get-FileHash -LiteralPath $PSCommandPath -Algorithm SHA256).Hash.ToLowerInvariant(); log_folder=$logFolder; started_at=[DateTime]::UtcNow.ToString('o')}
$queue.io_source_sha256 = (Get-FileHash -LiteralPath (Join-Path $PSScriptRoot 'local_queue_io.ps1') -Algorithm SHA256).Hash.ToLowerInvariant()
function Save-Queue {
    $queue.updated_at = [DateTime]::UtcNow.ToString('o')
    Write-QueueSnapshot -Path $statePath -Value $queue -WriterId ($runId + '-' + $PID) | Out-Null
}
function Read-Status([string]$Name) {
    $path = Join-Path $taskRoot ('research/completion/' + $Name + '.json')
    if (Test-Path -LiteralPath $path) { return Get-Content -LiteralPath $path -Raw | ConvertFrom-Json }
    return $null
}
function Invoke-Stage([string]$Name, [string[]]$Arguments, [string]$Environment = 'main') {
    if (Test-Path -LiteralPath (Join-Path $taskRoot 'research/completion/STOP_LOCAL_WORK')) { throw 'STOP_LOCAL_WORK exists; queue stopped before another model request.' }
    $queue.current_stage = $Name
    $queue.state = 'running'
    $queue.stage_started_at = [DateTime]::UtcNow.ToString('o')
    Save-Queue
    $logName = $queue.completed_invocations.ToString('D5') + '-' + $Name
    $workerPython = $pythonExe
    if ($Environment -eq 'graphrag') { $workerPython = Join-Path $taskRoot 'data/public_benchmarks/environments/graphrag-0.3.6/Scripts/python.exe' }
    $workerArguments = @('-X', 'utf8', '-m') + $Arguments
    if ($Environment -eq 'paper') {
        $workerPython = (Get-Process -Id $PID).Path
        $workerArguments = @('-NoProfile', '-File', (Join-Path $PSScriptRoot 'run_paper_component.ps1'), '-ActionFile', $Arguments[0])
    }
    if ($Environment -notin @('main', 'graphrag', 'paper') -or -not (Test-Path -LiteralPath $workerPython)) { throw 'Pinned worker environment missing or unsupported.' }
    $child = Start-Process -FilePath $workerPython -ArgumentList $workerArguments -WorkingDirectory $taskRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $logFolder ($logName + '.log')) -RedirectStandardError (Join-Path $logFolder ($logName + '.error.log')) -PassThru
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
    if ($adopted) {
        $queue.state = 'waiting_for_existing_worker'
        $queue.current_stage = 'adopting-existing-inference-component'
        $queue.child_process_id = $ExistingWorkerProcessId
        $queue.adopted_command = $adopted.CommandLine
        Save-Queue
        $existing = Get-Process -Id $ExistingWorkerProcessId
        $existing.Handle | Out-Null
        while (-not $existing.WaitForExit(2000)) { Save-Queue }
        if ($existing.ExitCode -ne 0) { throw ('Adopted worker exited ' + $existing.ExitCode + '; inspect its original logs before resuming.') }
        $queue.completed_invocations++
        $queue.adopted_worker_completed = $true
        Save-Queue
    }
    & (Join-Path $PSScriptRoot 'switch_research_model.ps1') -Model primary
    # A single child at a time: graph, embedding and answers never compete for
    # the same GPU or bypass each workspace's persistent token reservations.
    for ($cycle = 0; $cycle -lt $MaxCycles; $cycle++) {
        $questions = Read-Status 'paper_questions_status'
        if (-not $questions -or -not $questions.complete) {
            Invoke-Stage 'paper-questions' @('research.paper_local_questions', '--limit', '4')
        }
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
        $extensions = Read-Status 'queue_extensions'
        $graphRagPending = $false
        if ($extensions.graphrag_public_enabled) {
            foreach ($domain in @('mix', 'agriculture', 'cs', 'legal')) {
                $graphRag = Read-Status ('graphrag_public_' + $domain)
                if (-not $graphRag -or -not $graphRag.complete) {
                    $componentLimit = 8
                    if ($validation.complete) { $componentLimit = 32 }
                    Invoke-Stage ($domain + '-graphrag') @('research.graphrag_public', 'advance', '--domain', $domain, '--limit', $componentLimit.ToString()) 'graphrag'
                    $graphRagPending = $true
                    break
                }
            }
        }
        $paper = $null
        if ($extensions.paper_study_enabled) {
            Invoke-Stage 'paper-dispatch' @('research.paper_dispatch', '--limit', '8')
            $paper = Read-Status 'paper_dispatch_status'
            if ($paper.action) {
                Invoke-Stage ($paper.action.domain + '-paper-' + $paper.action.command + '-' + $paper.action.method + '-' + $paper.action.design) @((Join-Path $taskRoot 'research/completion/paper_dispatch_status.json')) 'paper'
            }
        }
        $questions = Read-Status 'paper_questions_status'
        if (-not $pending -and $validation.complete -and $questions.complete -and -not $graphRagPending -and $extensions.graphrag_public_enabled) {
            if (-not $extensions.paper_study_enabled -or $paper.complete) {
                $queue.state = 'current_serialized_work_complete'
                $queue.current_stage = 'legal-update-and-independent-confirmation-still-required'
                Save-Queue
                return
            }
        }
    }
    $queue.state = 'cycle_limit_reached'
    Save-Queue
} catch {
    $queue.state = 'failed'
    $queue.error = $_.Exception.Message
    if ($queue.error -like 'STOP_LOCAL_WORK exists*') { $queue.state = 'stopped_at_component_boundary' }
    Save-Queue
    throw
} finally {
    [ResearchQueueAwake]::SetThreadExecutionState([uint32]2147483648) | Out-Null
}
