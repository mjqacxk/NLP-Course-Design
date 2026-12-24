param([int]$MaxCycles = 5000, [int]$ExistingWorkerProcessId = 0)
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $taskRoot
$activeWorkers = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^python' -and $_.CommandLine -match '-m research\.(public_full_index|shared_graph_validation|shared_graph_development|graphrag_local_run|graphrag_public|paper_local_questions|paper_local_study|rq_local_run|legal_incremental|secondary_reader_preflight|confirmation_study|course_component|course_silver|course_study|course_grade)(\s|$)' })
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
$profilePath = Join-Path $taskRoot 'research/completion/local_runtime_profile.json'
$runtimeProfile = Get-Content -LiteralPath $profilePath -Raw | ConvertFrom-Json
if ($runtimeProfile.summary_context_size -ne 4000 -or $runtimeProfile.server_context_tokens -ne 8192 -or
    (Get-FileHash -LiteralPath (Join-Path $taskRoot $runtimeProfile.compatibility_evidence) -Algorithm SHA256).Hash.ToLowerInvariant() -ne $runtimeProfile.compatibility_evidence_sha256) {
    throw 'The frozen bounded runtime profile or its actual context audit differs.'
}
$env:SUMMARY_CONTEXT_SIZE = $runtimeProfile.summary_context_size.ToString()
$env:PYTHONHASHSEED = $runtimeProfile.python_hash_seed.ToString()
$queue.runtime_profile_id = $runtimeProfile.id
$queue.runtime_profile_sha256 = (Get-FileHash -LiteralPath $profilePath -Algorithm SHA256).Hash.ToLowerInvariant()
$queue.validation_documents_per_cycle = 128
Copy-Item -LiteralPath $profilePath -Destination (Join-Path $logFolder 'runtime_profile.json')
$controllerSources = [ordered]@{}
foreach ($sourceName in @('run_local_research_queue.ps1','local_queue_io.ps1','switch_research_model.ps1','run_paper_component.ps1','run_confirmation_component.ps1','run_course_component.ps1')) {
    $sourcePath = Join-Path $PSScriptRoot $sourceName
    $controllerSources[$sourceName] = (Get-FileHash -LiteralPath $sourcePath -Algorithm SHA256).Hash.ToLowerInvariant()
    Copy-Item -LiteralPath $sourcePath -Destination (Join-Path $logFolder $sourceName)
}
Write-QueueSnapshot -Path (Join-Path $logFolder 'source_manifest.json') -Value $controllerSources -WriterId $runId | Out-Null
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
    Write-QueueSnapshot -Path (Join-Path $logFolder ($logName + '.runtime.json')) -Value ([ordered]@{
        stage=$Name; arguments=$Arguments; environment=$Environment; runtime_profile_id=$runtimeProfile.id;
        summary_context_size=$runtimeProfile.summary_context_size; server_context_tokens=$runtimeProfile.server_context_tokens;
        started_at=$queue.stage_started_at
    }) -WriterId $runId | Out-Null
    $workerPython = $pythonExe
    if ($Environment -eq 'graphrag') { $workerPython = Join-Path $taskRoot 'data/public_benchmarks/environments/graphrag-0.3.6/Scripts/python.exe' }
    $workerArguments = @('-X', 'utf8', '-m') + $Arguments
    if ($Environment -in @('paper','confirmation','course')) {
        $workerPython = (Get-Process -Id $PID).Path
        $wrapper = 'run_paper_component.ps1'
        if ($Environment -eq 'confirmation') { $wrapper = 'run_confirmation_component.ps1' }
        if ($Environment -eq 'course') { $wrapper = 'run_course_component.ps1' }
        $workerArguments = @('-NoProfile', '-File', (Join-Path $PSScriptRoot $wrapper), '-ActionFile', $Arguments[0])
    }
    if ($Environment -notin @('main', 'graphrag', 'paper','confirmation','course') -or -not (Test-Path -LiteralPath $workerPython)) { throw 'Pinned worker environment missing or unsupported.' }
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
    $extensions = Read-Status 'queue_extensions'
    $secondary = Read-Status 'secondary_reader_preflight'
    if ($extensions.secondary_reader_preflight_enabled -and $secondary.state -eq 'prepared') {
        Invoke-Stage 'startup-paper-dispatch' @('research.paper_dispatch', '--limit', '8')
        $startup = Read-Status 'paper_dispatch_status'
        if ($startup.action.command -ne 'secondary_preflight') { throw 'The prepared secondary preflight was not the expected startup component.' }
        Invoke-Stage 'secondary-reader-preflight' @((Join-Path $taskRoot 'research/completion/paper_dispatch_status.json')) 'paper'
    }
    # A single child at a time: graph, embedding and answers never compete for
    # the same GPU or bypass each workspace's persistent token reservations.
    for ($cycle = 0; $cycle -lt $MaxCycles; $cycle++) {
        $questions = Read-Status 'paper_questions_status'
        if (-not $questions -or -not $questions.complete) {
            Invoke-Stage 'paper-questions' @('research.paper_local_questions', '--limit', '4')
        }
        $validation = Read-Status 'validation_study_status'
        if (-not $validation -or $validation.dense_documents -lt $validation.documents_planned) {
            Invoke-Stage 'validation-dense' @('research.shared_graph_validation', 'dense', '--limit', $queue.validation_documents_per_cycle.ToString())
        }
        $validation = Read-Status 'validation_study_status'
        if (-not $validation.graph_complete) {
            Invoke-Stage 'validation-graph' @('research.shared_graph_validation', 'graph', '--limit', $queue.validation_documents_per_cycle.ToString())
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
        $confirmation = $null
        if ($extensions.independent_confirmation_enabled) {
            $confirmationArguments = @('research.confirmation_dispatch')
            $courseBeforeDispatch = Read-Status 'course_dispatch_status'
            $coursePrimaryFinished = -not $extensions.course_transfer_enabled -or $courseBeforeDispatch.complete -or $courseBeforeDispatch.state -eq 'label_revision_required'
            if (-not $pending -and $validation.complete -and $questions.complete -and -not $graphRagPending -and $paper.complete -and $coursePrimaryFinished) {
                $confirmationArguments += '--allow-secondary'
            }
            Invoke-Stage 'confirmation-dispatch' $confirmationArguments
            $confirmation = Read-Status 'confirmation_dispatch_status'
            if ($confirmation.action) {
                Invoke-Stage ('confirmation-' + $confirmation.action.source + '-' + $confirmation.action.command) @((Join-Path $taskRoot 'research/completion/confirmation_dispatch_status.json')) 'confirmation'
            }
        }
        $course = $null
        if ($extensions.course_transfer_enabled -and $validation.complete) {
            Invoke-Stage 'course-dispatch' @('research.course_dispatch')
            $course = Read-Status 'course_dispatch_status'
            if ($course.action) {
                Invoke-Stage ('course-' + $course.action.command) @((Join-Path $taskRoot 'research/completion/course_dispatch_status.json')) 'course'
            }
        }
        if (-not $pending -and $validation.complete -and $questions.complete -and -not $graphRagPending -and $extensions.graphrag_public_enabled) {
            if ((-not $extensions.paper_study_enabled -or $paper.complete) -and (-not $extensions.independent_confirmation_enabled -or $confirmation.complete)) {
                if ($extensions.course_transfer_enabled -and -not $course.complete) {
                    if ($course.state -ne 'label_revision_required') { continue }
                    $queue.state = 'waiting_for_course_label_revision'
                    $queue.current_stage = 'course-silver-quota-not-met'
                    Save-Queue
                    return
                }
                $queue.state = 'current_serialized_work_complete'
                $queue.current_stage = 'experiment-components-finished-final-audits-still-required'
                if (-not $extensions.course_transfer_enabled) { $queue.current_stage = 'public-experiments-finished-course-and-final-audits-still-required' }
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
