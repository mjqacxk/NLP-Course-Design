param([Parameter(Mandatory=$true)][string]$ActionFile)
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $taskRoot
$dispatch = Get-Content -LiteralPath $ActionFile -Raw | ConvertFrom-Json
$action = $dispatch.action
if (-not $action -or $action.command -notin @('answers','judges','secondary_preflight','legal_advance') -or $action.domain -notin @('agriculture','cs','legal','mix') -or
    $action.design -notin @('native','controlled') -or $action.method -notin @('naive','hyde','lightrag','graphrag','rq_rag','secondary_reader','legal_incremental','lightrag_without_high','lightrag_without_low','lightrag_without_original') -or
    $action.limit -lt 1 -or $action.limit -gt 125) { throw 'Unrecognized frozen paper component.' }
$rqNative = $action.command -eq 'answers' -and $action.method -eq 'rq_rag' -and $action.design -eq 'native'
$secondaryPreflight = $action.command -eq 'secondary_preflight' -and $action.method -eq 'secondary_reader' -and $action.limit -eq 6
if (($action.command -eq 'secondary_preflight') -ne $secondaryPreflight -or ($action.method -eq 'secondary_reader') -ne $secondaryPreflight) { throw 'Secondary preflight identity differs.' }
$legalAdvance = $action.command -eq 'legal_advance' -and $action.method -eq 'legal_incremental' -and $action.domain -eq 'legal' -and $action.limit -eq 4
if (($action.command -eq 'legal_advance') -ne $legalAdvance -or ($action.method -eq 'legal_incremental') -ne $legalAdvance) { throw 'Legal update component identity differs.' }
$model = 'primary'
$pythonExe = Join-Path $taskRoot '.venv/Scripts/python.exe'
if ($rqNative) {
    $model = 'rq'
    $pythonExe = Join-Path $taskRoot 'data/local_runtime/environments/rq-convert/Scripts/python.exe'
} elseif ($secondaryPreflight) {
    $model = 'secondary'
} elseif ($action.method -eq 'graphrag' -and $action.command -eq 'answers') {
    $pythonExe = Join-Path $taskRoot 'data/public_benchmarks/environments/graphrag-0.3.6/Scripts/python.exe'
}
$pointer = Get-Content -LiteralPath 'research/completion/paper_study_pointer.json' -Raw | ConvertFrom-Json
if ($pointer.id -ne $dispatch.study_id -or $dispatch.paid_api_requests -ne 0) { throw 'Paper component study identity changed.' }
try {
    & (Join-Path $PSScriptRoot 'switch_research_model.ps1') -Model $model
    if ($secondaryPreflight) {
        & $pythonExe -X utf8 -m research.secondary_reader_preflight run
    } elseif ($legalAdvance) {
        & $pythonExe -X utf8 -m research.legal_incremental advance --limit $action.limit
    } else {
        & $pythonExe -X utf8 -m research.paper_local_study $action.command --domain $action.domain --method $action.method --design $action.design --limit $action.limit
    }
    if ($LASTEXITCODE -ne 0) { throw ('Paper component exited ' + $LASTEXITCODE + '; original requests and failure records were retained.') }
} finally {
    if ($rqNative -or $secondaryPreflight) { & (Join-Path $PSScriptRoot 'switch_research_model.ps1') -Model primary }
}
