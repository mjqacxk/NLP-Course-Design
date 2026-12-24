param([Parameter(Mandatory=$true)][string]$ActionFile)
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $taskRoot
$dispatch = Get-Content -LiteralPath $ActionFile -Raw | ConvertFrom-Json
$action = $dispatch.action
if (-not $action -or $dispatch.paid_api_requests -ne 0 -or
    $action.source -notin @('hotpotqa','2wikimultihopqa') -or
    $action.command -notin @('freeze_candidate','acquire','prepare','dense','graph','primary','secondary','analyze','analyze_secondary') -or
    $action.limit -lt 1 -or $action.limit -gt 90) { throw 'Unrecognized local independent-experiment component.' }
$pythonExe = Join-Path $taskRoot '.venv/Scripts/python.exe'
$modelPhase = $action.command -in @('dense','graph','primary','secondary')
try {
    if ($modelPhase) {
        $model = 'primary'
        if ($action.command -eq 'secondary') { $model = 'secondary' }
        & (Join-Path $PSScriptRoot 'switch_research_model.ps1') -Model $model
    }
    if ($action.command -eq 'freeze_candidate') {
        & $pythonExe -X utf8 -m research.confirmation_data freeze-candidate
    } elseif ($action.command -eq 'acquire') {
        & $pythonExe -X utf8 -m research.confirmation_acquisition $action.source --max-pages $action.limit
    } elseif ($action.command -eq 'analyze') {
        & $pythonExe -X utf8 -m research.confirmation_analysis $action.source
    } elseif ($action.command -eq 'analyze_secondary') {
        & $pythonExe -X utf8 -m research.confirmation_analysis $action.source --secondary
    } else {
        & $pythonExe -X utf8 -m research.confirmation_study $action.source $action.command --limit $action.limit
    }
    if ($LASTEXITCODE -ne 0) { throw ('Independent component exited ' + $LASTEXITCODE + '; raw results and request reservations were retained.') }
} finally {
    if ($action.command -eq 'secondary') { & (Join-Path $PSScriptRoot 'switch_research_model.ps1') -Model primary }
}
