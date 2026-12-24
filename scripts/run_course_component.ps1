param([Parameter(Mandatory=$true)][string]$ActionFile)
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $taskRoot
$dispatch = Get-Content -LiteralPath $ActionFile -Raw | ConvertFrom-Json
if (-not $dispatch.action -or $dispatch.paid_api_requests -ne 0 -or
    $dispatch.action.command -notin @('prepare_labels','drafts','reviews','freeze_labels','prepare_index','dense','graph','primary','grades','analyze') -or
    $dispatch.action.limit -lt 1 -or $dispatch.action.limit -gt 90) { throw 'A bounded local course component is required.' }
if ($dispatch.action.command -in @('drafts','reviews','dense','graph','primary','grades')) {
    & (Join-Path $PSScriptRoot 'switch_research_model.ps1') -Model primary
}
$pythonExe = Join-Path $taskRoot '.venv/Scripts/python.exe'
& $pythonExe -X utf8 -m research.course_component --action-file $ActionFile
if ($LASTEXITCODE -ne 0) { throw ('Course component exited ' + $LASTEXITCODE + '; original results and request reservations were retained.') }
