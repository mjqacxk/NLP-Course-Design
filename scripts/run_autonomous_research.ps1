param([string]$StudyId = '69a21e20f0e3b10924d90acd')
$ErrorActionPreference = 'Stop'
if ($StudyId -notmatch '^[0-9a-f]{24}$') { throw 'Exact local study ID required.' }
$taskRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $taskRoot
$pythonExe = Join-Path $taskRoot '.venv\Scripts\python.exe'
& (Join-Path $PSScriptRoot 'start_local_model.ps1')
$commands = @(
    @('research.autonomous_dataset','prepare'),
    @('research.autonomous_dataset','retrieval'),
    @('research.local_qa_study','run'),
    @('research.autonomous_course_review'),
    @('research.normalize_autonomous_reviews'),
    @('research.local_qa_study','status'),
    @('research.verify_autonomous_local')
)
foreach ($arguments in $commands) {
    & $pythonExe -X utf8 -m @arguments --id $StudyId
    if ($LASTEXITCODE -ne 0) { throw ('Autonomous step failed: ' + ($arguments -join ' ')) }
}
