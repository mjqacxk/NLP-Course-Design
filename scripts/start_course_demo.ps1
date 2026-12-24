param([int]$Port = 8768)
$ErrorActionPreference = 'Stop'
# Prefer modules belonging to this PowerShell when launched from a different host version.
$env:PSModulePath = (Join-Path $PSHOME 'Modules') + [IO.Path]::PathSeparator + $env:PSModulePath
$taskRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $taskRoot
$workers = @(Get-CimInstance Win32_Process | Where-Object {
    $_.Name -match '^python' -and $_.CommandLine -match '-m research\.(shared_graph_validation|public_full_index|graphrag_public|paper_local_study|confirmation_study)(\s|$)'
})
if ($workers.Count) { throw 'Pause public benchmark workers and save their checkpoints before starting the course demo.' }
$profilePath = Join-Path $taskRoot 'config/course_reader_provider.json'
$readerProvider = $env:COURSE_READER_PROVIDER
if (-not $readerProvider) {
    $readerProvider = if (Test-Path -LiteralPath $profilePath) { (Get-Content -LiteralPath $profilePath -Raw | ConvertFrom-Json).provider } else { 'local' }
}
if ($readerProvider -notin @('deepseek', 'local')) { throw 'Invalid teaching provider configuration.' }
if ($readerProvider -eq 'local') { & (Join-Path $PSScriptRoot 'start_course_reader.ps1') }
Write-Output ('Teaching provider: ' + $readerProvider)
$listeners = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)
$reuseExisting = $false
if ($listeners.Count) {
    $current = Invoke-RestMethod ('http://127.0.0.1:' + $Port + '/api/course-demo/status') -TimeoutSec 5
    if (-not $current.enabled) { throw 'The port is occupied by another service. Close it or select another port with -Port.' }
    if ($current.runtime_version -ne 'gap-repairs-v1') { throw 'This port runs an older backend. Restart the course server to load the repaired version.' }
    $teaching = (Invoke-RestMethod ('http://127.0.0.1:' + $Port + '/api/models/status') -TimeoutSec 25).services.course_answer
    if ($teaching.provider -and $teaching.provider -ne $readerProvider) { throw 'Running teaching provider differs from configuration. Restart the course server.' }
    if ($current.ready -and $teaching.available) { Write-Output ('Course demo is ready: http://127.0.0.1:' + $Port); return }
    $reuseExisting = $true
}
& (Join-Path $PSScriptRoot 'start_local_embedding.ps1')
& (Join-Path $PSScriptRoot 'switch_research_model.ps1') -Model primary -KeepCourseReader
$pythonExe = Join-Path $taskRoot '.venv/Scripts/python.exe'
& $pythonExe -X utf8 -m backend.course_demo build
if ($LASTEXITCODE -ne 0) { throw 'The local course index is incomplete. Check the build logs.' }
& $pythonExe -X utf8 -m research.build_reviewed_course
if ($LASTEXITCODE -ne 0) { throw 'The reviewed serving index is incomplete. Check the build logs.' }
& $pythonExe -X utf8 -m scripts.seal_serving_index
if ($LASTEXITCODE -ne 0) { throw 'The complete serving manifest could not be verified.' }
if ($reuseExisting) {
    for ($attempt = 0; $attempt -lt 16; $attempt++) {
        $current = Invoke-RestMethod ('http://127.0.0.1:' + $Port + '/api/course-demo/status') -TimeoutSec 5
        if ($current.ready) { Write-Output ('Course demo is ready: http://127.0.0.1:' + $Port); return }
        Start-Sleep -Milliseconds 500
    }
    throw ('Course server is listening but not ready: ' + $current.reason)
}
$env:COURSE_DEMO_ENABLED = 'true'
$env:MODEL_CALLS_ENABLED = 'false'
$env:EMBEDDING_CALLS_ENABLED = 'false'
$env:KG_EMBEDDING_CALLS_ENABLED = 'false'
& $pythonExe -m uvicorn backend.main:app --host 127.0.0.1 --port $Port
