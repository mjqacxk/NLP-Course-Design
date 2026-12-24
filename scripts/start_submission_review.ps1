param([int]$Port = 8768)
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $taskRoot
$pythonExe = Join-Path $taskRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) { throw 'Install Python dependencies first; see SUBMISSION_README.md.' }
& $pythonExe -X utf8 -m scripts.prepare_submission
if ($LASTEXITCODE -ne 0) { throw 'Submission verification failed.' }
$env:COURSE_DEMO_ENABLED = 'false'
$env:MODEL_CALLS_ENABLED = 'false'
$env:EMBEDDING_CALLS_ENABLED = 'false'
$env:KG_EMBEDDING_CALLS_ENABLED = 'false'
Write-Output ('Offline review: http://127.0.0.1:' + $Port + '/#graph')
& $pythonExe -m uvicorn backend.main:app --host 127.0.0.1 --port $Port
