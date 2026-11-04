param([switch]$Dev, [int]$Port = 8765)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$pythonExe = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) { throw '请先运行 scripts\setup.ps1' }
if ($Dev) {
    & $pythonExe -m uvicorn backend.main:app --host 127.0.0.1 --port $Port --reload
} else {
    if (-not (Test-Path -LiteralPath 'frontend\dist\index.html')) { throw '请先构建前端：cd frontend; npm run build' }
    & $pythonExe -m uvicorn backend.main:app --host 127.0.0.1 --port $Port
}
