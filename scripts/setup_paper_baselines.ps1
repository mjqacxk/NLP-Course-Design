param()
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $projectRoot
$bootstrapDirectory = Join-Path $projectRoot 'tmp\paper_bootstrap'
$uvExecutable = Join-Path $bootstrapDirectory 'bin\uv.exe'
if (-not (Test-Path -LiteralPath $uvExecutable)) {
    & (Join-Path $projectRoot '.venv\Scripts\python.exe') -m pip install --target $bootstrapDirectory 'uv==0.13.7' --disable-pip-version-check
    if ($LASTEXITCODE -ne 0) { throw 'Could not prepare isolated uv bootstrap' }
}
$env:UV_PYTHON_INSTALL_DIR = Join-Path $projectRoot 'data\public_benchmarks\environments\python'
& $uvExecutable python install 3.12.16 --no-bin --no-registry
if ($LASTEXITCODE -ne 0) { throw 'Could not prepare Python 3.12' }
$environmentDirectory = Join-Path $projectRoot 'data\public_benchmarks\environments\graphrag-0.3.6'
$pythonExecutable = Join-Path $environmentDirectory 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExecutable)) {
    & $uvExecutable venv --python 3.12.16 $environmentDirectory
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the isolated GraphRAG environment' }
}
$lock = Join-Path $projectRoot 'research\independent_baselines\graphrag-py312-lock.txt'
if (-not (Test-Path -LiteralPath $lock)) { throw 'Missing recorded dependency lock' }
& $uvExecutable pip install --python $pythonExecutable --link-mode copy --overrides (Join-Path $projectRoot 'research\configs\graphrag-0.3.6-overrides.txt') -r $lock
if ($LASTEXITCODE -ne 0) { throw 'Could not install the recorded GraphRAG dependency set' }
& $pythonExecutable -X utf8 -m research.graphrag_probe
if ($LASTEXITCODE -ne 0) { throw 'GraphRAG structural probe failed; no real model requests were authorized' }
& $pythonExecutable -X utf8 -m research.graphrag_cli_preflight
if ($LASTEXITCODE -ne 0) { throw 'GraphRAG offline CLI initialization/configuration preflight failed' }
