$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
New-Item -ItemType Directory -Force research/sources | Out-Null
if (-not (Test-Path -LiteralPath 'research/sources/LightRAG-v1.5.7')) {
    git clone --depth 1 --branch v1.5.7 https://github.com/HKUDS/LightRAG.git research/sources/LightRAG-v1.5.7
    if ($LASTEXITCODE -ne 0) { throw '工程源码获取失败' }
}
if (-not (Test-Path -LiteralPath 'research/sources/LightRAG-early')) {
    git clone --no-checkout --filter=blob:none --depth 1 https://github.com/HKUDS/LightRAG.git research/sources/LightRAG-early
    if ($LASTEXITCODE -ne 0) { throw '早期源码获取失败' }
    git -C research/sources/LightRAG-early fetch --depth 1 origin eeded24b42b518a3dfbb96276b3afee1e613cc6f
    if ($LASTEXITCODE -ne 0) { throw '固定提交获取失败' }
    git -C research/sources/LightRAG-early checkout --detach FETCH_HEAD
}
if (-not (Test-Path -LiteralPath 'research/sources/lightrag-emnlp2025.pdf')) {
    Invoke-WebRequest 'https://aclanthology.org/2025.findings-emnlp.568.pdf' -OutFile 'research/sources/lightrag-emnlp2025.pdf'
}
Write-Output '工程 SHA 应为 28ff1b05f2ac3f3e6fa14dd2cd33656579bd0c9c；早期 SHA 应为 eeded24b42b518a3dfbb96276b3afee1e613cc6f。'
