$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$Python = if ($env:CONVERSION_PYTHON) {
    $env:CONVERSION_PYTHON
} else {
    "E:\miniconda\envs\machine-learning\python.exe"
}

if (-not (Test-Path -LiteralPath $Python)) {
    throw "找不到 Python 解释器：$Python。可通过 CONVERSION_PYTHON 环境变量指定其他解释器。"
}

& $Python -m scripts.train `
    --recsys-dir data/raw/recsys_2025 `
    --user-limit 1000 `
    --limit-per-file 20000 `
    --start-time 2022-06-23 `
    --end-time 2022-11-09 `
    --output reports/evaluation/recsys_subset

exit $LASTEXITCODE
