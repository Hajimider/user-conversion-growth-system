$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$Python = if ($env:CONVERSION_PYTHON) { $env:CONVERSION_PYTHON } else { "E:\miniconda\envs\machine-learning\python.exe" }
if (-not (Test-Path -LiteralPath $Python)) { throw "找不到 Python 解释器：$Python。可通过 CONVERSION_PYTHON 环境变量指定其他解释器。" }

& $Python -m scripts.train_amex `
  --input data/raw/amex_campus_2025/amex_data.csv `
  --row-limit 300000 `
  --output reports/evaluation/amex_offer_click

exit $LASTEXITCODE
