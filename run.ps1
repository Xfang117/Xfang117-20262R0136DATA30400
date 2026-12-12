$ErrorActionPreference = 'Stop'
$pythonExecutable = if ($env:PYTHON) { $env:PYTHON } else { 'python' }
Push-Location -LiteralPath $PSScriptRoot
try {
    & $pythonExecutable (Join-Path $PSScriptRoot 'run.py') @args
    $processResult = $LASTEXITCODE
}
finally {
    Pop-Location
}
exit $processResult

