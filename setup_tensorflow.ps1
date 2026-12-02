$ErrorActionPreference = "Stop"

$projectPython = Join-Path $PSScriptRoot "Python312\python.exe"
$pythonExe = if (Test-Path $projectPython) {
    $projectPython
} else {
    $python = Get-Command python -ErrorAction SilentlyContinue
    if (-not $python) {
        throw "Python is not installed. Install Python 3.12, then run this script again."
    }
    $python.Source
}

$versionLine = & $pythonExe -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
if ($versionLine -notin @("3.9", "3.10", "3.11", "3.12")) {
    throw "Current Python is $versionLine, but TensorFlow 2.16.1 requires Python 3.9-3.12. Install Python 3.12 and make it the active 'python'."
}

$pythonExe -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

Write-Host ""
Write-Host "Ready. To train the model:"
Write-Host ".\.venv\Scripts\python.exe haechoong.py"
