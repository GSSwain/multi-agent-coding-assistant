$ErrorActionPreference = "Stop"

$RootDir = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$VenvDir = Join-Path $RootDir ".venv"
$VenvScripts = Join-Path $VenvDir "Scripts"
$SwainitiExe = Join-Path $VenvScripts "swainiti.exe"
$VenvPython = Join-Path $VenvScripts "python.exe"

if (-not (Test-Path $VenvDir)) {
    [Console]::Error.WriteLine("Virtual environment not found. Run .\local\scripts\install.ps1 (or: uv sync) first.")
    exit 1
}

function Find-Uv {
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd) {
        return $cmd.Source
    }
    foreach ($candidate in @(
        (Join-Path $HOME ".local\bin\uv.exe"),
        (Join-Path $HOME ".cargo\bin\uv.exe")
    )) {
        if (Test-Path $candidate) {
            return $candidate
        }
    }
    return $null
}

$UvExe = Find-Uv
if ($null -ne $UvExe) {
    & $UvExe run --project $RootDir --no-sync swainiti @args
    exit $LASTEXITCODE
}

$prevPath = $env:PATH
try {
    if (Test-Path $SwainitiExe) {
        $env:PATH = "$VenvScripts;$env:PATH"
        & $SwainitiExe @args
        exit $LASTEXITCODE
    } elseif (Test-Path $VenvPython) {
        $env:PATH = "$VenvScripts;$env:PATH"
        & $VenvPython -m swainiti.main @args
        exit $LASTEXITCODE
    } else {
        [Console]::Error.WriteLine("Virtual environment not found. Run .\local\scripts\install.ps1 (or: uv sync) first.")
        exit 1
    }
} finally {
    $env:PATH = $prevPath
}
