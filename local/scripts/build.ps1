<#
.SYNOPSIS
    Local CI-parity build & validation script for Windows (PowerShell).
.DESCRIPTION
    Mirrors .github/workflows/reusable-test.yml (ci-windows.yml):
      1. Ruff lint & format checks
      2. Mypy static type analysis
      3. Bandit security audit
      4. Unit tests
      5. Ollama readiness gate (--gate-only)
      6. Real Ollama E2E code generation validation
.PARAMETER SkipE2E
    Skip the Ollama readiness gate and real Ollama E2E validation.
.PARAMETER Model
    Override the Ollama model used for E2E validation.
.PARAMETER Pull
    Pull the Ollama model if not installed yet.
#>
param(
    [switch]$SkipE2E,
    [string]$Model = "",
    [switch]$Pull
)

$ErrorActionPreference = "Stop"

$RootDir = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [string[]]$Arguments = @(),
        [string]$ErrorMessage = ""
    )
    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        if ($ErrorMessage) {
            [Console]::Error.WriteLine($ErrorMessage)
        } else {
            [Console]::Error.WriteLine("Command failed with exit code ${LASTEXITCODE}: $FilePath $($Arguments -join ' ')")
        }
        exit $LASTEXITCODE
    }
}

Push-Location $RootDir
try {
    $VenvScripts = Join-Path $RootDir ".venv\Scripts"
    $VenvPython = Join-Path $VenvScripts "python.exe"
    if (Test-Path $VenvPython) {
        $env:PATH = "$VenvScripts;$env:PATH"
        $PythonExe = $VenvPython
        $RuffExe = Join-Path $VenvScripts "ruff.exe"
        $MypyExe = Join-Path $VenvScripts "mypy.exe"
        $BanditExe = Join-Path $VenvScripts "bandit.exe"
    } else {
        $PythonCmd = Get-Command python -ErrorAction SilentlyContinue
        if ($null -eq $PythonCmd) {
            [Console]::Error.WriteLine("Python 3.9+ not found. Run .\local\scripts\install.ps1 first.")
            exit 1
        }
        $PythonExe = $PythonCmd.Source
        $RuffExe = "ruff"
        $MypyExe = "mypy"
        $BanditExe = "bandit"
    }

    $SrcDir = Join-Path $RootDir "src"
    if ($env:PYTHONPATH) {
        $env:PYTHONPATH = "$SrcDir;$($env:PYTHONPATH)"
    } else {
        $env:PYTHONPATH = $SrcDir
    }
    $env:PYTHONUTF8 = "1"
    $env:PYTHONIOENCODING = "utf-8"

    Write-Host "=== [1/6] Ruff lint check ==="
    Invoke-Checked -FilePath $RuffExe -Arguments @("check", ".") -ErrorMessage "Build failed: Ruff linting errors found."

    Write-Host "=== [2/6] Ruff format check ==="
    Invoke-Checked -FilePath $RuffExe -Arguments @("format", "--check", ".") -ErrorMessage "Build failed: Ruff formatting differences found."

    Write-Host "=== [3/6] Mypy static type check ==="
    Invoke-Checked -FilePath $MypyExe -Arguments @("src") -ErrorMessage "Build failed: Mypy type-checking errors found."

    Write-Host "=== [4/6] Bandit security audit ==="
    Invoke-Checked -FilePath $BanditExe -Arguments @("-c", "pyproject.toml", "-r", "src/") -ErrorMessage "Build failed: Bandit security issues found."

    Write-Host "=== [5/6] Unit tests ==="
    Invoke-Checked -FilePath $PythonExe -Arguments @("-m", "unittest", "discover", "-s", "tests", "-v") -ErrorMessage "Build failed: Unit tests failed."

    if ($SkipE2E) {
        Write-Host "=== [6/6] Skipping Ollama E2E validation (-SkipE2E) ==="
        Write-Host "Local build passed (static analysis + unit tests)."
        exit 0
    }

    $E2EScript = Join-Path $RootDir "local\scripts\validate_ollama_e2e.py"
    $E2EBaseArgs = @($E2EScript)
    if ($Model) {
        $E2EBaseArgs += @("--model", $Model)
    }
    if ($Pull) {
        $E2EBaseArgs += @("--pull")
    }

    Write-Host "=== [6a/6] Gate - Ensure Ollama is up and model is warmed up ==="
    Invoke-Checked -FilePath $PythonExe -Arguments ($E2EBaseArgs + @("--gate-only")) -ErrorMessage "Build failed: Ollama readiness gate failed."

    Write-Host "=== [6b/6] Real Ollama E2E code generation validation ==="
    Invoke-Checked -FilePath $PythonExe -Arguments $E2EBaseArgs -ErrorMessage "Build failed: Real Ollama E2E validation failed."

    Write-Host "Local build passed (all static checks, unit tests, and real Ollama E2E validation)."
} finally {
    Pop-Location
}
