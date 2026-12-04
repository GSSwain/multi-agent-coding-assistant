<#
.SYNOPSIS
    Local CI-parity build & validation script for Windows (PowerShell).
.DESCRIPTION
    Mirrors .github/workflows/reusable-test.yml (ci-windows.yml) using uv:
      1. Ruff lint & format checks
      2. Mypy static type analysis
      3. Bandit security audit
      4. Unit tests
      5. Ollama readiness gate (--gate-only)
      6. E2E tests
.PARAMETER SkipE2E
    Skip the Ollama readiness gate and E2E tests.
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
            $dir = Split-Path -Parent $candidate
            $env:PATH = "$dir;$env:PATH"
            return $candidate
        }
    }
    return $null
}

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
    $UvExe = Find-Uv
    $VenvScripts = Join-Path $RootDir ".venv\Scripts"
    $VenvPython = Join-Path $VenvScripts "python.exe"
    $HasVenv = Test-Path $VenvPython

    if ($null -eq $UvExe -and -not $HasVenv) {
        [Console]::Error.WriteLine("uv not found. Install uv (https://docs.astral.sh/uv/) and run .\local\scripts\install.ps1 (or: uv sync) first.")
        exit 1
    }

    if ($null -eq $UvExe -and $HasVenv) {
        $env:PATH = "$VenvScripts;$env:PATH"
    }

    function Invoke-InEnv {
        param(
            [Parameter(Mandatory = $true)][string]$Command,
            [string[]]$Arguments = @(),
            [string]$ErrorMessage = ""
        )
        if ($null -ne $UvExe) {
            $syncFlag = if (Test-Path $VenvPython) { "--no-sync" } else { "--locked" }
            $uvArgs = @("run", $syncFlag, $Command) + $Arguments
            Invoke-Checked -FilePath $UvExe -Arguments $uvArgs -ErrorMessage $ErrorMessage
        } else {
            $exe = if ($Command -eq "python") { $VenvPython } else { Join-Path $VenvScripts "$Command.exe" }
            Invoke-Checked -FilePath $exe -Arguments $Arguments -ErrorMessage $ErrorMessage
        }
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
    Invoke-InEnv -Command "ruff" -Arguments @("check", ".") -ErrorMessage "Build failed: Ruff linting errors found."

    Write-Host "=== [2/6] Ruff format check ==="
    Invoke-InEnv -Command "ruff" -Arguments @("format", "--check", ".") -ErrorMessage "Build failed: Ruff formatting differences found."

    Write-Host "=== [3/6] Mypy static type check ==="
    Invoke-InEnv -Command "mypy" -Arguments @("src") -ErrorMessage "Build failed: Mypy type-checking errors found."

    Write-Host "=== [4/6] Bandit security audit ==="
    Invoke-InEnv -Command "bandit" -Arguments @("-c", "pyproject.toml", "-r", "src/") -ErrorMessage "Build failed: Bandit security issues found."

    Write-Host "=== [5/6] Unit tests & ADK 2 output quality evals ==="
    Invoke-InEnv -Command "python" -Arguments @("-m", "unittest", "discover", "-s", "tests", "-v") -ErrorMessage "Build failed: Unit tests failed."
    Invoke-InEnv -Command "python" -Arguments @("-m", "maca.eval_runner") -ErrorMessage "Build failed: ADK 2 output quality evals failed."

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
    Invoke-InEnv -Command "python" -Arguments ($E2EBaseArgs + @("--gate-only")) -ErrorMessage "Build failed: Ollama readiness gate failed."

    Write-Host "=== [6b/6] E2E tests ==="
    Invoke-InEnv -Command "python" -Arguments $E2EBaseArgs -ErrorMessage "Build failed: E2E tests failed."

    Write-Host "Local build passed (all static checks, unit tests, and E2E tests)."
} finally {
    Pop-Location
}
