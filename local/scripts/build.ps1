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

    Invoke-InEnv -Command "poe" -Arguments @("check") -ErrorMessage "Build failed: static checks, unit tests, or quality evals failed."

    if ($SkipE2E) {
        Write-Host "Skipping Ollama E2E validation (-SkipE2E)."
        Write-Host "Local build passed (static analysis + unit tests + evals)."
        exit 0
    }

    $E2EArgs = @("e2e")
    if ($Model) {
        $E2EArgs += @("--model", $Model)
    }
    if ($Pull) {
        $E2EArgs += @("--pull")
    }

    Invoke-InEnv -Command "poe" -Arguments $E2EArgs -ErrorMessage "Build failed: Ollama readiness gate or E2E tests failed."

    Write-Host "Local build passed (all static checks, unit tests, evals, and E2E tests)."
} finally {
    Pop-Location
}
