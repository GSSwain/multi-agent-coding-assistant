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
    if ($null -eq $UvExe) {
        [Console]::Error.WriteLine("uv is required to install and run Swainiti.")
        [Console]::Error.WriteLine("Install uv first (PowerShell):")
        [Console]::Error.WriteLine('  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"')
        [Console]::Error.WriteLine("  # Or via WinGet:")
        [Console]::Error.WriteLine("  winget install --id=astral-sh.uv -e")
        [Console]::Error.WriteLine('Then restart your terminal (or add "$HOME\.local\bin" to PATH) and re-run .\local\scripts\install.ps1.')
        [Console]::Error.WriteLine("Documentation: https://docs.astral.sh/uv/getting-started/installation/")
        exit 1
    }

    Write-Host "Syncing dependencies with uv..."
    Invoke-Checked -FilePath $UvExe -Arguments @("sync", "--locked") -ErrorMessage "Failed to sync dependencies with uv."

    Write-Host "Setting up pre-commit hooks..."
    Invoke-Checked -FilePath $UvExe -Arguments @("run", "--no-sync", "pre-commit", "install")

    Write-Host "Running static analysis (Ruff, Mypy & Bandit)..."
    Invoke-Checked -FilePath $UvExe -Arguments @("run", "--no-sync", "ruff", "check", "src/") -ErrorMessage "Build failed: Ruff linting errors found."
    Invoke-Checked -FilePath $UvExe -Arguments @("run", "--no-sync", "mypy", "src/") -ErrorMessage "Build failed: Mypy type-checking errors found."
    Invoke-Checked -FilePath $UvExe -Arguments @("run", "--no-sync", "bandit", "-c", "pyproject.toml", "-r", "src/") -ErrorMessage "Build failed: Bandit security issues found."

    $SetupLocalLlm = Join-Path $RootDir "local\scripts\setup_local_llm.ps1"
    if (Test-Path $SetupLocalLlm) {
        & $SetupLocalLlm
        if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
    }

    Write-Host "Installation complete. Run: .\local\scripts\run.ps1 (or: uv run swainiti)"
} finally {
    Pop-Location
}
