param(
    [string]$Model = "",
    [string]$Family = "",
    [double]$HeadroomGb = 10.0,
    [switch]$ProbeInstalled
)

$ErrorActionPreference = "Stop"

$RootDir = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$SelectorScript = Join-Path $RootDir "src\swainiti\local_model_selector.py"
$OllamaVersion = if ($env:OLLAMA_VERSION) {
    $env:OLLAMA_VERSION
} else {
    (Get-Content (Join-Path $RootDir ".github\ollama-version") -Raw).Trim()
}
$OllamaUrl = "http://127.0.0.1:11434/api/tags"
$OllamaVersionUrl = "http://127.0.0.1:11434/api/version"
$InvariantCulture = [System.Globalization.CultureInfo]::InvariantCulture

if ($OllamaVersion -notmatch '^\d+\.\d+\.\d+$') {
    [Console]::Error.WriteLine("Error: OLLAMA_VERSION must be a semantic version (got: $OllamaVersion).")
    exit 1
}

if (-not $PSBoundParameters.ContainsKey("Model") -and $env:OLLAMA_MODEL) {
    $Model = $env:OLLAMA_MODEL
}

if (-not $PSBoundParameters.ContainsKey("Family") -and $env:SWAINITI_LOCAL_MODEL_FAMILY) {
    $Family = $env:SWAINITI_LOCAL_MODEL_FAMILY
}

if (-not $PSBoundParameters.ContainsKey("HeadroomGb") -and $env:SWAINITI_OS_HEADROOM_GB) {
    $parsedHeadroom = 0.0
    if ([double]::TryParse($env:SWAINITI_OS_HEADROOM_GB, [System.Globalization.NumberStyles]::Float, $InvariantCulture, [ref]$parsedHeadroom) -and $parsedHeadroom -ge 0) {
        $HeadroomGb = $parsedHeadroom
    } else {
        [Console]::Error.WriteLine("Error: SWAINITI_OS_HEADROOM_GB must be a non-negative number (got: $env:SWAINITI_OS_HEADROOM_GB).")
        exit 1
    }
}

if ($HeadroomGb -lt 0) {
    [Console]::Error.WriteLine("Error: -HeadroomGb must be non-negative (got: $HeadroomGb).")
    exit 1
}

Write-Host "=== Local LLM Setup Script (Ollama) ==="

function Test-OllamaReady {
    try {
        Invoke-RestMethod -Uri $OllamaUrl -Method Get -TimeoutSec 2 -ErrorAction Stop | Out-Null
        return $true
    } catch {
        return $false
    }
}

function Resolve-OllamaCommand {
    $cmd = Get-Command ollama -ErrorAction SilentlyContinue
    if ($cmd) {
        return $cmd.Source
    }
    if ($env:LOCALAPPDATA) {
        $defaultPath = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
        if (Test-Path $defaultPath) {
            return $defaultPath
        }
    }
    return $null
}

function Get-OllamaCliVersion {
    param([string]$Executable)
    try {
        $output = (& $Executable --version 2>&1 | Out-String).Trim()
        if ($LASTEXITCODE -ne 0) {
            return $null
        }
        $match = [regex]::Match($output, '\d+\.\d+\.\d+')
        if ($match.Success) {
            return $match.Value
        }
        return $output
    } catch {
        return $null
    }
}

function Get-RunningOllamaVersion {
    try {
        $response = Invoke-RestMethod -Uri $OllamaVersionUrl -Method Get -TimeoutSec 2 -ErrorAction Stop
        return $response.version
    } catch {
        return $null
    }
}

function Find-Python3 {
    $venvPython = Join-Path $RootDir ".venv\Scripts\python.exe"
    if (Test-Path $venvPython) {
        return [PSCustomObject]@{ Exe = $venvPython; PrefixArgs = @() }
    }

    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        if (Get-Command python -ErrorAction SilentlyContinue) {
            try {
                & python -c "import sys; raise SystemExit(0 if sys.version_info[0] >= 3 else 1)" *> $null
                if ($LASTEXITCODE -eq 0) {
                    return [PSCustomObject]@{ Exe = "python"; PrefixArgs = @() }
                }
            } catch {
                # Ignore stub or broken python executable
            }
        }
        if (Get-Command py -ErrorAction SilentlyContinue) {
            try {
                & py -3 -c "import sys; raise SystemExit(0 if sys.version_info[0] >= 3 else 1)" *> $null
                if ($LASTEXITCODE -eq 0) {
                    return [PSCustomObject]@{ Exe = "py"; PrefixArgs = @("-3") }
                }
            } catch {
                # Ignore failed py launcher invocation
            }
        }
    } finally {
        $ErrorActionPreference = $prevPref
    }
    return $null
}

function Format-GbDisplay {
    param($Value)
    if ($null -eq $Value -or "$Value" -eq "" -or "$Value" -eq "unknown" -or "$Value" -eq "None" -or "$Value" -eq "null") {
        return "unknown"
    }
    return "$([math]::Round([double]$Value, 1).ToString('0.0', $InvariantCulture)) GB"
}

$SelectedModel = ""
$SelectedFamily = if ($Family) { $Family } else { "auto" }
$SelectedNumCtx = 16384
$SelectedKvCacheType = "q8_0"
$SelectedFlashAttention = "1"
$TotalMemGb = $null
$EffectiveHeadroomGb = $HeadroomGb
$ModelBudgetGb = $null

$PythonInfo = Find-Python3
$SelectionUsed = $false

if ($PythonInfo -and (Test-Path $SelectorScript)) {
    $selectorArgs = @($PythonInfo.PrefixArgs) + @(
        $SelectorScript,
        "--format", "json",
        "--write-config",
        "--headroom-gb", $HeadroomGb.ToString($InvariantCulture)
    )
    if ($Family) {
        $selectorArgs += @("--family", $Family)
    }
    if ($ProbeInstalled) {
        $selectorArgs += @("--probe-installed")
    }
    if ($Model) {
        $selectorArgs += @("--model", $Model)
    }

    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $jsonOutput = & $PythonInfo.Exe @selectorArgs 2>$null
        $selectorExit = $LASTEXITCODE
        if ($jsonOutput) {
            $parsed = ($jsonOutput -join "`n") | ConvertFrom-Json
            if ($parsed -and ($parsed.supported -eq $false -or $selectorExit -eq 2)) {
                $reasonMsg = if ($parsed.reason) { [string]$parsed.reason } else { "Insufficient system memory (<6 GB): please use a machine with at least 8 GB RAM." }
                [Console]::Error.WriteLine("Error: $reasonMsg")
                exit 1
            }
            if ($selectorExit -eq 0 -and $parsed -and $parsed.model) {
                $SelectedModel = [string]$parsed.model
                if ($parsed.family) {
                    $SelectedFamily = [string]$parsed.family
                }
                if ($parsed.num_ctx) {
                    $SelectedNumCtx = [int]$parsed.num_ctx
                }
                if ($parsed.kv_cache_type) {
                    $SelectedKvCacheType = [string]$parsed.kv_cache_type
                }
                if ($null -ne $parsed.flash_attention) {
                    $SelectedFlashAttention = if ($parsed.flash_attention -eq $false -or "$($parsed.flash_attention)" -eq "0") { "0" } else { "1" }
                }
                $TotalMemGb = $parsed.total_memory_gb
                if ($null -ne $parsed.os_headroom_gb) {
                    $EffectiveHeadroomGb = [double]$parsed.os_headroom_gb
                }
                $ModelBudgetGb = $parsed.model_budget_gb
                $SelectionUsed = $true
            }
        }
    } catch {
        $SelectionUsed = $false
    } finally {
        $ErrorActionPreference = $prevPref
    }
}

if (-not $SelectionUsed) {
    try {
        $cs = Get-CimInstance -ClassName Win32_ComputerSystem -ErrorAction Stop
        if ($cs -and $cs.TotalPhysicalMemory -gt 0) {
            $TotalMemGb = [math]::Round(($cs.TotalPhysicalMemory / 1GB), 1)
        }
    } catch {
        $TotalMemGb = $null
    }

    if ($null -ne $TotalMemGb) {
        $ModelBudgetGb = [math]::Round([math]::Max(0.0, ($TotalMemGb - $HeadroomGb)), 1)
    } else {
        $ModelBudgetGb = $null
    }

    if ($Model) {
        $SelectedModel = $Model
        $SelectedNumCtx = 16384
    } else {
        [Console]::Error.WriteLine("Error: Python 3 and src\swainiti\local_model_selector.py are required for automatic hardware-aware local model selection.")
        [Console]::Error.WriteLine("Install Python 3 / run 'uv sync --locked', or pass an explicit Ollama model tag via '-Model <model>:<tag>'.")
        exit 1
    }

    $SelectedKvCacheType = "q8_0"
    $SelectedFlashAttention = "1"
    $EffectiveHeadroomGb = $HeadroomGb

    $configPath = if ($env:SWAINITI_LOCAL_MODEL_CONFIG) { $env:SWAINITI_LOCAL_MODEL_CONFIG } else { Join-Path $HOME ".swainiti\local_model.env" }
    if (-not [System.IO.Path]::IsPathRooted($configPath)) {
        $configPath = Join-Path $PWD.Path $configPath
    }
    $configDir = Split-Path -Parent $configPath
    if ($configDir -and -not (Test-Path $configDir)) {
        New-Item -ItemType Directory -Path $configDir -Force | Out-Null
    }
    $configLines = @(
        "OLLAMA_MODEL=$SelectedModel"
        "SWAINITI_LOCAL_MODEL_FAMILY=$SelectedFamily"
        "OLLAMA_NUM_CTX=$SelectedNumCtx"
        "OLLAMA_KV_CACHE_TYPE=$SelectedKvCacheType"
        "OLLAMA_FLASH_ATTENTION=$SelectedFlashAttention"
    )
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($configPath, (($configLines -join "`n") + "`n"), $utf8NoBom)
}

$env:OLLAMA_FLASH_ATTENTION = $SelectedFlashAttention
$env:OLLAMA_KV_CACHE_TYPE = $SelectedKvCacheType
$env:OLLAMA_CONTEXT_LENGTH = "$SelectedNumCtx"

$PrevUserFlashAttention = [Environment]::GetEnvironmentVariable("OLLAMA_FLASH_ATTENTION", "User")
$PrevUserKvCacheType = [Environment]::GetEnvironmentVariable("OLLAMA_KV_CACHE_TYPE", "User")
$UserOllamaEnvChanged = (
    ($PrevUserFlashAttention -ne $SelectedFlashAttention) -or
    ($PrevUserKvCacheType -ne $SelectedKvCacheType)
)
[Environment]::SetEnvironmentVariable("OLLAMA_FLASH_ATTENTION", $SelectedFlashAttention, "User")
[Environment]::SetEnvironmentVariable("OLLAMA_KV_CACHE_TYPE", $SelectedKvCacheType, "User")

Write-Host "Detected system memory : $(Format-GbDisplay $TotalMemGb)"
Write-Host "Reserved OS headroom   : $(Format-GbDisplay $EffectiveHeadroomGb)"
Write-Host "Available model budget : $(Format-GbDisplay $ModelBudgetGb)"
Write-Host "Model family           : $SelectedFamily"
Write-Host "Selected local model   : $SelectedModel"
Write-Host "Ollama tuning          : KV_CACHE_TYPE=$SelectedKvCacheType, FLASH_ATTENTION=$SelectedFlashAttention, CONTEXT_LENGTH=$SelectedNumCtx"
Write-Host "Persisted Windows User Ollama tuning: OLLAMA_FLASH_ATTENTION=$SelectedFlashAttention, OLLAMA_KV_CACHE_TYPE=$SelectedKvCacheType"
Write-Host "Swainiti CI Ollama version : $OllamaVersion"

$OllamaExe = Resolve-OllamaCommand
if ($OllamaExe) {
    $LocalOllamaVersion = Get-OllamaCliVersion -Executable $OllamaExe
    if (-not $LocalOllamaVersion) {
        [Console]::Error.WriteLine("Error: An Ollama executable was found but could not run '--version'.")
        [Console]::Error.WriteLine("No replacement was installed. Update or repair Ollama manually from https://ollama.com/download.")
        exit 1
    }
    Write-Host "Local Ollama version  : $LocalOllamaVersion"
    Write-Host "Keeping the existing local Ollama installation; setup does not update Ollama."
} else {
    $RunningOllamaVersion = Get-RunningOllamaVersion
    if ($RunningOllamaVersion) {
        Write-Host "Local Ollama version  : $RunningOllamaVersion (running service)"
        [Console]::Error.WriteLine("A running Ollama service was found, but its CLI was not found; no installation was attempted.")
        [Console]::Error.WriteLine("Add the existing Ollama CLI to PATH, then rerun this script.")
        exit 1
    }

    $architecture = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString()
    $asset = if ($architecture -eq "Arm64") { "ollama-windows-arm64.zip" } else { "ollama-windows-amd64.zip" }
    $installDir = Join-Path $env:LOCALAPPDATA "Programs\Ollama"
    $archive = Join-Path $env:TEMP $asset
    New-Item -ItemType Directory -Path $installDir -Force | Out-Null
    $downloadUrl = "https://github.com/ollama/ollama/releases/download/v$OllamaVersion/$asset"
    Write-Host "No usable local Ollama was found. Installing the CI-pinned Ollama $OllamaVersion..."
    & curl.exe -fsSL -L -o $archive $downloadUrl
    if ($LASTEXITCODE -ne 0) {
        [Console]::Error.WriteLine("Failed to download Ollama $OllamaVersion (exit code $LASTEXITCODE).")
        exit $LASTEXITCODE
    }
    Expand-Archive -Path $archive -DestinationPath $installDir -Force
    Remove-Item $archive -Force
    $env:PATH = "$installDir;$env:PATH"
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if (-not (($userPath -split ';') -contains $installDir)) {
        $newUserPath = if ($userPath) { "$userPath;$installDir" } else { $installDir }
        [Environment]::SetEnvironmentVariable("Path", $newUserPath, "User")
    }
    $OllamaExe = Resolve-OllamaCommand
    if (-not $OllamaExe) {
        [Console]::Error.WriteLine("Ollama $OllamaVersion was extracted, but ollama.exe was not found under $installDir.")
        exit 1
    }
    $LocalOllamaVersion = Get-OllamaCliVersion -Executable $OllamaExe
    if (-not $LocalOllamaVersion) {
        [Console]::Error.WriteLine("Installed Ollama could not run '--version'.")
        exit 1
    }
    Write-Host "Local Ollama version  : $LocalOllamaVersion"
}

if (Test-OllamaReady) {
    Write-Host "Ollama service is already running."
    if ($UserOllamaEnvChanged) {
        [Console]::Error.WriteLine("Warning: Ollama is already running, and Windows User environment variables (OLLAMA_FLASH_ATTENTION=$SelectedFlashAttention, OLLAMA_KV_CACHE_TYPE=$SelectedKvCacheType) were missing or updated.")
        [Console]::Error.WriteLine("Restart the Ollama tray app (Quit Ollama from the system tray and reopen it) or restart the Ollama service for the new tuning to take effect.")
    } else {
        Write-Host "Windows User Ollama tuning already matched the configured settings."
    }
} else {
    Write-Host "Starting Ollama service..."
    Start-Process -FilePath $OllamaExe -ArgumentList "serve" -WindowStyle Hidden

    Write-Host "Waiting for Ollama service to start..."
    $Ready = $false
    for ($i = 0; $i -lt 30; $i++) {
        if (Test-OllamaReady) {
            Write-Host "Ollama service is ready."
            $Ready = $true
            break
        }
        Start-Sleep -Seconds 1
    }

    if (-not $Ready) {
        [Console]::Error.WriteLine("Error: Timed out waiting for Ollama service at $OllamaUrl")
        [Console]::Error.WriteLine("Start Ollama manually with 'ollama serve' and re-run this script.")
        exit 1
    }
}

Write-Host "Pulling local model ($SelectedModel)..."
& $OllamaExe pull $SelectedModel
if ($LASTEXITCODE -ne 0) {
    [Console]::Error.WriteLine("Failed to pull model '$SelectedModel' (exit code $LASTEXITCODE).")
    exit $LASTEXITCODE
}

Write-Host "=== Local LLM Setup Complete ==="
