<#
.SYNOPSIS
Launch containerized Swainiti in hardened Host-Bridge mode (opt-in host toolchains).

Executes allowlisted host toolchains over a per-session authenticated loopback
bridge (read-only secret token mount, subcommand validation, isolated workspace
tool caches, Gradle --no-daemon, npm --ignore-scripts).

For zero host execution, use swainiti-docker-devcontainer.ps1 instead.

.EXAMPLE
.\local\scripts\swainiti-docker-host.ps1 -Workspace (Get-Location).Path
#>
param(
    [string]$Workspace = (Get-Location).Path,
    [string]$Image = "",
    [switch]$Build,
    [switch]$ComposeOllama,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$SwainitiArgs = @()
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir = Split-Path -Parent (Split-Path -Parent $ScriptDir)

if (-not $Image) {
    $Image = if ($env:SWAINITI_IMAGE) { $env:SWAINITI_IMAGE } else { "ghcr.io/gsswain/swainiti:latest" }
}

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    throw "docker CLI not found. Install Docker Desktop first."
}

$PyCmd = Get-Command python -ErrorAction SilentlyContinue
if (-not $PyCmd) { $PyCmd = Get-Command python3 -ErrorAction SilentlyContinue }
if (-not $PyCmd) { throw "python is required on the host to run the host tool bridge." }

$ResolvedWorkspace = (Resolve-Path $Workspace).Path

if ($Build) {
    $Image = "swainiti:local"
    Write-Host "Building local Swainiti container image ($Image)..."
    docker build -t $Image $RootDir
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$TempDir = Join-Path ([System.IO.Path]::GetTempPath()) ("swainiti-docker-host-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $TempDir -Force | Out-Null
$BridgeProc = $null

try {
    $BridgeScript = Join-Path $RootDir "src\swainiti\host_exec_bridge.py"
    if (-not (Test-Path $BridgeScript)) {
        $BridgeScript = Join-Path $TempDir "host_exec_bridge.py"
        docker run --rm --entrypoint cat $Image /app/src/swainiti/host_exec_bridge.py | Out-File -FilePath $BridgeScript -Encoding utf8
    }

    $ReadyFile = Join-Path $TempDir "bridge.json"
    $TokenFile = Join-Path $TempDir "bridge.token"
    $BridgeProc = Start-Process -FilePath $PyCmd.Source -ArgumentList @(
        $BridgeScript,
        "--workspace", $ResolvedWorkspace,
        "--host", "127.0.0.1",
        "--port", "0",
        "--ready-file", $ReadyFile,
        "--token-file", $TokenFile
    ) -PassThru -NoNewWindow

    for ($i = 0; $i -lt 50; $i++) {
        if ((Test-Path $ReadyFile) -and (Test-Path $TokenFile) -and ((Get-Item $ReadyFile).Length -gt 0)) {
            break
        }
        Start-Sleep -Milliseconds 100
    }
    if (-not (Test-Path $ReadyFile) -or -not (Test-Path $TokenFile)) {
        throw "Host execution bridge failed to start."
    }

    $BridgeInfo = Get-Content $ReadyFile -Raw | ConvertFrom-Json
    $BridgeUrl = "http://host.docker.internal:$($BridgeInfo.port)"

    if ($ComposeOllama) {
        $env:SWAINITI_WORKSPACE = $ResolvedWorkspace
        $env:SWAINITI_IMAGE = $Image
        $env:SWAINITI_EXEC_MODE = "host-bridge"
        $env:SWAINITI_HOST_EXEC_URL = $BridgeUrl
        $env:SWAINITI_HOST_EXEC_TOKEN = (Get-Content $TokenFile -Raw).Trim()
        & docker compose -f (Join-Path $RootDir "docker-compose.yml") run --rm swainiti @SwainitiArgs
        exit $LASTEXITCODE
    }

    $EffectiveOllamaUrl = if ($env:OLLAMA_API_URL) {
        $env:OLLAMA_API_URL -replace "localhost", "host.docker.internal" -replace "127\.0\.0\.1", "host.docker.internal"
    } else {
        "http://host.docker.internal:11434"
    }

    $DockerArgs = @(
        "run", "--rm",
        "--add-host=host.docker.internal:host-gateway",
        "-v", "${ResolvedWorkspace}:/workspace",
        "-v", "swainiti_config:/home/swainiti/.swainiti",
        "-v", "${TokenFile}:/run/secrets/swainiti_exec_token:ro",
        "-w", "/workspace",
        "-e", "OLLAMA_API_URL=$EffectiveOllamaUrl",
        "-e", "SWAINITI_CONTAINER_WORKSPACE=/workspace",
        "-e", "SWAINITI_EXEC_MODE=host-bridge",
        "-e", "SWAINITI_HOST_EXEC_URL=$BridgeUrl",
        "-e", "SWAINITI_HOST_EXEC_TOKEN_FILE=/run/secrets/swainiti_exec_token"
    )

    if (-not [Console]::IsInputRedirected -and -not [Console]::IsOutputRedirected) {
        $DockerArgs += "-it"
    } else {
        $DockerArgs += "-i"
    }

    if ($EffectiveOllamaUrl -like "*host.docker.internal*") {
        $HostMemGb = $env:SWAINITI_HOST_MEMORY_GB
        if (-not $HostMemGb) {
            try {
                $totalBytes = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
                if ($totalBytes -gt 0) {
                    $HostMemGb = [math]::Round($totalBytes / 1GB, 2).ToString([System.Globalization.CultureInfo]::InvariantCulture)
                }
            } catch {}
        }
        if ($HostMemGb) {
            $DockerArgs += @("-e", "SWAINITI_HOST_MEMORY_GB=$HostMemGb")
        }
    }

    foreach ($varName in @(
        "OLLAMA_MODEL", "OLLAMA_NUM_CTX", "OLLAMA_THINK",
        "OLLAMA_TIMEOUT_SECONDS", "OLLAMA_TIMEOUT_NO_THINK", "SWAINITI_QA_TEST_TIMEOUT_SECONDS",
        "SWAINITI_LOCAL_MODEL_FAMILY", "SWAINITI_PROBE_INSTALLED_MODELS",
        "GEMINI_API_KEY", "CLAUDE_API_KEY", "GOOGLE_SEARCH_API_KEY", "GOOGLE_SEARCH_CX"
    )) {
        $val = [Environment]::GetEnvironmentVariable($varName)
        if ($val) { $DockerArgs += @("-e", "${varName}=${val}") }
    }

    & docker @DockerArgs $Image @SwainitiArgs
    exit $LASTEXITCODE
}
finally {
    if ($BridgeProc -and -not $BridgeProc.HasExited) {
        Stop-Process -Id $BridgeProc.Id -Force -ErrorAction SilentlyContinue
    }
    Remove-Item -Path $TempDir -Recurse -Force -ErrorAction SilentlyContinue
}
