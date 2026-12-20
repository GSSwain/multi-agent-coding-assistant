<#
.SYNOPSIS
Launch containerized MACA in Dev Container mode (recommended — zero host execution).

Attaches to a running workspace Dev Container or spawns a locked-down ephemeral
stack-matched Dev Container, mediating allowlisted build/test commands over an
authenticated loopback bridge (read-only token file) with no /var/run/docker.sock
mounted into MACA.

.EXAMPLE
.\local\scripts\maca-docker-devcontainer.ps1 -Workspace (Get-Location).Path

.EXAMPLE
.\local\scripts\maca-docker-devcontainer.ps1 -Stack java -Workspace .\my-api -MacaArgs @("--model", "local", "Create a Spring Boot API")
#>
param(
    [string]$Workspace = (Get-Location).Path,
    [string]$Image = "",
    [switch]$Build,
    [switch]$ComposeOllama,
    [string]$DevContainer = "",
    [string]$DevContainerImage = "",
    [string]$DevContainerWorkdir = "/workspace",
    [string]$Stack = "auto",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$MacaArgs = @()
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir = Split-Path -Parent (Split-Path -Parent $ScriptDir)

if (-not $Image) {
    $Image = if ($env:MACA_IMAGE) { $env:MACA_IMAGE } else { "ghcr.io/gsswain/maca-ai:latest" }
}

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    throw "docker CLI not found. Install Docker Desktop first."
}

$PyCmd = Get-Command python -ErrorAction SilentlyContinue
if (-not $PyCmd) { $PyCmd = Get-Command python3 -ErrorAction SilentlyContinue }
if (-not $PyCmd) { throw "python is required on the host to run the Dev Container mediator bridge." }

$ResolvedWorkspace = (Resolve-Path $Workspace).Path

if ($Build) {
    $Image = "maca-ai:local"
    Write-Host "Building local MACA container image ($Image)..."
    docker build -t $Image $RootDir
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

function Resolve-DevContainerImage {
    param([string]$Ws, [string]$Preset, [string]$OverrideImage, [string[]]$ArgsList)
    if ($OverrideImage) { return $OverrideImage }
    $s = $Preset.ToLowerInvariant()
    if ($s -eq "auto") {
        $promptBlob = (($ArgsList -join " ").ToLowerInvariant())
        if ((Test-Path (Join-Path $Ws "build.gradle")) -or (Test-Path (Join-Path $Ws "build.gradle.kts"))) { $s = "java" }
        elseif (Test-Path (Join-Path $Ws "pom.xml")) { $s = "maven" }
        elseif (Test-Path (Join-Path $Ws "package.json")) { $s = "node" }
        elseif (Test-Path (Join-Path $Ws "go.mod")) { $s = "go" }
        elseif (Test-Path (Join-Path $Ws "Cargo.toml")) { $s = "rust" }
        elseif ((Test-Path (Join-Path $Ws "pyproject.toml")) -or (Test-Path (Join-Path $Ws "requirements.txt"))) { $s = "python" }
        elseif ($promptBlob -match "maven|pom\.xml") { $s = "maven" }
        elseif ($promptBlob -match "spring|gradle|java|kotlin") { $s = "java" }
        elseif ($promptBlob -match "typescript|node|express|npm|react") { $s = "node" }
        elseif ($promptBlob -match "golang|go\.mod") { $s = "go" }
        elseif ($promptBlob -match "rust|cargo") { $s = "rust" }
        else { $s = "python" }
    }
    switch ($s) {
        "java"   { return "gradle:jdk25" }
        "gradle" { return "gradle:jdk25" }
        "maven"  { return "maven:3-eclipse-temurin-25" }
        "node"   { return "node:22-bookworm-slim" }
        "ts"     { return "node:22-bookworm-slim" }
        "go"     { return "golang:1.24-bookworm" }
        "golang" { return "golang:1.24-bookworm" }
        "rust"   { return "rust:1-slim-bookworm" }
        "python" { return "python:3.12-slim-bookworm" }
        "base"   { return "mcr.microsoft.com/devcontainers/base:bookworm" }
        default  { throw "Unknown -Stack preset '$s' (use auto|java|maven|node|python|go|rust|base)." }
    }
}

$TempDir = Join-Path ([System.IO.Path]::GetTempPath()) ("maca-docker-dc-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $TempDir -Force | Out-Null
$BridgeProc = $null
$EphemeralDevContainer = ""

try {
    if (-not $DevContainer) {
        $Existing = (& docker ps --filter "label=devcontainer.local_folder=$ResolvedWorkspace" --format "{{.ID}}" 2>$null | Select-Object -First 1)
        if ($Existing) {
            $DevContainer = $Existing.Trim()
            Write-Host "Attached to running workspace Dev Container: $DevContainer"
        }
    }

    $CfgPath = ""
    if (Test-Path (Join-Path $ResolvedWorkspace ".devcontainer\devcontainer.json")) {
        $CfgPath = Join-Path $ResolvedWorkspace ".devcontainer\devcontainer.json"
    } elseif (Test-Path (Join-Path $ResolvedWorkspace ".devcontainer.json")) {
        $CfgPath = Join-Path $ResolvedWorkspace ".devcontainer.json"
    }

    if (-not $DevContainer -and $CfgPath -and (Get-Command devcontainer -ErrorAction SilentlyContinue)) {
        Write-Host "Starting project Dev Container via devcontainer CLI..."
        $DcOut = (& devcontainer up --workspace-folder $ResolvedWorkspace 2>$null | Select-Object -Last 1)
        if ($DcOut) {
            try {
                $DcParsed = $DcOut | ConvertFrom-Json
                if ($DcParsed.containerId) {
                    $DevContainer = [string]$DcParsed.containerId
                    if ($DcParsed.remoteWorkspaceFolder) {
                        $DevContainerWorkdir = [string]$DcParsed.remoteWorkspaceFolder
                    }
                    Write-Host "Started project Dev Container: $DevContainer ($DevContainerWorkdir)"
                }
            } catch {}
        }
    }

    if (-not $DevContainer) {
        $StaleIds = (& docker ps -q --filter "label=maca.ephemeral_workspace=$ResolvedWorkspace" 2>$null)
        foreach ($sid in $StaleIds) {
            if ($sid) { & docker rm -f $sid.Trim() 2>$null | Out-Null }
        }

        $DcImage = $DevContainerImage
        $DcMountDir = "/workspace"
        if (-not $DcImage -and $CfgPath) {
            $PyParse = @'
import json, os, re, sys
cfg = sys.argv[1]
raw = open(cfg, encoding="utf-8").read()
pat = re.compile(r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*.*?\*/', re.DOTALL)
cleaned = re.sub(r",\s*([}\]])", r"\1", pat.sub(lambda m: m.group(0) if m.group(0).startswith('"') else "", raw))
d = json.loads(cleaned)
b = d.get("build") if isinstance(d.get("build"), dict) else {}
img = str(d.get("image") or "").strip()
df = str(b.get("dockerfile") or d.get("dockerFile") or "").strip()
ctx = str(b.get("context") or d.get("context") or ".").strip()
ws = str(d.get("workspaceFolder") or "").strip()
base = os.path.dirname(os.path.abspath(cfg))
if df and not os.path.isabs(df): df = os.path.normpath(os.path.join(base, df))
if ctx and not os.path.isabs(ctx): ctx = os.path.normpath(os.path.join(base, ctx))
print(json.dumps({"image": img, "dockerfile": df, "context": ctx, "workspaceFolder": ws}))
'@
            try {
                $ParsedCfg = (& $PyCmd.Source -c $PyParse $CfgPath 2>$null) | ConvertFrom-Json
                if ($ParsedCfg.image) {
                    $DcImage = [string]$ParsedCfg.image
                    Write-Host "Using image from project devcontainer.json: $DcImage"
                } elseif ($ParsedCfg.dockerfile -and (Test-Path $ParsedCfg.dockerfile)) {
                    $DcImage = "maca-project-dev:" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8)
                    Write-Host "Building project devcontainer Dockerfile ($($ParsedCfg.dockerfile) -> $DcImage)..."
                    & docker build -f $ParsedCfg.dockerfile -t $DcImage $ParsedCfg.context
                    if ($LASTEXITCODE -ne 0) { throw "Failed to build project devcontainer Dockerfile." }
                }
                if ($ParsedCfg.workspaceFolder) { $DcMountDir = [string]$ParsedCfg.workspaceFolder }
            } catch {}
        }

        if (-not $DcImage) {
            $DcImage = Resolve-DevContainerImage -Ws $ResolvedWorkspace -Preset $Stack -OverrideImage $DevContainerImage -ArgsList $MacaArgs
        }

        $DcName = "maca-dev-" + [System.Guid]::NewGuid().ToString("N").Substring(0, 10)
        Write-Host "Starting isolated ephemeral Dev Container ($DcImage)..."
        & docker run -d --rm `
            --name $DcName `
            --label "maca.ephemeral_workspace=$ResolvedWorkspace" `
            --cap-drop=ALL `
            --security-opt=no-new-privileges:true `
            --pids-limit=512 `
            -v "${ResolvedWorkspace}:${DcMountDir}" `
            -v "maca_gradle_cache:/cache/gradle" `
            -v "maca_m2_cache:/cache/m2" `
            -v "maca_npm_cache:/cache/npm" `
            -e "GRADLE_USER_HOME=/cache/gradle" `
            -e "npm_config_cache=/cache/npm" `
            -w $DcMountDir `
            --entrypoint /bin/sh `
            $DcImage -c "trap 'exit 0' TERM INT; while true; do sleep 60; done" | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "Failed to start ephemeral Dev Container." }
        $EphemeralDevContainer = $DcName
        $DevContainer = $DcName
        $DevContainerWorkdir = $DcMountDir
    }

    $BridgeScript = Join-Path $RootDir "src\maca\host_exec_bridge.py"
    if (-not (Test-Path $BridgeScript)) {
        $BridgeScript = Join-Path $TempDir "host_exec_bridge.py"
        docker run --rm --entrypoint cat $Image /app/src/maca/host_exec_bridge.py | Out-File -FilePath $BridgeScript -Encoding utf8
    }

    $ReadyFile = Join-Path $TempDir "bridge.json"
    $TokenFile = Join-Path $TempDir "bridge.token"
    $BridgeProc = Start-Process -FilePath $PyCmd.Source -ArgumentList @(
        $BridgeScript,
        "--workspace", $ResolvedWorkspace,
        "--host", "127.0.0.1",
        "--port", "0",
        "--target-container", $DevContainer,
        "--target-workdir", $DevContainerWorkdir,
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
        throw "Dev Container mediator bridge failed to start."
    }

    $BridgeInfo = Get-Content $ReadyFile -Raw | ConvertFrom-Json
    $BridgeUrl = "http://host.docker.internal:$($BridgeInfo.port)"

    if ($ComposeOllama) {
        $env:MACA_WORKSPACE = $ResolvedWorkspace
        $env:MACA_IMAGE = $Image
        $env:MACA_EXEC_MODE = "host-bridge"
        $env:MACA_HOST_EXEC_URL = $BridgeUrl
        $env:MACA_HOST_EXEC_TOKEN = (Get-Content $TokenFile -Raw).Trim()
        & docker compose -f (Join-Path $RootDir "docker-compose.yml") run --rm maca @MacaArgs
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
        "-v", "maca_config:/home/maca/.maca",
        "-v", "${TokenFile}:/run/secrets/maca_exec_token:ro",
        "-w", "/workspace",
        "-e", "OLLAMA_API_URL=$EffectiveOllamaUrl",
        "-e", "MACA_CONTAINER_WORKSPACE=/workspace",
        "-e", "MACA_EXEC_MODE=host-bridge",
        "-e", "MACA_HOST_EXEC_URL=$BridgeUrl",
        "-e", "MACA_HOST_EXEC_TOKEN_FILE=/run/secrets/maca_exec_token"
    )

    if (-not [Console]::IsInputRedirected -and -not [Console]::IsOutputRedirected) {
        $DockerArgs += "-it"
    } else {
        $DockerArgs += "-i"
    }

    if ($EffectiveOllamaUrl -like "*host.docker.internal*") {
        $HostMemGb = $env:MACA_HOST_MEMORY_GB
        if (-not $HostMemGb) {
            try {
                $totalBytes = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
                if ($totalBytes -gt 0) {
                    $HostMemGb = [math]::Round($totalBytes / 1GB, 2).ToString([System.Globalization.CultureInfo]::InvariantCulture)
                }
            } catch {}
        }
        if ($HostMemGb) {
            $DockerArgs += @("-e", "MACA_HOST_MEMORY_GB=$HostMemGb")
        }
    }

    foreach ($varName in @(
        "OLLAMA_MODEL", "OLLAMA_NUM_CTX", "OLLAMA_THINK",
        "OLLAMA_TIMEOUT_SECONDS", "OLLAMA_TIMEOUT_NO_THINK", "MACA_QA_TEST_TIMEOUT_SECONDS",
        "MACA_LOCAL_MODEL_FAMILY", "MACA_PROBE_INSTALLED_MODELS",
        "GEMINI_API_KEY", "CLAUDE_API_KEY", "GOOGLE_SEARCH_API_KEY", "GOOGLE_SEARCH_CX"
    )) {
        $val = [Environment]::GetEnvironmentVariable($varName)
        if ($val) { $DockerArgs += @("-e", "${varName}=${val}") }
    }

    & docker @DockerArgs $Image @MacaArgs
    exit $LASTEXITCODE
}
finally {
    if ($BridgeProc -and -not $BridgeProc.HasExited) {
        Stop-Process -Id $BridgeProc.Id -Force -ErrorAction SilentlyContinue
    }
    if ($EphemeralDevContainer) {
        & docker rm -f $EphemeralDevContainer 2>$null | Out-Null
    }
    Remove-Item -Path $TempDir -Recurse -Force -ErrorAction SilentlyContinue
}
