#!/usr/bin/env bash
# Launch containerized MACA in Dev Container mode (recommended — zero host execution).
#
# - Maps --workspace (default: current directory) to /workspace.
# - Attaches to a running Dev Container for the workspace (or starts .devcontainer/devcontainer.json
#   when the `devcontainer` CLI is installed), or spins up a locked-down ephemeral Dev Container
#   (--cap-drop=ALL, no-new-privileges, --pids-limit=512, isolated named tool caches).
# - Mediates allowlisted build/test tool calls into the Dev Container via a per-session
#   authenticated loopback bridge (mounted read-only token file) so MACA never receives
#   /var/run/docker.sock and no LLM-generated code executes on your host.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

IMAGE="${MACA_IMAGE:-ghcr.io/gsswain/maca-ai:latest}"
WORKSPACE="$(pwd)"
USE_COMPOSE_OLLAMA=0
BUILD_LOCAL=0
DEVCONTAINER_CONTAINER="${MACA_DEVCONTAINER_CONTAINER:-}"
DEVCONTAINER_WORKDIR="${MACA_DEVCONTAINER_WORKDIR:-/workspace}"
DEVCONTAINER_IMAGE="${MACA_DEVCONTAINER_IMAGE:-}"
STACK_PRESET="${MACA_DEVCONTAINER_STACK:-auto}"
MACA_ARGS=()

usage() {
  cat <<'EOF'
Usage: maca-docker-devcontainer.sh [options] [--] [maca-cli-args...]

Runs containerized MACA with all build/test commands isolated inside a Dev Container
(zero host code execution, no /var/run/docker.sock mounted into MACA).

Options:
  --workspace <dir>             Host project directory mapped to /workspace (default: current dir)
  --image <ref>                 MACA Docker image (default: ghcr.io/gsswain/maca-ai:latest)
  --build                       Build the local Dockerfile into maca-ai:local before running
  --compose-ollama              Start companion Ollama container via docker-compose.yml
  --devcontainer <container>    Attach to an existing running Dev Container by name or ID
  --devcontainer-image <ref>    Override the ephemeral Dev Container toolchain image
  --devcontainer-workdir <dir>  Workspace mount path inside the Dev Container (default: /workspace)
  --stack <preset>              Toolchain preset for ephemeral Dev Container:
                                auto | java | maven | node | python | go | rust | base (default: auto)
  -h, --help                    Show this launcher help (use `-- --help` for `maca --help`)

Examples:
  ./local/scripts/maca-docker-devcontainer.sh --workspace "$(pwd)"
  ./local/scripts/maca-docker-devcontainer.sh --stack java --workspace ./my-api -- --model local "Create a Spring Boot API"
  ./local/scripts/maca-docker-devcontainer.sh --devcontainer my-app-dev --workspace ./my-app
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --workspace)
      WORKSPACE="${2:?--workspace requires a directory path}"
      shift 2
      ;;
    --image)
      IMAGE="${2:?--image requires an image reference}"
      shift 2
      ;;
    --build)
      BUILD_LOCAL=1
      IMAGE="maca-ai:local"
      shift
      ;;
    --compose-ollama)
      USE_COMPOSE_OLLAMA=1
      shift
      ;;
    --devcontainer)
      DEVCONTAINER_CONTAINER="${2:?--devcontainer requires a container name or ID}"
      shift 2
      ;;
    --devcontainer-image)
      DEVCONTAINER_IMAGE="${2:?--devcontainer-image requires an image reference}"
      shift 2
      ;;
    --devcontainer-workdir)
      DEVCONTAINER_WORKDIR="${2:?--devcontainer-workdir requires a path}"
      shift 2
      ;;
    --stack)
      STACK_PRESET="${2:?--stack requires a preset name}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      MACA_ARGS+=("$@")
      break
      ;;
    *)
      MACA_ARGS+=("$1")
      shift
      ;;
  esac
done

if ! command -v docker >/dev/null 2>&1; then
  echo "Error: docker CLI not found. Install Docker Desktop or Docker Engine first." >&2
  exit 1
fi

PYTHON_BIN="$(command -v python3 || command -v python || true)"
if [[ -z "$PYTHON_BIN" ]]; then
  echo "Error: python3 is required on the host to run the Dev Container mediator bridge." >&2
  exit 1
fi

WORKSPACE="$(cd "$WORKSPACE" && pwd)"

if [[ "$BUILD_LOCAL" -eq 1 ]]; then
  echo "Building local MACA container image ($IMAGE)..."
  docker build -t "$IMAGE" "$ROOT_DIR"
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/maca-docker-dc.XXXXXX")"
chmod 700 "$TMP_DIR"
BRIDGE_PID=""
EPHEMERAL_DEVCONTAINER=""

cleanup() {
  if [[ -n "$BRIDGE_PID" ]]; then
    kill "$BRIDGE_PID" >/dev/null 2>&1 || true
    wait "$BRIDGE_PID" >/dev/null 2>&1 || true
  fi
  if [[ -n "$EPHEMERAL_DEVCONTAINER" ]]; then
    docker rm -f "$EPHEMERAL_DEVCONTAINER" >/dev/null 2>&1 || true
  fi
  rm -rf "$TMP_DIR" >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

detect_host_memory_gb() {
  if [[ -n "${MACA_HOST_MEMORY_GB:-}" ]]; then
    printf '%s\n' "$MACA_HOST_MEMORY_GB"
    return
  fi
  if [[ "$(uname -s)" == "Darwin" ]]; then
    local bytes
    bytes="$(sysctl -n hw.memsize 2>/dev/null || true)"
    if [[ "$bytes" =~ ^[0-9]+$ && "$bytes" -gt 0 ]]; then
      awk "BEGIN { printf \"%.2f\n\", $bytes / 1073741824 }"
      return
    fi
  elif [[ -r /proc/meminfo ]]; then
    local kb
    kb="$(awk '/^MemTotal:/ { print $2; exit }' /proc/meminfo 2>/dev/null || true)"
    if [[ "$kb" =~ ^[0-9]+$ && "$kb" -gt 0 ]]; then
      awk "BEGIN { printf \"%.2f\n\", $kb / 1048576 }"
      return
    fi
  fi
}

detect_bridge_bind_host() {
  if [[ "$(uname -s)" == "Linux" ]]; then
    local gw
    gw="$(docker network inspect bridge --format '{{(index .IPAM.Config 0).Gateway}}' 2>/dev/null || true)"
    if [[ -n "$gw" ]]; then
      printf '%s\n' "$gw"
      return
    fi
    printf '172.17.0.1\n'
    return
  fi
  printf '127.0.0.1\n'
}

resolve_devcontainer_image() {
  if [[ -n "$DEVCONTAINER_IMAGE" ]]; then
    printf '%s\n' "$DEVCONTAINER_IMAGE"
    return
  fi

  local stack="$STACK_PRESET"
  if [[ "$stack" == "auto" ]]; then
    local prompt_blob=""
    if [[ ${#MACA_ARGS[@]} -gt 0 ]]; then
      prompt_blob="$(printf '%s ' "${MACA_ARGS[@]}" | tr '[:upper:]' '[:lower:]')"
    fi
    if [[ -f "$WORKSPACE/build.gradle" || -f "$WORKSPACE/build.gradle.kts" ]]; then
      stack="java"
    elif [[ -f "$WORKSPACE/pom.xml" ]]; then
      stack="maven"
    elif [[ -f "$WORKSPACE/package.json" ]]; then
      stack="node"
    elif [[ -f "$WORKSPACE/go.mod" ]]; then
      stack="go"
    elif [[ -f "$WORKSPACE/Cargo.toml" ]]; then
      stack="rust"
    elif [[ -f "$WORKSPACE/pyproject.toml" || -f "$WORKSPACE/requirements.txt" ]]; then
      stack="python"
    elif [[ "$prompt_blob" == *"maven"* || "$prompt_blob" == *"pom.xml"* ]]; then
      stack="maven"
    elif [[ "$prompt_blob" == *"spring"* || "$prompt_blob" == *"gradle"* || "$prompt_blob" == *"java"* || "$prompt_blob" == *"kotlin"* ]]; then
      stack="java"
    elif [[ "$prompt_blob" == *"typescript"* || "$prompt_blob" == *"node"* || "$prompt_blob" == *"express"* || "$prompt_blob" == *"npm"* || "$prompt_blob" == *"react"* ]]; then
      stack="node"
    elif [[ "$prompt_blob" == *"golang"* || "$prompt_blob" == *"go.mod"* ]]; then
      stack="go"
    elif [[ "$prompt_blob" == *"rust"* || "$prompt_blob" == *"cargo"* ]]; then
      stack="rust"
    else
      stack="python"
    fi
  fi

  case "$stack" in
    java|gradle) printf 'gradle:jdk25\n' ;;
    maven)       printf 'maven:3-eclipse-temurin-25\n' ;;
    node|ts)     printf 'node:22-bookworm-slim\n' ;;
    go|golang)   printf 'golang:1.24-bookworm\n' ;;
    rust)        printf 'rust:1-slim-bookworm\n' ;;
    python)      printf 'python:3.12-slim-bookworm\n' ;;
    base)        printf 'mcr.microsoft.com/devcontainers/base:bookworm\n' ;;
    *)
      echo "Error: unknown --stack preset '$stack' (use auto|java|maven|node|python|go|rust|base)." >&2
      exit 2
      ;;
  esac
}

resolve_project_devcontainer_config() {
  # Inspect an existing .devcontainer/devcontainer.json or .devcontainer.json (JSONC-safe)
  # and emit: image<TAB>dockerfile<TAB>context<TAB>workspaceFolder
  local cfg=""
  if [[ -f "$WORKSPACE/.devcontainer/devcontainer.json" ]]; then
    cfg="$WORKSPACE/.devcontainer/devcontainer.json"
  elif [[ -f "$WORKSPACE/.devcontainer.json" ]]; then
    cfg="$WORKSPACE/.devcontainer.json"
  else
    return 1
  fi

  "$PYTHON_BIN" - "$cfg" <<'PY'
import json, os, re, sys

cfg_path = sys.argv[1]
raw = open(cfg_path, encoding="utf-8").read()
# Strip JSONC comments while preserving strings (e.g., URLs containing //).
pattern = re.compile(r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*.*?\*/', re.DOTALL)
cleaned = pattern.sub(lambda m: m.group(0) if m.group(0).startswith('"') else "", raw)
cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)
try:
    data = json.loads(cleaned)
except Exception:
    sys.exit(1)
if not isinstance(data, dict):
    sys.exit(1)

image = str(data.get("image") or "").strip()
build = data.get("build") if isinstance(data.get("build"), dict) else {}
dockerfile = str(build.get("dockerfile") or data.get("dockerFile") or "").strip()
context = str(build.get("context") or data.get("context") or ".").strip()
ws_folder = str(data.get("workspaceFolder") or "").strip()
cfg_dir = os.path.dirname(os.path.abspath(cfg_path))
if dockerfile and not os.path.isabs(dockerfile):
    dockerfile = os.path.normpath(os.path.join(cfg_dir, dockerfile))
if context and not os.path.isabs(context):
    context = os.path.normpath(os.path.join(cfg_dir, context))
print(f"{image}\t{dockerfile}\t{context}\t{ws_folder}")
PY
}

ensure_devcontainer() {
  if [[ -n "$DEVCONTAINER_CONTAINER" ]]; then
    echo "Using existing Dev Container: $DEVCONTAINER_CONTAINER"
    return
  fi

  # 1. Reuse an already-running Dev Container matching this workspace folder.
  local existing
  existing="$(docker ps --filter "label=devcontainer.local_folder=${WORKSPACE}" --format '{{.ID}}' | head -n 1 || true)"
  if [[ -n "$existing" ]]; then
    DEVCONTAINER_CONTAINER="$existing"
    echo "Attached to running workspace Dev Container: $DEVCONTAINER_CONTAINER"
    return
  fi

  # 2. If the project already defines a Dev Container and `devcontainer` CLI is installed,
  #    start it natively (full devcontainer features, Compose, and postCreateCommand support).
  if [[ -f "$WORKSPACE/.devcontainer/devcontainer.json" || -f "$WORKSPACE/.devcontainer.json" ]] && command -v devcontainer >/dev/null 2>&1; then
    echo "Starting project Dev Container via devcontainer CLI..."
    local dc_json dc_id dc_wd
    dc_json="$(devcontainer up --workspace-folder "$WORKSPACE" 2>/dev/null | tail -n 1 || true)"
    dc_id="$("$PYTHON_BIN" -c 'import json,sys; d=json.loads(sys.argv[1]); print(d.get("containerId",""))' "$dc_json" 2>/dev/null || true)"
    dc_wd="$("$PYTHON_BIN" -c 'import json,sys; d=json.loads(sys.argv[1]); print(d.get("remoteWorkspaceFolder",""))' "$dc_json" 2>/dev/null || true)"
    if [[ -n "$dc_id" ]]; then
      DEVCONTAINER_CONTAINER="$dc_id"
      [[ -n "$dc_wd" ]] && DEVCONTAINER_WORKDIR="$dc_wd"
      echo "Started project Dev Container: $DEVCONTAINER_CONTAINER ($DEVCONTAINER_WORKDIR)"
      return
    fi
  fi

  local stale_id
  for stale_id in $(docker ps -q --filter "label=maca.ephemeral_workspace=${WORKSPACE}" 2>/dev/null || true); do
    docker rm -f "$stale_id" >/dev/null 2>&1 || true
  done

  # 3. If the project defines .devcontainer/devcontainer.json (or .devcontainer.json) without
  #    @devcontainers/cli installed, honor its declared image or build.dockerfile directly
  #    before falling back to stack prediction.
  local dc_image=""
  local dc_mount_dir="/workspace"
  if [[ -z "$DEVCONTAINER_IMAGE" ]]; then
    local cfg_line=""
    if cfg_line="$(resolve_project_devcontainer_config 2>/dev/null)"; then
      local cfg_img cfg_df cfg_ctx cfg_ws
      IFS=$'\t' read -r cfg_img cfg_df cfg_ctx cfg_ws <<< "$cfg_line"
      if [[ -n "$cfg_img" ]]; then
        dc_image="$cfg_img"
        echo "Using image from project devcontainer.json: $dc_image"
      elif [[ -n "$cfg_df" && -f "$cfg_df" ]]; then
        local proj_hash
        proj_hash="$("$PYTHON_BIN" -c 'import hashlib,sys; print(hashlib.sha256(sys.argv[1].encode()).hexdigest()[:10])' "$WORKSPACE")"
        dc_image="maca-project-dev:${proj_hash}"
        echo "Building project devcontainer Dockerfile ($cfg_df -> $dc_image)..."
        docker build -f "$cfg_df" -t "$dc_image" "$cfg_ctx"
      fi
      if [[ -n "$cfg_ws" ]]; then
        dc_mount_dir="$cfg_ws"
      fi
    fi
  fi

  # 4. Fallback (e.g. empty greenfield workspace with no .devcontainer): pick stack image.
  if [[ -z "$dc_image" ]]; then
    dc_image="$(resolve_devcontainer_image)"
  fi

  local dc_name="maca-dev-$$-$(date +%s)"
  echo "Starting isolated ephemeral Dev Container ($dc_image)..."
  docker run -d --rm \
    --name "$dc_name" \
    --label "maca.ephemeral_workspace=${WORKSPACE}" \
    --cap-drop=ALL \
    --security-opt=no-new-privileges:true \
    --pids-limit=512 \
    -v "${WORKSPACE}:${dc_mount_dir}" \
    -v "maca_gradle_cache:/cache/gradle" \
    -v "maca_m2_cache:/cache/m2" \
    -v "maca_npm_cache:/cache/npm" \
    -e "GRADLE_USER_HOME=/cache/gradle" \
    -e "npm_config_cache=/cache/npm" \
    -w "${dc_mount_dir}" \
    --entrypoint /bin/sh \
    "$dc_image" -c "trap 'exit 0' TERM INT; while true; do sleep 60; done" >/dev/null

  EPHEMERAL_DEVCONTAINER="$dc_name"
  DEVCONTAINER_CONTAINER="$dc_name"
  DEVCONTAINER_WORKDIR="$dc_mount_dir"
}

ensure_devcontainer

BRIDGE_SCRIPT="$ROOT_DIR/src/maca/host_exec_bridge.py"
if [[ ! -f "$BRIDGE_SCRIPT" ]]; then
  BRIDGE_SCRIPT="$TMP_DIR/host_exec_bridge.py"
  docker run --rm --entrypoint cat "$IMAGE" /app/src/maca/host_exec_bridge.py > "$BRIDGE_SCRIPT"
fi

BIND_HOST="$(detect_bridge_bind_host)"
READY_FILE="$TMP_DIR/bridge.json"
TOKEN_FILE="$TMP_DIR/bridge.token"

"$PYTHON_BIN" "$BRIDGE_SCRIPT" \
  --workspace "$WORKSPACE" \
  --host "$BIND_HOST" \
  --port 0 \
  --target-container "$DEVCONTAINER_CONTAINER" \
  --target-workdir "$DEVCONTAINER_WORKDIR" \
  --ready-file "$READY_FILE" \
  --token-file "$TOKEN_FILE" &
BRIDGE_PID="$!"

for _ in $(seq 1 50); do
  [[ -s "$READY_FILE" && -s "$TOKEN_FILE" ]] && break
  sleep 0.1
done

if [[ ! -s "$READY_FILE" || ! -s "$TOKEN_FILE" ]]; then
  echo "Error: Dev Container mediator bridge failed to start." >&2
  exit 1
fi

chmod 644 "$TOKEN_FILE"
BRIDGE_PORT="$("$PYTHON_BIN" -c 'import json, sys; print(json.load(open(sys.argv[1]))["port"])' "$READY_FILE")"
BRIDGE_URL="http://host.docker.internal:${BRIDGE_PORT}"

if [[ "$USE_COMPOSE_OLLAMA" -eq 1 ]]; then
  export MACA_WORKSPACE="$WORKSPACE"
  export MACA_IMAGE="$IMAGE"
  export MACA_EXEC_MODE="host-bridge"
  export MACA_HOST_EXEC_URL="$BRIDGE_URL"
  export MACA_HOST_EXEC_TOKEN="$(cat "$TOKEN_FILE")"
  docker compose -f "$ROOT_DIR/docker-compose.yml" run --rm maca "${MACA_ARGS[@]}"
  exit $?
fi

EFFECTIVE_OLLAMA_URL="${OLLAMA_API_URL:-}"
if [[ -n "$EFFECTIVE_OLLAMA_URL" ]]; then
  EFFECTIVE_OLLAMA_URL="${EFFECTIVE_OLLAMA_URL/localhost/host.docker.internal}"
  EFFECTIVE_OLLAMA_URL="${EFFECTIVE_OLLAMA_URL/127.0.0.1/host.docker.internal}"
else
  EFFECTIVE_OLLAMA_URL="http://host.docker.internal:11434"
fi

DOCKER_ARGS=(
  run --rm
  --add-host=host.docker.internal:host-gateway
  -v "${WORKSPACE}:/workspace"
  -v "maca_config:/home/maca/.maca"
  -v "${TOKEN_FILE}:/run/secrets/maca_exec_token:ro"
  -w /workspace
  -e "OLLAMA_API_URL=${EFFECTIVE_OLLAMA_URL}"
  -e "MACA_CONTAINER_WORKSPACE=/workspace"
  -e "MACA_EXEC_MODE=host-bridge"
  -e "MACA_HOST_EXEC_URL=${BRIDGE_URL}"
  -e "MACA_HOST_EXEC_TOKEN_FILE=/run/secrets/maca_exec_token"
)

if [[ -t 0 && -t 1 ]]; then
  DOCKER_ARGS+=(-it)
else
  DOCKER_ARGS+=(-i)
fi

if [[ "$EFFECTIVE_OLLAMA_URL" == *"host.docker.internal"* ]]; then
  HOST_MEM_GB="$(detect_host_memory_gb || true)"
  if [[ -n "$HOST_MEM_GB" ]]; then
    DOCKER_ARGS+=(-e "MACA_HOST_MEMORY_GB=${HOST_MEM_GB}")
  fi
fi

for env_var in \
  OLLAMA_MODEL \
  OLLAMA_NUM_CTX \
  OLLAMA_THINK \
  OLLAMA_TIMEOUT_SECONDS \
  OLLAMA_TIMEOUT_NO_THINK \
  MACA_QA_TEST_TIMEOUT_SECONDS \
  MACA_LOCAL_MODEL_FAMILY \
  MACA_PROBE_INSTALLED_MODELS \
  GEMINI_API_KEY \
  CLAUDE_API_KEY \
  GOOGLE_SEARCH_API_KEY \
  GOOGLE_SEARCH_CX; do
  if [[ -n "${!env_var:-}" ]]; then
    DOCKER_ARGS+=(-e "${env_var}=${!env_var}")
  fi
done

docker "${DOCKER_ARGS[@]}" "$IMAGE" "${MACA_ARGS[@]}"
