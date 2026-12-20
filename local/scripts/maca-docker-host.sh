#!/usr/bin/env bash
# Launch containerized MACA in hardened Host-Bridge mode (opt-in host toolchains).
#
# - Maps --workspace (default: current directory) to /workspace.
# - Runs allowlisted host toolchains (java, gradle, mvn, node, npm, go, cargo, python, uv, etc.)
#   via a per-session authenticated loopback bridge (mounted read-only token file) with:
#     * subcommand validation (blocks python -c, node -e, npm -g),
#     * isolated per-workspace tool caches (.maca/.tool-cache),
#     * Gradle --no-daemon and npm install --ignore-scripts,
#     * macOS sandbox-exec write-jail + sensitive directory read deny (~/.ssh, ~/.aws, ~/.gnupg, Keychains).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

IMAGE="${MACA_IMAGE:-ghcr.io/gsswain/multi-agent-coding-assistant:latest}"
WORKSPACE="$(pwd)"
USE_COMPOSE_OLLAMA=0
BUILD_LOCAL=0
NO_HOST_SANDBOX=0
MACA_ARGS=()

usage() {
  cat <<'EOF'
Usage: maca-docker-host.sh [options] [--] [maca-cli-args...]

Runs containerized MACA while executing allowlisted host-installed toolchains over a
hardened, authenticated loopback bridge (workspace-jailed, isolated caches, macOS sandbox-exec).

For zero host code execution, use maca-docker-devcontainer.sh instead.

Options:
  --workspace <dir>       Host project directory mapped to /workspace (default: current dir)
  --image <ref>           MACA Docker image (default: ghcr.io/gsswain/multi-agent-coding-assistant:latest)
  --build                 Build the local Dockerfile into maca:local before running
  --compose-ollama        Start companion Ollama container via docker-compose.yml
  --no-host-sandbox       Disable macOS sandbox-exec write-jail on host-executed tools
  -h, --help              Show this launcher help (use `-- --help` for `maca --help`)

Examples:
  ./local/scripts/maca-docker-host.sh --workspace "$(pwd)"
  ./local/scripts/maca-docker-host.sh --workspace ./my-app -- --model local "Add unit tests"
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
      IMAGE="maca:local"
      shift
      ;;
    --compose-ollama)
      USE_COMPOSE_OLLAMA=1
      shift
      ;;
    --no-host-sandbox)
      NO_HOST_SANDBOX=1
      shift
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
  echo "Error: python3 is required on the host to run the host tool bridge." >&2
  exit 1
fi

WORKSPACE="$(cd "$WORKSPACE" && pwd)"

if [[ "$BUILD_LOCAL" -eq 1 ]]; then
  echo "Building local MACA container image ($IMAGE)..."
  docker build -t "$IMAGE" "$ROOT_DIR"
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/maca-docker-host.XXXXXX")"
chmod 700 "$TMP_DIR"
BRIDGE_PID=""

cleanup() {
  if [[ -n "$BRIDGE_PID" ]]; then
    kill "$BRIDGE_PID" >/dev/null 2>&1 || true
    wait "$BRIDGE_PID" >/dev/null 2>&1 || true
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

BRIDGE_SCRIPT="$ROOT_DIR/src/maca/host_exec_bridge.py"
if [[ ! -f "$BRIDGE_SCRIPT" ]]; then
  BRIDGE_SCRIPT="$TMP_DIR/host_exec_bridge.py"
  docker run --rm --entrypoint cat "$IMAGE" /app/src/maca/host_exec_bridge.py > "$BRIDGE_SCRIPT"
fi

BIND_HOST="$(detect_bridge_bind_host)"
READY_FILE="$TMP_DIR/bridge.json"
TOKEN_FILE="$TMP_DIR/bridge.token"

BRIDGE_CMD=(
  "$PYTHON_BIN" "$BRIDGE_SCRIPT"
  --workspace "$WORKSPACE"
  --host "$BIND_HOST"
  --port 0
  --ready-file "$READY_FILE"
  --token-file "$TOKEN_FILE"
)
if [[ "$NO_HOST_SANDBOX" -eq 1 ]]; then
  BRIDGE_CMD+=(--no-host-sandbox)
fi

"${BRIDGE_CMD[@]}" &
BRIDGE_PID="$!"

for _ in $(seq 1 50); do
  [[ -s "$READY_FILE" && -s "$TOKEN_FILE" ]] && break
  sleep 0.1
done

if [[ ! -s "$READY_FILE" || ! -s "$TOKEN_FILE" ]]; then
  echo "Error: host execution bridge failed to start." >&2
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
