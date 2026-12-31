#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

if [ ! -d "$ROOT_DIR/.venv" ]; then
  echo "Virtual environment not found. Run ./local/scripts/install.sh (or: uv sync) first." >&2
  exit 1
fi

UV_BIN=""
if command -v uv >/dev/null 2>&1; then
  UV_BIN="$(command -v uv)"
elif [ -x "$HOME/.local/bin/uv" ]; then
  UV_BIN="$HOME/.local/bin/uv"
elif [ -x "$HOME/.cargo/bin/uv" ]; then
  UV_BIN="$HOME/.cargo/bin/uv"
fi

if [ -n "$UV_BIN" ]; then
  exec "$UV_BIN" run --project "$ROOT_DIR" --no-sync swainiti "$@"
fi

# Fallback if uv is not on PATH but .venv already exists
# shellcheck disable=SC1091
source "$ROOT_DIR/.venv/bin/activate"
exec swainiti "$@"
