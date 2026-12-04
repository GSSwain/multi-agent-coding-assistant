#!/usr/bin/env bash
set -euo pipefail

# Local CI-parity build & validation script for Linux / Unix / macOS.
# Mirrors .github/workflows/reusable-test.yml (ci-linux.yml / ci-macos.yml):
#   1. Ruff lint & format checks
#   2. Mypy static type analysis
#   3. Bandit security audit
#   4. Unit tests
#   5. Ollama readiness gate (--gate-only)
#   6. E2E tests

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

SKIP_E2E=0
E2E_MODEL=""
PULL_MODEL=0

while [ $# -gt 0 ]; do
  case "$1" in
    --skip-e2e)
      SKIP_E2E=1
      shift
      ;;
    --model)
      if [ $# -lt 2 ]; then
        echo "Error: --model requires a value." >&2
        exit 2
      fi
      E2E_MODEL="$2"
      shift 2
      ;;
    --pull)
      PULL_MODEL=1
      shift
      ;;
    -h|--help)
      cat <<'EOF'
Usage: ./local/scripts/build.sh [options]

Runs the full local CI-parity build pipeline (lint, format, mypy, bandit, unit tests,
Ollama readiness gate, and E2E tests) using uv.

Options:
  --skip-e2e        Skip the Ollama readiness gate and E2E tests
  --model <name>    Override the Ollama model used for E2E validation
  --pull            Pull the Ollama model if not installed yet
  -h, --help        Show this help message
EOF
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

UV_BIN=""
if command -v uv >/dev/null 2>&1; then
  UV_BIN="$(command -v uv)"
elif [ -x "$HOME/.local/bin/uv" ]; then
  export PATH="$HOME/.local/bin:$PATH"
  UV_BIN="$HOME/.local/bin/uv"
elif [ -x "$HOME/.cargo/bin/uv" ]; then
  export PATH="$HOME/.cargo/bin:$PATH"
  UV_BIN="$HOME/.cargo/bin/uv"
fi

if [ -z "$UV_BIN" ]; then
  if [ -x "$ROOT_DIR/.venv/bin/python" ]; then
    # shellcheck disable=SC1091
    source "$ROOT_DIR/.venv/bin/activate"
  else
    echo "uv not found. Install uv (https://docs.astral.sh/uv/) and run ./local/scripts/install.sh (or: uv sync) first." >&2
    exit 1
  fi
fi

run_in_env() {
  if [ -n "$UV_BIN" ]; then
    if [ -x "$ROOT_DIR/.venv/bin/python" ]; then
      "$UV_BIN" run --no-sync "$@"
    else
      "$UV_BIN" run --locked "$@"
    fi
  else
    "$@"
  fi
}

export PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8

echo "=== [1/6] Ruff lint check ==="
run_in_env ruff check .

echo "=== [2/6] Ruff format check ==="
run_in_env ruff format --check .

echo "=== [3/6] Mypy static type check ==="
run_in_env mypy src

echo "=== [4/6] Bandit security audit ==="
run_in_env bandit -c pyproject.toml -r src/

echo "=== [5/6] Unit tests & ADK 2 output quality evals ==="
run_in_env python -m unittest discover -s tests -v
run_in_env python -m maca.eval_runner

if [ "$SKIP_E2E" -eq 1 ]; then
  echo "=== [6/6] Skipping Ollama E2E validation (--skip-e2e) ==="
  echo "Local build passed (static analysis + unit tests)."
  exit 0
fi

E2E_ARGS=()
if [ -n "$E2E_MODEL" ]; then
  E2E_ARGS+=(--model "$E2E_MODEL")
fi
if [ "$PULL_MODEL" -eq 1 ]; then
  E2E_ARGS+=(--pull)
fi

echo "=== [6a/6] Gate - Ensure Ollama is up and model is warmed up ==="
run_in_env python "$ROOT_DIR/local/scripts/validate_ollama_e2e.py" ${E2E_ARGS[@]+"${E2E_ARGS[@]}"} --gate-only

echo "=== [6b/6] E2E tests ==="
run_in_env python "$ROOT_DIR/local/scripts/validate_ollama_e2e.py" ${E2E_ARGS[@]+"${E2E_ARGS[@]}"}

echo "Local build passed (all static checks, unit tests, and E2E tests)."
