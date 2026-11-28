#!/usr/bin/env bash
set -euo pipefail

# Local CI-parity build & validation script for Linux / Unix / macOS.
# Mirrors .github/workflows/reusable-test.yml (ci-linux.yml / ci-macos.yml):
#   1. Ruff lint & format checks
#   2. Mypy static type analysis
#   3. Bandit security audit
#   4. Unit tests
#   5. Ollama readiness gate (--gate-only)
#   6. Real Ollama E2E code generation validation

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
Ollama readiness gate, and real Ollama E2E validation).

Options:
  --skip-e2e        Skip the Ollama readiness gate and real Ollama E2E validation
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

if [ -x "$ROOT_DIR/.venv/bin/python" ]; then
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.venv/bin/activate"
  PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
else
  PYTHON_BIN=""
  if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
  elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
  fi
  if [ -z "$PYTHON_BIN" ]; then
    echo "Python 3.9+ not found. Run ./local/scripts/install.sh first." >&2
    exit 1
  fi
fi

export PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8

echo "=== [1/6] Ruff lint check ==="
ruff check .

echo "=== [2/6] Ruff format check ==="
ruff format --check .

echo "=== [3/6] Mypy static type check ==="
mypy src

echo "=== [4/6] Bandit security audit ==="
bandit -c pyproject.toml -r src/

echo "=== [5/6] Unit tests ==="
"$PYTHON_BIN" -m unittest discover -s tests -v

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
"$PYTHON_BIN" "$ROOT_DIR/local/scripts/validate_ollama_e2e.py" ${E2E_ARGS[@]+"${E2E_ARGS[@]}"} --gate-only

echo "=== [6b/6] Real Ollama E2E code generation validation ==="
"$PYTHON_BIN" "$ROOT_DIR/local/scripts/validate_ollama_e2e.py" ${E2E_ARGS[@]+"${E2E_ARGS[@]}"}

echo "Local build passed (all static checks, unit tests, and real Ollama E2E validation)."
