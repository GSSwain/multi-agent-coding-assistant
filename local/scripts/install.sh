#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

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
  cat >&2 <<'EOF'
uv is required to install and run Swainiti.
Install uv first:
  curl -LsSf https://astral.sh/uv/install.sh | sh
  # Or on macOS with Homebrew:
  brew install uv

Then ensure "$HOME/.local/bin" is on your PATH and re-run ./local/scripts/install.sh.
Documentation: https://docs.astral.sh/uv/getting-started/installation/
EOF
  exit 1
fi

echo "Syncing dependencies with uv..."
"$UV_BIN" sync --locked

echo "Setting up pre-commit hooks..."
"$UV_BIN" run --no-sync pre-commit install

echo "Running static analysis (Ruff, Mypy & Bandit)..."
if ! "$UV_BIN" run --no-sync ruff check src/; then
  echo "Build failed: Ruff linting errors found." >&2
  exit 1
fi

if ! "$UV_BIN" run --no-sync mypy src/; then
  echo "Build failed: Mypy type-checking errors found." >&2
  exit 1
fi

if ! "$UV_BIN" run --no-sync bandit -c pyproject.toml -r src/; then
  echo "Build failed: Bandit security issues found." >&2
  exit 1
fi

if [ -x "$ROOT_DIR/local/scripts/setup_local_llm.sh" ]; then
  "$ROOT_DIR/local/scripts/setup_local_llm.sh" "$@"
elif [ -f "$ROOT_DIR/local/scripts/setup_local_llm.sh" ]; then
  bash "$ROOT_DIR/local/scripts/setup_local_llm.sh" "$@"
fi

echo "Installation complete. Run: ./local/scripts/run.sh (or: uv run swainiti)"
