#!/usr/bin/env bash
set -euo pipefail

# Ensure persistent ~/.maca volume is owned by the devcontainer user
mkdir -p "$HOME/.maca"
if [ ! -w "$HOME/.maca" ] && command -v sudo >/dev/null 2>&1; then
  sudo chown -R "$(id -u):$(id -g)" "$HOME/.maca"
fi

# Install uv if not already available
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

# Provision locked .venv and pre-commit hooks
uv sync --locked
if [ -d .git ]; then
  uv run pre-commit install || true
fi

echo "MACA devcontainer ready. Run 'uv run poe check' to verify or 'uv run maca' to start."
