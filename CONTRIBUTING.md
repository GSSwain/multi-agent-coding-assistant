# Contributing to MACA

## Prerequisites
- **[`uv`](https://docs.astral.sh/uv/getting-started/installation/)** (`curl -LsSf https://astral.sh/uv/install.sh | sh` on macOS/Linux; `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"` on Windows)
- **Python 3.11+** (`uv python install 3.11`) and **Git**

## Setup
```sh
uv sync --locked
uv run pre-commit install
```
*(After changing dependencies in `pyproject.toml`, run `uv lock` and commit `uv.lock`.)*

## Pull Request Expectations
- Keep changes small, focused, and covered by tests.
- Sync `README.md` and `docs/architecture.md` in the same PR whenever architecture, agents, stages, CLI flags, config, or file outputs change.
- Verify the full validation suite passes before submitting (identical on Linux, macOS, and Windows via `poethepoet` in `pyproject.toml`):
  - **Full CI-parity build:** `uv run poe build` (or `./local/scripts/build.sh` / `.\local\scripts\build.ps1`)
  - **Fast loop (no E2E):** `uv run poe check` (helpers: `uv run poe format`, `uv run poe ui`, `uv run poe clean`, `uv run poe --help`)
  - **Individual tasks:** `uv run poe lint`, `format-check`, `typecheck`, `audit`, `test`, `eval`, `e2e`
