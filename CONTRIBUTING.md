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
- Verify the full validation suite passes before submitting:
  - **Linux / macOS:** `make build` or `./local/scripts/build.sh` (fast loop without E2E: `make check`)
  - **Windows (PowerShell):** `.\local\scripts\build.ps1` (fast loop: `.\local\scripts\build.ps1 -SkipE2E`)
  - **Manual gates (any OS):**
    ```sh
    uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run bandit -c pyproject.toml -r src/ && uv run python -m unittest discover -s tests -v && uv run python -m maca.eval_runner
    ```
