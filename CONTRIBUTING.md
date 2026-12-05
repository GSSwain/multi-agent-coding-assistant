# Contributing to MACA

Thanks for your interest in contributing to this project.

## Ways to contribute
- Report bugs and suggest improvements through issues.
- Improve tests, docs, or CLI behavior.
- Submit pull requests with focused changes.

## Prerequisites
- **[`uv`](https://docs.astral.sh/uv/getting-started/installation/)**:
  - **macOS / Linux**: `curl -LsSf https://astral.sh/uv/install.sh | sh` (or `brew install uv`)
  - **Windows (PowerShell)**: `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"` (or `winget install --id=astral-sh.uv -e`)
- **Python 3.11+** (required by `google-adk` 2.x; install via `uv python install 3.11`)
- **Git**

## Development setup
1. Clone the repository.
2. Sync the virtual environment and dev dependencies from `pyproject.toml` and `uv.lock`:
   ```sh
   uv sync --locked
   uv run pre-commit install
   ```
   *(If you add or update dependencies in `pyproject.toml`, run `uv lock` and commit the updated `uv.lock`.)*
3. Run tests:
   ```sh
   uv run python -m unittest discover -s tests -v
   ```

## Pull request expectations
- Keep changes small and reviewable.
- Include tests for behavior changes when possible.
- **ALWAYS keep documentation updated**: Any changes affecting architecture, agents, stages, model routing, CLI flags, configuration, or file outputs must be reflected in `README.md` and `docs/architecture.md`.
- Ensure the full validation suite passes (run `make build` or `./local/scripts/build.sh` on Linux/macOS, `.\local\scripts\build.ps1` on Windows, or `make check` for fast local iteration without E2E):
  - **Linux / Unix / macOS**:
    ```sh
    make check
    # Or manually via uv run:
    uv run python -m unittest discover -s tests -v && uv run python -m maca.eval_runner && uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run bandit -c pyproject.toml -r src/
    ```
  - **Windows (PowerShell)**:
    ```powershell
    uv run python -m unittest discover -s tests -v
    uv run python -m maca.eval_runner
    uv run ruff check .
    uv run ruff format --check .
    uv run mypy src
    uv run bandit -c pyproject.toml -r src/
    ```
    *(In PowerShell 7+, you can chain these with `&&`: `uv run python -m unittest discover -s tests -v && uv run python -m maca.eval_runner && uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run bandit -c pyproject.toml -r src/`.)*
