# AGENTS.md

> Developer guidelines and validation rules for AI coding assistants working on MACA. For internal architecture diagrams and invariants, see [docs/architecture.md](docs/architecture.md).

## Repository Guidance
- Prefer small, reviewable changes and preserve existing CLI behavior unless explicitly asked otherwise.
- Keep all tests and static checks passing before submitting changes.
- **Keep documentation synced in real time**: whenever features, architecture, agent protocols, CLI flags, directory structures, or configurations change, update `README.md`, `docs/architecture.md`, and any relevant guides in the same change.
  - Keep `docs/architecture.md` as the single source of truth for system/stage architecture diagrams, component responsibilities, and invariants; keep `README.md` aligned on the System Context and stage links.
  - Accurately document workspace metadata (`.maca/<task>/`, `.maca/adk_sessions.db`, `.maca/traces.db`, `.maca/tasks.json`), global user settings (`~/.maca/permissions.json`, `~/.maca/local_model.env`, `~/.maca/knowledge/`), eval files (`eval/maca_quality.evalset.json`, `eval/test_config.json`), and task artifacts (`plan.md`, `spec.md`, `<agent>.todo`, `progress.md`, `task.json`, `research_trace.json`).

## Validation
Dependencies are managed with [`uv`](https://docs.astral.sh/uv/) (`pyproject.toml` + `uv.lock`). Run `uv sync --locked` to provision `.venv`; if `pyproject.toml` changes, run `uv lock` and commit `uv.lock`.

Run the full local CI-parity pipeline (mirrors `ci-linux.yml`, `ci-windows.yml`, and `ci-macos.yml`: Ruff lint/format, Mypy, Bandit, `unittest`, output quality evals, Ollama readiness gate, and live E2E without `--mock`) before submitting:

- **Linux / macOS:** `make build` or `./local/scripts/build.sh` (fast loop without E2E: `make check` or `./local/scripts/build.sh --skip-e2e`; helpers: `make format`, `make ui`, `make help`)
- **Windows (PowerShell):** `.\local\scripts\build.ps1` (fast loop without E2E: `.\local\scripts\build.ps1 -SkipE2E`)

Individual gates via `uv run` (any OS):
```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run bandit -c pyproject.toml -r src/
uv run python -m unittest discover -s tests -v
uv run python -m maca.eval_runner
uv run python local/scripts/validate_ollama_e2e.py
```

> **Flags & offline fallback:** Target a specific Ollama model with `--model <name> --pull` (`-Model <name> -Pull` on Windows, or `make e2e MODEL=<name> PULL=1`). Only in strictly offline environments where Ollama cannot run, smoke-test CLI wiring with `printf "y\n" | uv run --no-sync python -m maca.main --repo ./output --mock "Create a simple greeting function in greet.py"`. Live E2E is required whenever Ollama is available and always runs in CI.
