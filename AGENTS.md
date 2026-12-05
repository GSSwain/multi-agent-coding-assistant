# AGENTS.md

> Developer guidelines and validation instructions for AI coding assistants working on this repository. For MACA's internal multi-agent architecture documentation, see [docs/architecture.md](docs/architecture.md).

## Repository guidance
- Prefer small, reviewable changes.
- Keep tests passing before submitting changes.
- Preserve the existing CLI behavior unless explicitly asked to change it.
- **ALWAYS keep documentation updated**: Whenever features, architecture, agent protocols, CLI behavior, directory structures, or configurations change, immediately update `README.md`, `docs/architecture.md`, and any relevant guides. Never allow documentation to drift from implementation.

## Documentation Maintenance Rules
Whenever you make changes to this repository:
1. **Sync Documentation in Real-Time**: Update `README.md`, `docs/architecture.md`, and other relevant docs as part of the same change.
2. **Architecture & Agents**: Keep `docs/architecture.md` as the single source of truth for detailed per-stage Mermaid diagrams, agent responsibilities tables, and stage descriptions; keep `README.md` synced with the high-level stage overview and links to `docs/architecture.md`.
3. **Directory Structures & Metadata**: Accurately document task metadata directories (e.g. `.maca/<task>/`, `.maca/adk_sessions.db`, `.maca/traces.db`), global user settings (`~/.maca/permissions.json`, `~/.maca/local_model.env`, `~/.maca/knowledge/`), eval files (`eval/maca_quality.evalset.json`, `eval/test_config.json`), and file formats (`plan.md`, `spec.md`, `<agent>.todo`, `progress.md`, `task.json`, `research_trace.json`).
4. **Validation Deliverable**: Documentation updates are mandatory criteria for passing review alongside code tests and audits.

## Validation
Environment and dependencies are managed with [`uv`](https://docs.astral.sh/uv/) (`pyproject.toml` + `uv.lock`). Run `uv sync --locked` to provision `.venv` (if you update dependencies in `pyproject.toml`, run `uv lock` and commit `uv.lock`).

Before submitting changes, run the full local CI-parity build script — which mirrors the cross-OS GitHub Actions CI workflows (`ci-linux.yml`, `ci-windows.yml`, `ci-macos.yml`): `ruff check`, `ruff format --check`, `mypy`, `bandit`, `unittest`, Ollama readiness gate, and E2E tests without `--mock`:

### Linux / Unix (and macOS)
Use the root `Makefile` (backed by `uv run`) or `./local/scripts/build.sh`:
```sh
# Full CI-parity local build (static checks + unit tests + ADK 2 evals + live Ollama E2E)
make build
# or: ./local/scripts/build.sh

# Fast iteration without E2E tests (lint + format-check + mypy + bandit + unittest + eval)
make check
# or: ./local/scripts/build.sh --skip-e2e

# Auto-format code / launch ADK 2 local Web UI / list all targets
make format
make ui
make help
```

Or run individual steps manually via `uv run`:
```sh
# 1. Run all unit tests
uv run python -m unittest discover -s tests -v

# 2. Run ADK 2 output quality evals
uv run python -m maca.eval_runner

# 3. Linting and formatting checks
uv run ruff check .
uv run ruff format --check .

# 4. Static type analysis
uv run mypy src

# 5. Security vulnerability audit
uv run bandit -c pyproject.toml -r src/

# 6. E2E tests (gates on Ollama readiness, no --mock)
uv run python local/scripts/validate_ollama_e2e.py
```

### Windows (PowerShell)
```powershell
.\local\scripts\build.ps1
```

Or run individual steps manually via `uv run`:
```powershell
# 1. Run all unit tests
uv run python -m unittest discover -s tests -v

# 2. Run ADK 2 output quality evals
uv run python -m maca.eval_runner

# 3. Linting and formatting checks
uv run ruff check .
uv run ruff format --check .

# 3. Static type analysis
uv run mypy src

# 4. Security vulnerability audit
uv run bandit -c pyproject.toml -r src/

# 5. E2E tests (gates on Ollama readiness, no --mock)
uv run python local/scripts/validate_ollama_e2e.py
```

> **Flags & offline fallback:** Pass `--skip-e2e` (`-SkipE2E` on Windows) for a fast static + unit-test loop during iteration, or `--model <name> --pull` (`-Model <name> -Pull`) to target a specific Ollama model. Only in strictly offline environments where Ollama cannot run, you can smoke-test CLI wiring with `printf "y\n" | uv run --no-sync python -m maca.main --repo ./output --mock "Create a simple greeting function in greet.py"`. E2E tests are required whenever Ollama is available and always run in CI.
