# AGENTS.md

> Developer guidelines and validation rules for AI coding assistants working on Swainiti (formerly MACA; user docs at [gsswain.com/swainiti-docs](https://gsswain.com/swainiti-docs/)). For internal architecture diagrams and invariants, see [docs/architecture.md](docs/architecture.md).

## Repository Guidance
- Prefer small, reviewable changes and preserve existing CLI behavior unless explicitly asked otherwise.
- Keep all tests and static checks passing before submitting changes.
- **Keep documentation synced in real time**: whenever features, architecture, agent protocols, CLI flags, directory structures, or configurations change, update `README.md`, `docs/architecture.md`, and any relevant guides in the same change.
  - Keep `docs/architecture.md` as the single source of truth for system/stage architecture diagrams, component responsibilities, and invariants; keep `README.md` aligned on the System Context and stage links.
  - Accurately document workspace metadata (`.swainiti/<task>/`, `.swainiti/adk_sessions.db`, `.swainiti/traces.db`, `.swainiti/tasks.json`, `.swainiti/repo-tech.md`), global user settings (`~/.swainiti/permissions.json`, `~/.swainiti/local_model.env`, `~/.swainiti/knowledge/`), brownfield/greenfield `TaskContext` discovery (`src/swainiti/tech_discovery.py`), per-subtask complexity DAG scheduling (`src/swainiti/task_dag.py`), mandatory QA compile/build/test gate (`src/swainiti/agents/qa.py`, `src/swainiti/stages/qa.py`, `src/swainiti/test_runner.py`), eval files (`eval/swainiti_quality.evalset.json`, `eval/test_config.json`), and task artifacts (`plan.md`, `spec.md`, `<agent>.todo`, `test_report.md`, `progress.md`, `task.json`, `research_trace.json`).
- **Nightly regression CI policy:** Keep `.github/workflows/nightly-e2e.yml` running on **Gemma only** (`gemma4:e4b-it-q4_K_M`) for now; do not add Qwen or Phi to the nightly matrix unless explicitly requested.

## Validation
Dependencies are managed with [`uv`](https://docs.astral.sh/uv/) (`pyproject.toml` + `uv.lock`). Run `uv sync --locked` to provision `.venv`; if `pyproject.toml` changes, run `uv lock` and commit `uv.lock`.

Run the full local CI-parity pipeline (mirrors `ci-linux.yml`, `ci-windows.yml`, and `ci-macos.yml`: `uv.lock` consistency, GitHub Actions workflow & shell script hygiene, Ruff lint/format, Mypy, Bandit, `pip-audit` dependency CVE audit, `coverage` > 80% gate + `unittest`, live output quality evals, Ollama readiness gate, and live Ollama E2E) identically across **Linux, macOS, and Windows** via `poethepoet` (`pyproject.toml`):

- **Full CI-parity build (all OS):** `uv run poe build` (wrappers: `./local/scripts/build.sh` or `.\local\scripts\build.ps1`)
- **Fast loop without live LLM calls (all OS):** `uv run poe check` (runs `lock-check`, `workflow-check`, `lint`, `format-check`, `typecheck`, `audit`, `dep-audit`, `coverage`; helpers: `uv run poe test`, `uv run poe format`, `uv run poe wheel-test`, `uv run poe ui`, `uv run poe clean`, `uv run poe --help`)

Individual tasks (any OS):
```sh
uv run poe lock-check
uv run poe workflow-check
uv run poe lint
uv run poe format-check
uv run poe typecheck
uv run poe audit
uv run poe dep-audit
uv run poe coverage
uv run poe test
uv run poe wheel-test
uv run poe eval
uv run poe e2e
uv run poe bench --validate
uv run poe bench --check-container
uv run poe web-test
```

Unit tests must not connect to other machines. `tests/network_guard.py` blocks outside connections and fails the test that tried; mock the call instead (for example with `cloud_models_offline` in `tests/fake_llm.py`). Checks that need the real allowlisted websites go in `eval/web_lookup/` and run with `uv run poe web-test`.

> **Flags:** Target a specific Ollama model with `uv run poe e2e --model <name> --pull` (or `--model <name> --pull` on `build.sh`, `-Model <name> -Pull` on `build.ps1`). Run live output quality evals with `uv run poe eval` (defaults to `--model local` auto-selected Ollama model; filter with `--cases <id1,id2>` or override with `--model local|gemma|qwen|phi|gemini|claude`). Live Ollama E2E and local evals always run in CI.
