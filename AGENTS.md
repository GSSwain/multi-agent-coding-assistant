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
3. **Directory Structures & Metadata**: Accurately document task metadata directories (e.g. `.maca/<task>/`) and file formats (`plan.md`, `spec.md`, `<agent>.todo`, `progress.md`, `task.json`).
4. **Validation Deliverable**: Documentation updates are mandatory criteria for passing review alongside code tests and audits.

## Validation
Before submitting changes, run the full local CI-parity build script — which mirrors the cross-OS GitHub Actions CI workflows (`ci-linux.yml`, `ci-windows.yml`, `ci-macos.yml`): `ruff check`, `ruff format --check`, `mypy`, `bandit`, `unittest`, Ollama readiness gate, and real Ollama E2E code generation validation without `--mock`:

### Linux / Unix (and macOS)
```sh
./local/scripts/build.sh
```

Or run individual steps manually:
```sh
# 1. Run all unit tests
PYTHONPATH=src python -m unittest discover -s tests -v

# 2. Linting and formatting checks
ruff check .
ruff format --check .

# 3. Static type analysis
mypy src

# 4. Security vulnerability audit
bandit -c pyproject.toml -r src/

# 5. End-to-end real Ollama code generation validation (gates on live Ollama readiness, no --mock)
PYTHONPATH=src python local/scripts/validate_ollama_e2e.py
```

### Windows (PowerShell)
```powershell
.\local\scripts\build.ps1
```

Or run individual steps manually:
```powershell
# 1. Run all unit tests
$env:PYTHONPATH="src"; python -m unittest discover -s tests -v

# 2. Linting and formatting checks
ruff check .
ruff format --check .

# 3. Static type analysis
mypy src

# 4. Security vulnerability audit
bandit -c pyproject.toml -r src/

# 5. End-to-end real Ollama code generation validation (gates on live Ollama readiness, no --mock)
$env:PYTHONPATH="src"; python local/scripts/validate_ollama_e2e.py
```

> **Flags & offline fallback:** Pass `--skip-e2e` (`-SkipE2E` on Windows) for a fast static + unit-test loop during iteration, or `--model <name> --pull` (`-Model <name> -Pull`) to target a specific Ollama model. Only in strictly offline environments where Ollama cannot run, you can smoke-test CLI wiring with `printf "y\n" | PYTHONPATH=src python -m maca.main --repo ./output --mock "Create a simple greeting function in greet.py"`. Real Ollama validation is required whenever Ollama is available and always runs in CI.
