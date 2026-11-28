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
Before submitting changes, run the full validation suite — including the real **Ollama end-to-end validation** (`local/scripts/validate_ollama_e2e.py`), which gates on live Ollama readiness and model warmup before running MACA's full code generation pipeline (without `--mock`) and verifying the generated code parses and executes cleanly:

### Linux / Unix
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

Single one-liner:
```sh
PYTHONPATH=src python -m unittest discover -s tests -v && ruff check . && ruff format --check . && mypy src && bandit -c pyproject.toml -r src/ && PYTHONPATH=src python local/scripts/validate_ollama_e2e.py
```

### Windows (PowerShell)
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

Single one-liner (PowerShell 7+):
```powershell
$env:PYTHONPATH="src"; python -m unittest discover -s tests -v && ruff check . && ruff format --check . && mypy src && bandit -c pyproject.toml -r src/ && python local/scripts/validate_ollama_e2e.py
```

> **Offline fallback:** Only if you are in a strictly offline environment where Ollama cannot run, you can smoke-test CLI wiring with `printf "y\n" | PYTHONPATH=src python -m maca.main --repo ./output --mock "Create a simple greeting function in greet.py"`. Real Ollama validation is required whenever Ollama is available and always runs in CI.
