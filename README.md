# Multi-Agent Coding Assistant (MACA)

[![CI - Linux](https://github.com/GSSwain/multi-agent-coding-assistant/actions/workflows/ci-linux.yml/badge.svg?branch=main)](https://github.com/GSSwain/multi-agent-coding-assistant/actions/workflows/ci-linux.yml)
[![CI - Windows](https://github.com/GSSwain/multi-agent-coding-assistant/actions/workflows/ci-windows.yml/badge.svg?branch=main)](https://github.com/GSSwain/multi-agent-coding-assistant/actions/workflows/ci-windows.yml)
[![CI - macOS](https://github.com/GSSwain/multi-agent-coding-assistant/actions/workflows/ci-macos.yml/badge.svg?branch=main)](https://github.com/GSSwain/multi-agent-coding-assistant/actions/workflows/ci-macos.yml)

> [!WARNING]
> **MACA is currently in active development and is in the ALPHA stage.**
You may encounter bugs, breaking changes, or unfinished features.

MACA is a **local-first, hybrid AI coding assistant** that routes work by complexity and coordinates planning, coding, and review agents directly in your workspace.

> **Why it matters:** simple tasks stay on your machine, while more demanding work can use powerful cloud models only when they are truly needed.

## ✨ What Makes MACA Different

- **Local-first by design:** keep routine work private, fast, and free from token billing.
- **Hybrid routing:** use local models for simple tasks and stronger cloud models for harder reasoning.
- **Agentic workflow:** planner, coder, and reviewer agents collaborate to improve the final result.

## 🚀 Core Features

- **Smart task routing:** analyzes each request and sends it to the best backend for the job.
  - **Simple tasks:** local **Gemma 4** via Ollama, automatically selected from available system RAM (reserving 10 GB free for the OS and other apps).
  - **Medium complexity tasks:** Google Gemini 4 Hydrogen (`gemini-4-hydrogen`) via REST API. If Gemini is offline/unconfigured, falls back to Anthropic Claude, then local Gemma.
  - **Complex / Very Complex tasks:** Anthropic Claude (default `claude-opus-4-8` or custom model) via Messages API. When Claude is offline/unconfigured or in Gemini-configured mode (`--model gemini`), routes to Google Gemini 4 Neon (`gemini-4-neon`), then local Gemma.
- **8-Agent autonomous orchestration:** specialized agents collaborate through a staged pipeline coordinated by the Orchestrator, with direct point-to-point A2A research consultation.
  - **Task Classifier Agent:** evaluates task complexity (`SIMPLE`, `MEDIUM`, `COMPLEX`, `VERY_COMPLEX`).
  - **Clarifier Agent:** dynamically analyzes greenfield framework requests (Spring Boot, Next.js, React, FastAPI, etc.), consults global researched knowledge (`~/.maca/knowledge/`, lazily refreshed every 24h via `ResearcherAgent`), elicits architectural choices with latest stable/LTS defaults (no hardcoded versions), and enforces complete build-system scaffolding including wrappers (`gradlew`/`gradlew.bat`, `mvnw`/`mvnw.cmd`, `package.json`, `pyproject.toml`, `go.mod`, `Cargo.toml`).
  - **Researcher Agent:** inspects the workspace's existing tech stack/versions and researches official, authoritative documentation and registries (with per-website user approval persisted to `~/.maca/permissions.json`), persisting structured version/release-date/example knowledge globally under `~/.maca/knowledge/` with a configurable 24-hour TTL (`MACA_KNOWLEDGE_TTL_HOURS`). Any agent (`ClarifierAgent`, `PlannerAgent`, `SpecAgent`, `CoderAgent`, `ReviewerAgent`, etc.) can consult `ResearcherAgent` directly point-to-point — mandatory on local LLMs and optional on cloud LLMs (`MACA_RESEARCHER_MODE=auto|always|off`) — with full A2A traceability and post-generation fruitfulness/impact scoring (`fruitful`, `impact_score`, `applied_recommendations`, `caller_output_artifacts`, `outcome_summary`) recorded in `.maca/<task>/research_trace.json`.
  - **Model-Cutoff Awareness & Universal Tech Context:** propagates structured language, framework, version, and build-wrapper selections in `TaskContext` (`tech_context`, `model_coverage`, `version_examples`) to every agent across Stages 1–3, checks whether the active model was trained on the target version(s), and automatically injects concise official version-specific examples for planning, spec generation, coding, tests, verification, and review whenever a target version post-dates (or cannot be verified for) the active model's training cutoff.
  - **Planner Agent:** inspects the codebase using a compact AST/symbol structural repository map and creates a structured implementation plan.
  - **Spec Agent:** drafts formal technical specifications for complex tasks and manages human approval checkpoints.
  - **Coder Agent:** implements modular, typed code (`SimpleCoder` / `SpecCoder`) strictly adhering to language and framework standards.
  - **Code Completion Verifier Agent:** checks generated files against specifications in an iterative completion loop.
  - **Reviewer Agent:** audits code with line-level diff blocks for logic, syntax, and safety, looping with corrections until approved.
- **Auto-apply workflow:** updates your files directly in the current workspace.
- **Task isolation & todo tracking:** tracks step-by-step progress and continuation state inside `.maca/<task>/`.
- **Pre-flight model-aware context token budgeting:** resolves the active model's context window (querying Ollama `POST /api/show` with caching for local models and using smart defaults for Gemini/Claude), reserves completion headroom, and head+tail trims oversized prompts with explicit truncation markers and warnings to prevent silent local context truncation.
- **Robust fallbacks:** handles blocked Ollama ports, offline/mock mode, and terminal output fallback paths without breaking the experience.

---

## 🏗️ Architecture

MACA is powered by a **Google ADK 2 (`google-adk` 2.x)** resumable graph **`Workflow`** (`src/maca/adk_workflow.py`, `src/maca/agent.py`) executed via **`MacaAdkRunner`** (`src/maca/adk_runner.py`). All four coding stages, native **Human-in-the-Loop (`RequestInput`)** approval gates (workspace permissions and specification sign-off), and cyclic verification/review loops run as first-class ADK 2 workflow nodes with **`SqliteSessionService`** checkpointing (`.maca/adk_sessions.db`), **OpenTelemetry `SqliteSpanExporter`** tracing (`.maca/traces.db`), pre-flight **TokenBudgeter** protection, and **HistoryCompactor** rolling summaries.

```mermaid
flowchart LR
    User(["User Prompt\n(Console CLI or ADK Web UI)"]) --> S0["Stage 0: Intake & Routing\n(ADK HITL Permission, Intent, Complexity, Model)"]
    S0 --> S1["Stage 1: Planning & Spec\n(Clarifier, Planner, Spec + ADK HITL Approval)"]
    S1 --> S2["Stage 2: Coding & Verification\n(Coder <-> Verifier ADK Cyclic Edges)"]
    S2 --> S3["Stage 3: Review & Promotion\n(Staging, Reviewer <-> Coder Revision, Promote)"]
    S3 --> Done(["Workspace Updated\n& Task Recorded"])

    XC["ADK 2 Cross-Cutting Runtime\nWorkflow + App (ResumabilityConfig) | SqliteSessionService | SqliteSpanExporter | TokenBudgeter | WorkspaceManager"]
    S0 -.-> XC
    S1 -.-> XC
    S2 -.-> XC
    S3 -.-> XC
```

### Pipeline Stages & Active Agents

Detailed per-stage Mermaid diagrams, artifacts, and architectural invariants live in [docs/architecture.md](docs/architecture.md):

| Stage | Agents & Workflows in Play | Deep-Dive Diagram |
| :--- | :--- | :--- |
| **Stage 0: Intake, Resume & Model Routing** | `intake_permission` (ADK `RequestInput` HITL), `IntentClassifier`, `TaskStore`, `TaskClassifierAgent`, `ModelRouter`, `BackendHealthService`, `LocalModelSelector` | [View Stage 0](docs/architecture.md#stage-0-intake-resume-and-model-routing) |
| **Stage 1: Planning & Specification** | `clarify`, `plan`, `spec`, `spec_approval_hitl` (ADK `RequestInput` HITL for `MEDIUM`+), `ClarifierAgent`, `RepoSummarizer`, `PlannerAgent`, `SpecAgent` | [View Stage 1](docs/architecture.md#stage-1-planning-and-specification-planningstage) |
| **Stage 2: Coding & Completion Verification** | `coder` ↔ `verify_completion` (ADK cyclic `nudge` edge), `SimpleCoderAgent` / `SpecCoderAgent`, `CodeCompletionVerifierAgent`, `DeltaContext`, `format_compact_todo` | [View Stage 2](docs/architecture.md#stage-2-coding-and-completion-verification-codingstage) |
| **Stage 3: Pre-Review Staging, Audit & Promotion** | `stage_pre_review`, `reviewer` ↔ `coder_revision` (ADK cyclic `revise` edge), `promote_and_finalize`, `WorkspaceManager` (`.maca/<task>/staging/` & atomic promotion), `TaskStore` | [View Stage 3](docs/architecture.md#stage-3-pre-review-staging-audit-and-workspace-promotion-reviewstage) |


## 🛠️ Setup Instructions

### Prerequisites (Local Development & Runtime)

Before setting up MACA locally, ensure you have the following prerequisites:

| Prerequisite | Requirement | Notes |
| :--- | :--- | :--- |
| **[`uv`](https://docs.astral.sh/uv/)** | **Required** | Fast Python package & project manager (replaces `pip` and manages `.venv` + `uv.lock`). |
| **Python** | **3.11+** | Required by `google-adk` 2.x and `markitdown`. `uv` can automatically download and manage Python 3.11+ via `uv python install 3.11`. |
| **Git** | **Required** | Used for cloning the repository and installing `pre-commit` hooks. |
| **Ollama** | Optional (required for local LLM & E2E) | Runs local **Gemma 4** models; installed/configured automatically by `setup_gemma.sh` / `setup_gemma.ps1`. Not required for `--mock` or cloud-only runs. |
| **Cloud API Keys** | Optional | `GEMINI_API_KEY` and/or `CLAUDE_API_KEY` for medium/complex task routing (see [step 4](#4-configure-api-keys-environment-or-os-secret-storage)). |

### 1. Install and Set Up `uv`

MACA uses [`uv`](https://docs.astral.sh/uv/) with `pyproject.toml` and `uv.lock` for deterministic, fast cross-platform dependency management.

* **macOS / Linux**:
  ```sh
  # Official standalone installer
  curl -LsSf https://astral.sh/uv/install.sh | sh

  # Or install via Homebrew (macOS / Linuxbrew)
  brew install uv
  ```
  Ensure `~/.local/bin` is on your `PATH` (if not already added by the installer) and verify:
  ```sh
  export PATH="$HOME/.local/bin:$PATH"
  uv --version
  ```

* **Windows (PowerShell)**:
  ```powershell
  # Official standalone installer
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

  # Or install via WinGet / Scoop
  winget install --id=astral-sh.uv -e
  # scoop install uv
  ```
  Restart your terminal (or add `$HOME\.local\bin` to `PATH` for the current session) and verify:
  ```powershell
  $env:PATH = "$HOME\.local\bin;$env:PATH"
  uv --version
  ```

* **Optional — Install a Managed Python Version with `uv`**:
  If you do not have Python 3.9+ installed locally (or want Python 3.11 matching CI), let `uv` install it for you:
  ```sh
  uv python install 3.11
  ```

### 2. Install and Run the CLI
Use the cross-platform launcher scripts under [local/scripts](local/scripts) (which sync `.venv` from `uv.lock`, configure pre-commit hooks, run static checks, and set up Gemma on Ollama):

* **Linux / Unix (and macOS)**:
  ```sh
  ./local/scripts/install.sh
  ./local/scripts/run.sh
  ```
  > **Note:** `./local/scripts/install_mac.sh` and `./local/scripts/run_mac.sh` remain available as backwards-compatible wrappers that delegate to `install.sh` and `run.sh`.

  If you only need the Gemma/Ollama setup, use:
  ```sh
  ./local/scripts/setup_gemma.sh
  ```

* **Windows (PowerShell)**:
  ```powershell
  .\local\scripts\install.ps1
  .\local\scripts\run.ps1
  ```

  If you only need the Gemma/Ollama setup, use:
  ```powershell
  .\local\scripts\setup_gemma.ps1
  ```

* **Manual `uv` Setup (Any OS)**:
  ```sh
  # Create .venv and install MACA (editable) + dev tools from uv.lock
  uv sync --locked

  # Run MACA directly via uv
  uv run maca --help
  ```
  *(Use `uv sync --locked --no-dev` if you only want runtime dependencies without lint/test/security tools.)*

### 3. Local Model Selection (Memory-Aware Gemma 4 on Ollama)
During setup, `./local/scripts/setup_gemma.sh` (Linux / Unix) and `.\local\scripts\setup_gemma.ps1` (Windows PowerShell) automatically detect total system memory, reserve **10 GB free for the OS and other applications**, enable `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0`, and pull the best-fitting **Gemma 4** model on Ollama:

| System RAM | Available Model Budget (10 GB OS Headroom) | Selected Gemma 4 Model | Approx. Size | Context Window (`OLLAMA_NUM_CTX`) |
| :--- | :--- | :--- | :--- | :--- |
| `>= 40 GB` | `>= 30 GB` | `gemma4:26b-a4b-it-q8_0` | ~28 GB | 32K (`32768`) |
| `28–39 GB` | `18–29 GB` | `gemma4:26b` (`Q4_K_M`) | ~16 GB | 16K (`16384`) |
| `12–27 GB` | `2–17 GB` | `gemma4:e4b` | ~5 GB | 16K (`16384`) |
| `< 12 GB` | `< 2 GB` | `gemma4:e2b` | ~4 GB | 8K (`8192`) |

* **Automatic Persistence**: Both `setup_gemma.sh` and `setup_gemma.ps1` save the chosen `OLLAMA_MODEL`, `OLLAMA_NUM_CTX`, `OLLAMA_KV_CACHE_TYPE`, and `OLLAMA_FLASH_ATTENTION` settings to `~/.maca/local_model.env` (override path with `MACA_LOCAL_MODEL_CONFIG`), so `maca` automatically uses the installed model and context length at runtime.
* **Manual Overrides**:
  - **Linux / Unix** (CLI flags or environment variables):
    ```bash
    # Override via setup script flags
    ./local/scripts/setup_gemma.sh --model gemma4:e4b
    ./local/scripts/setup_gemma.sh --headroom-gb 12

    # Or override at runtime / setup via environment variables
    export OLLAMA_MODEL="gemma4:26b"
    export OLLAMA_NUM_CTX="16384"
    export MACA_OS_HEADROOM_GB="10"
    ```
  - **Windows (PowerShell)** (script parameters or environment variables):
    ```powershell
    # Override via setup script parameters
    .\local\scripts\setup_gemma.ps1 -Model "gemma4:e4b"
    .\local\scripts\setup_gemma.ps1 -HeadroomGb 12

    # Or override at runtime / setup via environment variables
    $env:OLLAMA_MODEL="gemma4:26b"
    $env:OLLAMA_NUM_CTX="16384"
    $env:MACA_OS_HEADROOM_GB="10"
    ```
  - You can also inspect or write the selection directly via Python on any OS:
    ```sh
    uv run python -m maca.local_model_selector --model gemma4:e4b --write-config
    ```

### 4. Configure API Keys (Environment or OS Secret Storage)
MACA uses Google Gemini and Anthropic Claude for medium and above tasks. For secure OS-specific credential storage instructions (Linux `secret-tool`, Windows Credential Manager, and macOS Keychain), see [docs/keys_setup.md](docs/keys_setup.md).

* **Quick Env Setup (Linux / Unix)**:
  ```bash
  export GEMINI_API_KEY="your-gemini-api-key"
  export CLAUDE_API_KEY="your-claude-api-key"
  ```

  You can optionally customize the models, request timeouts (in seconds), and pre-flight context token budget:
  ```bash
  export GEMINI_MODEL="gemini-4-hydrogen"
  export GEMINI_COMPLEX_MODEL="gemini-4-neon"
  export GEMINI_TIMEOUT_SECONDS="120"

  export CLAUDE_MODEL="claude-opus-4-8"
  export CLAUDE_TIMEOUT_SECONDS="120"

  # Model-aware pre-flight context token budgeting
  # Global override (optional; forces cap across all models, or set 0 to disable)
  export MACA_CONTEXT_TOKEN_BUDGET="16384"
  # Smart cloud context window defaults (50K guardrail; no metadata API calls)
  export MACA_GEMINI_CONTEXT_WINDOW="50000"
  export MACA_CLAUDE_CONTEXT_WINDOW="50000"
  # Fraction of context reserved for model output (clamped to 0.05..0.80, default: 0.30)
  export MACA_CONTEXT_OUTPUT_RESERVE_RATIO="0.30"
  # Toggle pre-flight token budgeting on/off (default: true)
  export MACA_CONTEXT_BUDGET_ENABLED="true"

  # Global researched knowledge cache (~/.maca/knowledge) & model cutoff override
  export MACA_KNOWLEDGE_DIR="$HOME/.maca/knowledge"
  export MACA_KNOWLEDGE_TTL_HOURS="24"
  # Optional override (YYYY-MM-DD or YYYY-MM) when testing or using custom models
  export MACA_MODEL_KNOWLEDGE_CUTOFF="2026-03-01"
  ```

* **Quick Env Setup (Windows PowerShell)**:
  ```powershell
  # Current session only
  $env:GEMINI_API_KEY="your-gemini-api-key"
  $env:CLAUDE_API_KEY="your-claude-api-key"

  # Or persist across future sessions (restart terminal afterwards)
  setx GEMINI_API_KEY "your-gemini-api-key"
  setx CLAUDE_API_KEY "your-claude-api-key"
  ```

  Optional model and timeout overrides in PowerShell:
  ```powershell
  $env:GEMINI_MODEL="gemini-4-hydrogen"
  $env:GEMINI_COMPLEX_MODEL="gemini-4-neon"
  $env:GEMINI_TIMEOUT_SECONDS="120"

  $env:CLAUDE_MODEL="claude-opus-4-8"
  $env:CLAUDE_TIMEOUT_SECONDS="120"
  ```

* **Recommended Secure Storage Examples** (see [docs/keys_setup.md](docs/keys_setup.md) for full Linux, Windows, and macOS steps):
  ```bash
  # macOS Keychain + ~/.zshenv
  security add-generic-password -a "$USER" -s "GEMINI_API_KEY" -w "your-gemini-key"
  echo 'export GEMINI_API_KEY="$(security find-generic-password -a "$USER" -s "GEMINI_API_KEY" -w 2>/dev/null)"' >> ~/.zshenv
  source ~/.zshenv
  ```
  This keeps secrets out of plain-text shell config files while making `GEMINI_API_KEY` and `CLAUDE_API_KEY` available to MACA in new sessions.

### 5. Local Build, Unit Tests & E2E Tests
Run the full CI-parity build pipeline locally (lint, format check, `mypy`, `bandit`, unit tests, Ollama readiness gate, and E2E tests):

**Linux / Unix (and macOS):**
```sh
# Full CI-parity local build (static checks + unit tests + ADK 2 evals + E2E tests)
make build
# or: ./local/scripts/build.sh

# Fast iteration without E2E tests (lint + format-check + mypy + bandit + test + eval)
make check
# or: ./local/scripts/build.sh --skip-e2e

# Launch local ADK 2 Dev Web UI or list all Makefile targets
make ui
make help

# Or run E2E tests standalone
make e2e
# or: uv run python local/scripts/validate_ollama_e2e.py
```

**Windows (PowerShell):**
```powershell
# Full CI-parity local build (static checks + unit tests + E2E tests)
.\local\scripts\build.ps1

# Fast iteration without E2E tests
.\local\scripts\build.ps1 -SkipE2E

# Or run E2E tests standalone
uv run python local/scripts/validate_ollama_e2e.py
```

> `local/scripts/validate_ollama_e2e.py` is cross-platform (Linux, macOS, and Windows). It gates on Ollama daemon health and model warmup (optionally starting `ollama serve` via `--start-server` and pulling `--model <name>` via `--pull`), runs MACA end-to-end with `MOCK_GEMMA_FALLBACK=false`, and verifies `.maca/` artifacts, syntax (`ast.parse`), and runtime behavior of the generated code. You can tune per-request Ollama timeouts with `OLLAMA_TIMEOUT_SECONDS` (default: `120`) and optionally disable thinking traces on thinking-capable models with `OLLAMA_THINK=false`. In GitHub Actions CI, static analysis, unit tests, and E2E tests run via `uv` across **Linux, Windows, and macOS** (`ci-linux.yml`, `ci-windows.yml`, `ci-macos.yml`), using official Google Gemma models from the Ollama library: `gemma4:e2b` on 16 GB Linux/Windows runners (`MACA_CI_OLLAMA_MODEL`) and `gemma2:2b-instruct-q4_K_M` on 7 GiB macOS runners (`MACA_CI_OLLAMA_MODEL_MACOS`), with optional per-OS runner overrides via `MACA_CI_OLLAMA_RUNNER`, `MACA_CI_OLLAMA_RUNNER_WINDOWS`, and `MACA_CI_OLLAMA_RUNNER_MACOS`.

### 6. Development & Static Analysis
We enforce code quality and security checks on both local builds and CI pipelines:
- **Ruff**: Code linting and formatting (auto-runs on commit).
- **Mypy**: Strict type-checking.
- **Bandit**: Security scanning for potential vulnerabilities.

The launcher install scripts (`./local/scripts/install.sh` on Linux/Unix or `.\local\scripts\install.ps1` on Windows PowerShell) handle setting these up automatically. They will:
1. Sync project and `dev` dependencies from `pyproject.toml` and `uv.lock` via `uv sync --locked`.
2. Install **pre-commit** hooks (`uv run pre-commit install`) that auto-fix code style issues on commit.
3. Run Ruff, Mypy, and Bandit audits locally. If any check fails, the build script exits with a non-zero exit code.

You can also run analysis manually via `uv run`:

**Linux / Unix:**
```sh
# Run linter checks
uv run ruff check .
uv run ruff format --check .

# Run type checker
uv run mypy src

# Run security checks
uv run bandit -c pyproject.toml -r src/

# Single full validation one-liner:
uv run python -m unittest discover -s tests -v && uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run bandit -c pyproject.toml -r src/
```

**Windows (PowerShell):**
```powershell
# Run tests and static analysis
uv run python -m unittest discover -s tests -v
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run bandit -c pyproject.toml -r src/

# Single full validation one-liner (PowerShell 7+):
uv run python -m unittest discover -s tests -v && uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run bandit -c pyproject.toml -r src/
```

---

## 💻 How to Use

### Run in Interactive REPL Mode
Launch the interactive console:

```sh
uv run maca
# Or via launcher scripts:
# ./local/scripts/run.sh        (Linux / Unix / macOS)
# .\local\scripts\run.ps1       (Windows PowerShell)
```

### Run a Single Command Task
Submit a task directly from your terminal:
```sh
uv run maca "write a simple hello world script in output.py"
```

### Force a Specific Model
Override default task routing:
```sh
uv run maca --model gemini "implement a custom tokenizer"
uv run maca --model claude "implement a custom tokenizer"
```

### Run in Mock Mode (Simulated Run)
Test the orchestrator workflow without local models or API keys:
```sh
uv run maca --mock "create an event logging class in python"
```

### Local ADK 2 Web UI (Tracing, Graph Inspection & Debugging)
MACA runs primarily as a console CLI (`uv run maca`), and also exports a standard ADK 2 `App` (`src/maca/agent.py`) so you can inspect workflow graphs, session state diffs, HITL pauses, and OpenTelemetry spans locally in the ADK 2 Dev UI:
```sh
# Launch ADK 2 local Web UI via MACA CLI (opens on http://127.0.0.1:8000)
uv run maca --ui --repo .

# Or invoke ADK CLI directly
uv run adk web src
```
OpenTelemetry spans are also recorded locally to `.maca/traces.db` (configurable via `MACA_TRACE_DB`; disable with `MACA_TELEMETRY_ENABLED=false`), and resumable ADK sessions are persisted to `.maca/adk_sessions.db`.

### Run Output Quality Evals (ADK 2 Eval Suite)
Run MACA's ADK 2 output-quality evaluation suite (`eval/maca_quality.evalset.json` + `eval/test_config.json`) to validate routing, HITL safety compliance, Python AST syntax, and `.maca/` artifact integrity against explicit pass/fail thresholds:
```sh
# Deterministic fast eval suite (runs in CI)
uv run maca-eval

# Live eval suite against local Ollama or cloud models
uv run maca-eval --live --model gemma
```

### Workspace & Website Permissions
- **Workspace paths:** The first time you run MACA in a directory, it asks for confirmation to access and modify files in that path. Once approved (`y`), MACA remembers the canonical directory path in `~/.maca/permissions.json` (override with `MACA_PERMISSIONS_FILE`) and skips the confirmation prompt on future runs in that directory.
- **Website access:** `ResearcherAgent` uses MACA's permission-gated `WebAccessTool` (backed by `httpx` and Microsoft `markitdown` on Python `>=3.10`) to access official/authoritative websites (e.g., `pypi.org`, `registry.npmjs.org`, `search.maven.org`, `docs.python.org`). MACA validates both the authoritative domain allowlist and user approval on every request and redirect hop, prompting once per domain and persisting approved domains under `approved_websites` in `~/.maca/permissions.json` (you can also pre-approve domains via `MACA_APPROVED_WEBSITES=pypi.org,registry.npmjs.org`). Subsequent accesses to approved websites do not prompt again.

### Continue a Previous Task
MACA maintains a timestamped list of tasks per working directory in `.maca/tasks.json`. To resume a previous task without re-classifying the prompt for complexity, enter `continue` in the interactive REPL or from the CLI:
```sh
maca continue
```
- MACA identifies the `continue` intent directly via `IntentClassifier` and bypasses `TaskClassifierAgent`.
- If multiple recent tasks exist within a few minutes of each other (default: 5 minutes, configurable via `MACA_CONTINUE_WINDOW_MINUTES`), MACA displays them and asks you to confirm which task to resume.
- Once confirmed, `Orchestrator.resume_task()` takes over, reusing the recorded complexity and saved `.maca/<task>/plan.md` and `.maca/<task>/spec.md` artifacts when available.
