# Multi-Agent Coding Assistant (MACA)

[![CI - Linux](https://github.com/GSSwain/multi-agent-coding-assistant/actions/workflows/ci-linux.yml/badge.svg?branch=main)](https://github.com/GSSwain/multi-agent-coding-assistant/actions/workflows/ci-linux.yml)
[![CI - Windows](https://github.com/GSSwain/multi-agent-coding-assistant/actions/workflows/ci-windows.yml/badge.svg?branch=main)](https://github.com/GSSwain/multi-agent-coding-assistant/actions/workflows/ci-windows.yml)
[![CI - macOS](https://github.com/GSSwain/multi-agent-coding-assistant/actions/workflows/ci-macos.yml/badge.svg?branch=main)](https://github.com/GSSwain/multi-agent-coding-assistant/actions/workflows/ci-macos.yml)

> [!WARNING]
> **MACA is in active ALPHA development.** Expect breaking changes and unfinished features.

MACA is a **local-first, hybrid AI coding assistant** that routes work by complexity and orchestrates planning, coding, verification, and review agents directly in your workspace. Routine tasks run locally on **Gemma 4** via Ollama, while harder tasks escalate to **Google Gemini** or **Anthropic Claude**.

## 🚀 Core Features

- **Complexity-based hybrid routing & per-subtask DAG execution:**
  - **Simple:** local **Gemma 4** via Ollama, auto-selected from host RAM (reserving 10 GB OS headroom).
  - **Medium:** Google Gemini 4 Hydrogen (`gemini-4-hydrogen`), falling back to Claude → local Gemma.
  - **Complex / Very Complex:** Anthropic Claude (`claude-opus-5-5`), falling back to Gemini 4 Neon (`gemini-4-neon`) → local Gemma.
  - **Per-subtask local-first DAG:** `SpecAgent` annotates discrete sub-tasks (`T1`, `T2`, …) with `[COMPLEXITY: ...]`, `[DEPENDS: ...]`, and `[FILES: ...]` in `spec.md` (editable during HITL approval). `TaskDAG` executes sub-tasks sequentially in topological dependency order via `SpecCoder`, keeping routine `SIMPLE` sub-tasks local on Gemma 4 with full spec context even within larger `MEDIUM`/`COMPLEX` specs.
- **9-Agent autonomous workflow with point-to-point research & mandatory QA gate:**
  - **Task Classifier** (`SIMPLE` / `MEDIUM` / `COMPLEX` / `VERY_COMPLEX`)
  - **Clarifier, Tech Discovery & Brownfield Codebase Explorer** (`TechDiscoveryAgent` caches stack info in `.maca/repo-tech.md`; `CodebaseExplorerAgent` runs read-only repo-wide symbol/keyword search, bounded file inspection, and caller/test lookup across complex multi-module brownfield repos with zero prior `.maca/` or `spec.md`, asks HITL clarifying questions on ambiguity, and requires HITL plan/spec confirmation before modifying existing code; greenfield framework Q&A uses 24h-cached `~/.maca/knowledge/` with full build-wrapper scaffolding)
  - **Researcher** (direct HTTPS lookups against allowlisted official docs/registries plus Google Search official-documentation discovery & URL following for both allowlisted deep docs and any other technology/framework via `httpx` + `markitdown` with SSRF/third-party filtering, traced in `.maca/<task>/research_trace.json`, mandatory on local LLMs via `MACA_RESEARCHER_MODE=auto|always|off`)
  - **Planner** (AST/regex repo map → `plan.md`) & **Spec** (`spec.md` + `QAEngineer` `Automated Testing Specification` + human approval gate for `MEDIUM`+)
  - **Coder** (`SimpleCoder` / `SpecCoder`) ↔ **Code Completion Verifier** (iterative completion loop)
  - **QA Engineer** (`QAEngineerAgent` writes tests, can request Coder testability revisions, consults `Researcher` for testing best practices/commands, and executes isolated subprocess compile + build + test checks in `.maca/<task>/test_report.md` before Reviewer is ever engaged)
  - **Reviewer** (audits both source and test code in `.maca/<task>/staging/` ↔ revision + QA re-verification loop → atomic workspace promotion)
- **Structured control & triage schemas (Pydantic + ADK):** classification, intent detection, completion verification, QA failure triage, DAG simplification, and review verdicts use Pydantic v2 `input_schema`/`output_schema` contracts forwarded natively to Ollama (`format`), Gemini (`responseSchema`), and Claude (`output_config`), while full-file code and test generation stays in raw unescaped `[FILE: path]` blocks.
- **Modular stack-aware skills & cutoff awareness:** dynamically loads language/framework guidance (`src/maca/tech_skills/` for Python, Go, Java/Kotlin/Spring Boot, Node/TS, and Rust) per detected stack and agent role, compares both greenfield and detected brownfield versions against the active model's training cutoff, injects concise version-specific official examples when post-cutoff, compacts older conversation turns, and enforces head+tail context budgets via Ollama `/api/show` and configurable cloud windows.
- **Resilience & safety:** sandboxed read/write boundaries, pre-review staging, dry-run fallback on read-only paths, and mid-task interrupt (`Ctrl+C`) pause/refine/stop support (`TaskRefinerAgent` analyzes `plan.md`/`spec.md` unified diffs and user instructions to understand the delta and intent, double-checks with the user when needed, applies targeted updates, or stops with either saved WIP + resume command or full WIP cleanup).

---

## 🏗️ Architecture

MACA runs a resumable multi-stage workflow ([adk_workflow.py](src/maca/adk_workflow.py), [adk_runner.py](src/maca/adk_runner.py)) with interactive terminal approval gates, SQLite session checkpointing (`.maca/adk_sessions.db`), and local OpenTelemetry tracing (`.maca/traces.db`).

```mermaid
%%{init: {'c4': {'c4ShapeMargin': 65, 'c4ShapePadding': 14, 'messageFontSize': 12}}}%%
C4Context
    title MACA — System Context

    Person(dev, "Developer", "Submits tasks and<br/>approves changes")

    Boundary(local, "Local Machine (Default)") {
        System_Ext(workspace, "Workspace & ~/.maca/", "Git repo, SQLite,<br/>staging & cache")
        System(maca, "MACA", "Local-first coding<br/>CLI & REPL")
        System_Ext(ollama, "Local LLM", "Ollama Gemma 4<br/>default & fallback")
    }

    Boundary(remote, "Optional Cloud & Web") {
        System_Ext(cloud, "Cloud LLMs", "Gemini 4 & Claude<br/>complex tasks")
        System_Ext(registries, "Official Docs", "PyPI, npm, Maven,<br/>endoflife.date")
    }

    Rel(dev, maca, "TTY")
    Rel(maca, workspace, "I/O")
    Rel(maca, ollama, "Local")
    Rel(maca, cloud, "Cloud")
    Rel(maca, registries, "Docs")

    UpdateRelStyle(dev, maca, $offsetX="20", $offsetY="-10")
    UpdateRelStyle(maca, workspace, $offsetX="0", $offsetY="-16")
    UpdateRelStyle(maca, ollama, $offsetX="0", $offsetY="-16")
    UpdateRelStyle(maca, cloud, $offsetX="-20", $offsetY="-10")
    UpdateRelStyle(maca, registries, $offsetX="24", $offsetY="0")
    UpdateLayoutConfig($c4ShapeInRow="3", $c4BoundaryInRow="1")
```

### Pipeline Stages

Detailed system container and per-stage architecture diagrams live in [docs/architecture.md](docs/architecture.md):

| Stage | Key Agents & Services | Deep-Dive |
| :--- | :--- | :--- |
| **Stage 0: Intake, Resume & Routing** | Workspace Permission Gate, `IntentClassifier`, `TaskStore`, `TaskClassifierAgent`, `ModelRouter`, `BackendHealthService`, `LocalModelSelector` | [Stage 0](docs/architecture.md#stage-0-intake-resume-and-model-routing) |
| **Stage 1: Planning & Specification** | `TechDiscoveryAgent`, `ClarifierAgent`, `ResearcherAgent`, `RepoSummarizer`, `PlannerAgent`, `SpecAgent`, `QAEngineerAgent` (test plan), Spec Approval Gate | [Stage 1](docs/architecture.md#stage-1-planning-and-specification-planningstage) |
| **Stage 2: Coding, Verification & QA Gate** | `TaskDAG` (`maca.task_dag`), `SimpleCoderAgent` / `SpecCoderAgent`, `CodeCompletionVerifierAgent`, `QAEngineerAgent`, `test_runner` (isolated compile/build/test), `ResearcherAgent` | [Stage 2](docs/architecture.md#stage-2-coding-verification-and-qa-buildtest-gate-codingstage--qastage) |
| **Stage 3: Review & Promotion** | Pre-Review Staging, `ReviewerAgent`, Collaborative Rebuttal & `ResearcherAgent` Tie-Breaker (`maca.review_rebuttal`), Coder Revision Loop, `WorkspaceManager` (`.maca/<task>/staging/` & atomic promotion), `TaskStore` | [Stage 3](docs/architecture.md#stage-3-pre-review-staging-audit-and-workspace-promotion-reviewstage) |

---

## 🛠️ Setup

### Prerequisites

| Prerequisite | Requirement | Notes |
| :--- | :--- | :--- |
| **[`uv`](https://docs.astral.sh/uv/)** | **Required** | Manages `.venv` and `uv.lock`. |
| **Python** | **3.11+** | Installable via `uv python install 3.11`. |
| **Git** | **Required** | Repository cloning and `pre-commit` hooks. |
| **Ollama** | Optional (local LLM & E2E) | Auto-configured by `setup_local_llm.sh` / `setup_local_llm.ps1`. |
| **API Keys** | Optional | `GEMINI_API_KEY` and/or `CLAUDE_API_KEY` for cloud routing. |

### 1. Install `uv`

- **macOS / Linux:** `curl -LsSf https://astral.sh/uv/install.sh | sh` (or `brew install uv`)
- **Windows (PowerShell):** `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"` (or `winget install --id=astral-sh.uv -e`)
- **Managed Python 3.11+ (optional):** `uv python install 3.11`

### 2. Install & Run

Use [local/scripts](local/scripts) to sync `.venv`, install `pre-commit`, run checks, and configure Ollama/Gemma:

- **Linux / macOS:** `./local/scripts/install.sh && ./local/scripts/run.sh` (Local LLM only: `./local/scripts/setup_local_llm.sh`, or family wrappers `setup_gemma.sh` / `setup_qwen.sh` / `setup_phi.sh`)
- **Windows (PowerShell):** `.\local\scripts\install.ps1; .\local\scripts\run.ps1` (Local LLM only: `.\local\scripts\setup_local_llm.ps1`, or family wrappers `setup_gemma.ps1` / `setup_qwen.ps1` / `setup_phi.ps1`)
- **Manual `uv` (any OS):** `uv sync --locked` (or `--no-dev`) then `uv run maca --help`

### 2b. Run with Docker — Choose Dev Container or Host-Bridge (`amd64` & `arm64`)

Run MACA in a multi-arch container (`ghcr.io/gsswain/maca-ai:latest`, supporting `linux/amd64` and `linux/arm64`) with your current working directory mapped to `/workspace`. Choose the launcher script that fits your workflow:

- **1. Dev Container mode (recommended — zero host code execution):**
  - **Linux / macOS:** `./local/scripts/maca-docker-devcontainer.sh --workspace "$(pwd)"` (supports `--stack java|maven|node|python|go|rust`, `--devcontainer <container>`, `--compose-ollama`, `--build`)
  - **Windows (PowerShell):** `.\local\scripts\maca-docker-devcontainer.ps1 -Workspace (Get-Location).Path` (supports `-Stack java`, `-DevContainer <container>`, `-ComposeOllama`, `-Build`)
  - Resolution order: (1) explicit `--devcontainer <container>`, (2) an already-running Dev Container for the workspace (`devcontainer.local_folder` label), (3) the project's `.devcontainer/devcontainer.json` or `.devcontainer.json` (via `devcontainer up` when `@devcontainers/cli` is installed, or by directly honoring its declared `"image"` / `"build.dockerfile"` when not), and (4) only if the workspace has no Dev Container config yet, an ephemeral locked-down Dev Container (`--cap-drop=ALL`, `no-new-privileges`, `--pids-limit=512`, isolated named tool-cache volumes) selected via [devcontainer_selector.py](src/maca/devcontainer_selector.py) (local Ollama LLM constrained to an official multi-arch image allowlist, with deterministic heuristic fallback and `--no-llm-detect` option). Allowlisted build/test calls are mediated via a per-session authenticated loopback bridge (mounted read-only secret token file) without mounting `/var/run/docker.sock` into MACA.
- **2. Hardened Host-Bridge mode (run your host-installed toolchains):**
  - **Linux / macOS:** `./local/scripts/maca-docker-host.sh --workspace "$(pwd)"` (supports `--compose-ollama`, `--build`, `--no-host-sandbox`)
  - **Windows (PowerShell):** `.\local\scripts\maca-docker-host.ps1 -Workspace (Get-Location).Path` (supports `-ComposeOllama`, `-Build`)
  - Runs allowlisted host toolchains (`java`, `gradle`, `mvn`, `node`, `npm`, `go`, `cargo`, `python`, `uv`, etc.) with defense-in-depth guardrails: subcommand validation (blocks `python -c`, `node -e`, `npm -g`), isolated per-workspace tool caches, Gradle `--no-daemon`, `npm --ignore-scripts`, mounted read-only token file, and macOS `sandbox-exec` filesystem write-jail + sensitive directory read deny (`~/.ssh`, `~/.aws`, `~/.gnupg`, Keychains).
- **Docker Compose quickstart (MACA + containerized Ollama + automatic model pull):**
  ```sh
  MACA_WORKSPACE="$(pwd)" docker compose run --rm maca
  # macOS Apple Silicon (reuse native Metal GPU Ollama on host):
  MACA_WORKSPACE="$(pwd)" docker compose -f docker-compose.yml -f docker-compose.host-ollama.yml run --rm --no-deps maca
  # Linux / WSL2 with NVIDIA GPU:
  MACA_WORKSPACE="$(pwd)" docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm maca
  ```
- **VS Code / Dev Containers:** Open the repo directly with [.devcontainer/devcontainer.json](.devcontainer/devcontainer.json).
- **Host RAM forwarding:** Both launchers detect true host RAM (`MACA_HOST_MEMORY_GB`) when connecting to host Ollama (`host.docker.internal`) so Docker Desktop's Linux VM memory limit does not downgrade `--model local` selection.

### 3. Memory-Aware Local Gemma 4 Selection

`setup_local_llm.sh` / `setup_local_llm.ps1` detect host RAM via `src/maca/local_model_selector.py`, enable `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0`, select the optimal local open-weight model and scaled context length (minimum `16384`), and save settings to `~/.maca/local_model.env` (`MACA_LOCAL_MODEL_CONFIG`). Default Gemma 4 `Q4_K_M` tiers:

The setup scripts report the CI-pinned Ollama version and the detected local version. They reuse a working local installation and never update it; if no usable installation or running service exists, they install the CI-pinned version. Update an existing local Ollama installation manually from the [official downloads page](https://ollama.com/download) using the instructions for your OS, then rerun the setup script. Local and CI versions may differ.

| System RAM | Selected Model (`Q4_K_M`) | `OLLAMA_NUM_CTX` | Notes |
| :--- | :--- | :--- | :--- |
| `> 36 GB` | `gemma4:31b-it-q4_K_M` | `131072` | 31B dense (128K context) |
| `> 24 GB` to `36 GB` | `gemma4:26b-a4b-it-q4_K_M` | `65536` | 26B-A4B MoE (64K context) |
| `> 10 GB` to `24 GB` | `gemma4:12b-it-q4_K_M` | `32768` | 12B workstation (32K context) |
| `8 GB` to `10 GB` | `gemma4:e4b-it-q4_K_M` | `16384` | E4B edge (16K context) |
| `6 GB` to `< 8 GB` | `gemma4:e2b-it-q4_K_M` | `16384` | E2B edge (16K context) |
| `< 6 GB` | *(not supported)* | — | Refuses local run; recommends a machine with >= 8 GB RAM |

Override via flags (`./local/scripts/setup_local_llm.sh --family qwen --headroom-gb 12`, `./local/scripts/setup_gemma.sh`, `./local/scripts/setup_qwen.sh`, `./local/scripts/setup_phi.sh`, `.\local\scripts\setup_local_llm.ps1 -Family phi -HeadroomGb 12`, `.\local\scripts\setup_gemma.ps1`, `.\local\scripts\setup_qwen.ps1`, `.\local\scripts\setup_phi.ps1`), env vars (`OLLAMA_MODEL`, `MACA_LOCAL_MODEL_FAMILY`, `MACA_PROBE_INSTALLED_MODELS`, `OLLAMA_NUM_CTX`, `MACA_OS_HEADROOM_GB`), or `uv run python -m maca.local_model_selector --family phi --write-config` (supports `auto`, `gemma`, `qwen` including `qwen4:35b-a3b`/`qwen3.8`/`qwen3.6`/`qwen3.5`/`qwen3-coder`, and `phi` including `phi4-reasoning:14b-plus-q4_K_M`/`phi4-reasoning:14b-q4_K_M`/`phi4:14b-q4_K_M`/`phi4-mini-reasoning:3.8b-q4_K_M`/`phi4-mini:3.8b-q4_K_M`, plus `--probe-installed` to pick the best already-pulled local model).

### 4. Configure API Keys & Runtime Settings

For OS secret-storage instructions (Linux `secret-tool`, Windows Credential Manager, macOS Keychain), see [docs/keys_setup.md](docs/keys_setup.md).

```sh
# Required only for cloud routing (PowerShell: $env:GEMINI_API_KEY="..." or setx)
export GEMINI_API_KEY="your-gemini-api-key"
export CLAUDE_API_KEY="your-claude-api-key"

# Optional model, timeout, token budget, and knowledge cache overrides
export GEMINI_MODEL="gemini-4-hydrogen"
export GEMINI_COMPLEX_MODEL="gemini-4-neon"
export GEMINI_TIMEOUT_SECONDS="120"
export CLAUDE_MODEL="claude-opus-5-5"
export CLAUDE_TIMEOUT_SECONDS="120"
export MACA_CONTEXT_TOKEN_BUDGET="16384"            # Optional global cap (0 disables)
export MACA_GEMINI_CONTEXT_WINDOW="50000"
export MACA_CLAUDE_CONTEXT_WINDOW="50000"
export MACA_CONTEXT_OUTPUT_RESERVE_RATIO="0.30"     # Clamped 0.05..0.80
export MACA_CONTEXT_BUDGET_ENABLED="true"
export MACA_ADAPTIVE_THINKING="true"                # Per-call Ollama thinking (false/low/medium/high)
export OLLAMA_THINK=""                              # Optional global override (false|true|low|medium|high)
export MACA_LLM_TEMPERATURE="0.1"                   # Default sampling temperature across Ollama, Gemini, Claude
export MACA_KNOWLEDGE_DIR="$HOME/.maca/knowledge"
export MACA_KNOWLEDGE_TTL_HOURS="24"
export MACA_MODEL_KNOWLEDGE_CUTOFF="2026-03-01"     # Optional override
export GOOGLE_SEARCH_API_KEY="your-google-cse-key"  # Optional Google Programmable Search API key for official docs
export GOOGLE_SEARCH_CX="your-search-engine-id"     # Optional Google Programmable Search Engine ID (falls back to GEMINI_API_KEY Google Search grounding)
export MACA_RESEARCHER_GOOGLE_SEARCH_ENABLED="true" # Enable Google Search official-docs discovery & URL following
```

### 5. Local Build, Tests & Static Analysis

MACA enforces **Ruff** (lint + format via `pre-commit`), **Mypy**, **Bandit**, **unittest**, **output quality evals**, and **live Ollama E2E** locally and in GitHub Actions on Linux, Windows, and Intel macOS (`macos-15-intel`). All three OS jobs retain the real E2E gate using Gemma 4 E4B Q4_0 4-bit `gemma4:e4b-it-qat`; model and runner labels are configurable via the `MACA_CI_OLLAMA_MODEL*` and `MACA_CI_OLLAMA_RUNNER*` repository variables. The shared Ollama release pin is `.github/ollama-version`; CI and local setup scripts read it. Local setup reports the CI pin and detected local version, reuses a working Ollama installation without updating it, and installs the pin only when no usable local installation or running service exists. Update local Ollama manually from [ollama.com/download](https://ollama.com/download). The weekly `Update Ollama version` workflow checks upstream each Monday and opens a PR when a newer stable release exists. It runs Linux, macOS, and Windows CI against the PR and squash-merges it only when all three pass; it can also be started manually. Binary caches are OS-specific, while the model cache is shared across OSes to avoid tripling its cache footprint. Cache misses fall back to downloading the pinned binary and pulling the model, so caches only improve speed and are not required for correctness. Warm runners with the pinned Ollama version and model already available skip redundant installation and model downloads. Superseded PR runs are cancelled, and E2E logs report timings for Ollama readiness, model check/pull, model warmup, and MACA generation. Each E2E job is bounded to 35 minutes, with MACA generation limited to 25 minutes. CI sets `OLLAMA_TIMEOUT_SECONDS=300` and ties `OLLAMA_TIMEOUT_NO_THINK` to it, giving no-thinking requests the same 300-second allowance instead of their 180-second default.

All tasks are defined once in [pyproject.toml](pyproject.toml) via [`poethepoet`](https://poethepoet.natn.io/) (installed automatically by `uv sync`) and run identically on **Linux, macOS, and Windows**:

```sh
# Identical on Linux, macOS, and Windows (no make or extra tools required)
uv run poe build                                     # Full CI-parity (check + live Ollama E2E)
uv run poe check                                     # Fast loop (lint, format, mypy, bandit, test, eval)
uv run poe format                                    # Auto-format and fix import order
uv run poe clean                                     # Remove local cache directories
uv run poe --help                                    # List all tasks
```

Standalone E2E runner (`local/scripts/validate_ollama_e2e.py`, supports `--start-server`, `--model`, `--pull`, `--gate-only`, `OLLAMA_TIMEOUT_SECONDS=120`, `OLLAMA_THINK=false`):
```sh
uv run poe e2e                                       # Readiness gate + live E2E
uv run poe e2e --model gemma4:e4b --pull             # Target a specific Ollama model
```

Nightly regression test suite ([.github/workflows/nightly-e2e.yml](.github/workflows/nightly-e2e.yml) / [local/scripts/run_nightly_e2e.py](local/scripts/run_nightly_e2e.py)) runs automatically every night (`0 2 * * *` UTC) on **Ubuntu (`ubuntu-latest`)** and via manual `workflow_dispatch` across **Gemma** (`gemma4:*`), **Qwen** (`qwen4:*` / `qwen3*`), and **Microsoft Phi** (`phi4*` explicit `Q4_K_M` tags) using checked-in prompts and fixtures in [eval/nightly/scenarios.json](eval/nightly/scenarios.json) and [eval/nightly/fixtures/brownfield_commerce](eval/nightly/fixtures/brownfield_commerce) (`new_project`, `modify_brownfield`, `continue_resume`, `interrupt_refine_resume`, bounded to 30 minutes per model job), publishing a `$GITHUB_STEP_SUMMARY` matrix and uploading `.maca/` diagnostics:
```sh
uv run poe nightly-e2e                               # Run all 4 scenarios on default Gemma Q4_K_M
uv run poe nightly-e2e --family qwen --scenarios new_project,modify_brownfield --pull
uv run poe nightly-e2e --family phi --model phi4-mini:3.8b-q4_K_M --scenarios all --pull
```

*(Shell wrappers `./local/scripts/build.sh [--skip-e2e]` and `.\local\scripts\build.ps1 [-SkipE2E]` remain available and delegate directly to `uv run poe`.)*

---

## 💻 Usage

```sh
uv run maca                                                     # Interactive REPL
uv run maca "write a hello world script in output.py"           # Single task
uv run maca --model local "implement a custom tokenizer"        # Auto-select latest best local Ollama model
uv run maca --model qwen4:35b-a3b "implement a custom tokenizer" # Select any specific Ollama <model>:<tag> (or family: gemma|qwen|phi)
uv run maca --model gemini "implement a custom tokenizer"       # Override model (local|gemma|qwen|phi|gemini|claude|<model>:<tag>)
uv run maca continue                                            # Browse all previous conversations (10 per page) & resume
uv run maca continue <task_id>                                  # Resume a specific conversation directly by ID
uv run maca --resume <task_id>                                  # Resume a specific conversation directly by ID flag
uv run maca --clean                                             # Prune .maca/ task artifacts
uv run maca-eval                                                # Live output quality evals (local Gemma by default)
uv run maca-eval --model gemini                                 # Live output quality evals on Gemini
```

- **Tracing, Usage & Sessions:** Resumable sessions persist in `.maca/adk_sessions.db`; OpenTelemetry spans (including token usage attributes) record to `.maca/traces.db` (`MACA_TRACE_DB`, disable with `MACA_TELEMETRY_ENABLED=false`). Per-agent token counts, per-attempt timings, and stage-level execution summaries are persisted in `.maca/<task>/task.json` & `.maca/<task>/progress.md` and printed in the CLI at task completion or failure.
- **Permissions:** Workspace write approvals persist in `~/.maca/permissions.json` (`MACA_PERMISSIONS_FILE`). Allowlisted official docs and package registries are accessed automatically over HTTPS without prompting.
- **Conversation resume & pagination:** `maca continue` (or `/resume` in the REPL) lists **all** previous conversations in reverse chronological order (paginated 10 at a time, with `n`/`p` navigation and no 5-minute cutoff) and lets you resume by row number or ID. Pass an ID directly via `maca continue <task_id>`, `maca resume <task_id>`, or `maca --resume <task_id>`. Resuming from `qa_passed` / `staged` skips directly to Reviewer without re-running completed verification or QA gates. Whenever a task is paused, terminated/killed (`Ctrl+C`, `SIGTERM`/`SIGHUP`), or fails, MACA prints the exact resume command (`maca --resume <task_id>`).
- **Transient timeout auto-recovery:** When a transient LLM timeout or transport error occurs (such as an Ollama socket read timeout or HTTP 429/5xx), MACA automatically retries/resumes from the last persisted checkpoint with progressive backoff and a temporary Ollama timeout bump (`MACA_AUTO_RESUME_MAX_RETRIES=2`, `MACA_AUTO_RESUME_BACKOFF_SECONDS=3.0`, `MACA_AUTO_RESUME_TIMEOUT_STEP_SECONDS=60.0`), recording each event in `progress.md` and `task.json` while failing fast on permanent auth/config errors.
