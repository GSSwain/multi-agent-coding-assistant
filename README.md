# Swainiti

[![CI - Linux](https://github.com/GSSwain/swainiti/actions/workflows/ci-linux.yml/badge.svg?branch=main)](https://github.com/GSSwain/swainiti/actions/workflows/ci-linux.yml)
[![CI - Windows](https://github.com/GSSwain/swainiti/actions/workflows/ci-windows.yml/badge.svg?branch=main)](https://github.com/GSSwain/swainiti/actions/workflows/ci-windows.yml)
[![CI - macOS](https://github.com/GSSwain/swainiti/actions/workflows/ci-macos.yml/badge.svg?branch=main)](https://github.com/GSSwain/swainiti/actions/workflows/ci-macos.yml)

> [!WARNING]
> **Swainiti is in active ALPHA development.** Expect breaking changes and unfinished features.

> [!NOTE]
> **Formerly MACA:** This project has been renamed from **MACA** (`maca-ai`, `multi-agent-coding-assistant`) to **Swainiti** (`swainiti`, CLI command `swainiti`). Full user documentation lives at **[gsswain.com/swainiti-docs](https://gsswain.com/swainiti-docs/)**.

Swainiti is a **local-first, hybrid AI coding assistant** that routes work by complexity and orchestrates planning, coding, verification, and review agents directly in your workspace. Routine tasks run locally via **Ollama** across 8 open-weight model families (**Gemma 4** default, **Qwen**, **Phi-4**, **OpenAI gpt-oss**, **IBM Granite 4**, **Meta Llama**, **DeepSeek**, and **Mistral / Devstral**), while harder tasks escalate to **Google Gemini** or **Anthropic Claude**.

## 🚀 Core Features

- **Complexity-based hybrid routing & per-subtask DAG execution:**
  - **Simple:** local **Gemma 4** via Ollama, auto-selected from host RAM (reserving 10 GB OS headroom).
  - **Medium:** Google Gemini 4 Hydrogen (`gemini-4-hydrogen`), falling back to Claude → local Gemma.
  - **Complex / Very Complex:** Anthropic Claude (`claude-opus-5-5`), falling back to Gemini 4 Neon (`gemini-4-neon`) → local Gemma.
  - **Per-subtask local-first DAG:** `SpecAgent` annotates discrete sub-tasks (`T1`, `T2`, …) with `[COMPLEXITY: ...]`, `[DEPENDS: ...]`, and `[FILES: ...]` in `spec.md` (editable during HITL approval). `TaskDAG` executes sub-tasks sequentially in topological dependency order via `SpecCoder`, keeping routine `SIMPLE` sub-tasks local on Gemma 4 with full spec context even within larger `MEDIUM`/`COMPLEX` specs.
- **9-Agent autonomous workflow with point-to-point research & mandatory QA gate:**
  - **Task Classifier** (`SIMPLE` / `MEDIUM` / `COMPLEX` / `VERY_COMPLEX`)
  - **Clarifier, Tech Discovery & Brownfield Codebase Explorer** (`TechDiscoveryAgent` caches stack info in `.swainiti/repo-tech.md`; `CodebaseExplorerAgent` runs read-only repo-wide symbol/keyword search, bounded file inspection, and caller/test lookup across complex multi-module brownfield repos with zero prior `.swainiti/` or `spec.md`, asks HITL clarifying questions on ambiguity, and requires HITL plan/spec confirmation before modifying existing code; `ClarifierAgent` handles both greenfield framework Q&A using 24h-cached `~/.swainiti/knowledge/` and lightweight functional requirements/contract clarification across greenfield and brownfield tasks — skipping silently when unambiguous, asking at most 1–3 high-signal questions with repo-grounded safe defaults when ambiguous, and persisting resolved decisions/preserved contracts in `TaskContext.clarified_requirements`)
  - **Researcher** (direct HTTPS lookups against allowlisted official docs/registries plus Google Search official-documentation discovery & URL following for both allowlisted deep docs and any other technology/framework via `httpx` + `markitdown` with SSRF/third-party filtering, traced in `.swainiti/<task>/research_trace.json`, mandatory on local LLMs via `SWAINITI_RESEARCHER_MODE=auto|always|off`)
  - **Planner** (AST/regex repo map → `plan.md`) & **Spec** (`spec.md` + `QAEngineer` `Automated Testing Specification` + human approval gate for `MEDIUM`+)
  - **Coder** (`SimpleCoder` / `SpecCoder`) ↔ **Code Completion Verifier** (iterative completion loop)
  - **QA Engineer** (`QAEngineerAgent` writes tests, can request Coder testability revisions, consults `Researcher` for testing best practices/commands, and executes isolated subprocess compile + build + test checks in `.swainiti/<task>/test_report.md` before Reviewer is ever engaged)
  - **Reviewer** (audits both source and test code in `.swainiti/<task>/staging/` ↔ revision + QA re-verification loop → atomic workspace promotion)
- **Structured control & triage schemas (Pydantic + ADK):** classification, intent detection, completion verification, QA failure triage, DAG simplification, and review verdicts use Pydantic v2 `input_schema`/`output_schema` contracts forwarded natively to Ollama (`format`), Gemini (`responseSchema`), and Claude (`output_config`), while full-file code and test generation stays in raw unescaped `[FILE: path]` blocks.
- **Modular stack-aware skills & cutoff awareness:** dynamically loads language/framework guidance (`src/swainiti/tech_skills/` for Python, Go, Java/Kotlin/Spring Boot, Node/TS, and Rust) per detected stack and agent role, compares both greenfield and detected brownfield versions against the active model's training cutoff, injects concise version-specific official examples when post-cutoff, compacts older conversation turns, and enforces head+tail context budgets via Ollama `/api/show` and configurable cloud windows.
- **Progress reporting modes (`--progress summarized|verbose`):** keep track of long-running multi-agent runs in either **`verbose`** mode (default: full plans, specs, reports, tables, rationale, and stage updates) or **`summarized`** mode (`--summarized` / `--progress summarized`: concise single-line stage updates, decision rationale, blockers/retries/plan changes, and final completion summary distinguishing completed, skipped, and blocked work). Configure via `SWAINITI_PROGRESS_MODE` or switch live with `/progress <summarized|verbose>`.
- **Resilience & safety:** sandboxed read/write boundaries, pre-review staging, dry-run fallback on read-only paths, and mid-task interrupt (`Ctrl+C`) pause/refine/stop support (`TaskRefinerAgent` analyzes `plan.md`/`spec.md` unified diffs and user instructions to understand the delta and intent, double-checks with the user when needed, applies targeted updates, or stops with either saved WIP + resume command or full WIP cleanup).

---

## 🏗️ Architecture

Swainiti runs a resumable multi-stage workflow ([adk_workflow.py](src/swainiti/adk_workflow.py), [adk_runner.py](src/swainiti/adk_runner.py)) with interactive terminal approval gates, SQLite session checkpointing (`.swainiti/adk_sessions.db`), and local OpenTelemetry tracing (`.swainiti/traces.db`).

```mermaid
%%{init: {'c4': {'c4ShapeMargin': 65, 'c4ShapePadding': 14, 'messageFontSize': 12}}}%%
C4Context
    title Swainiti — System Context

    Person(dev, "Developer", "Submits tasks and<br/>approves changes")

    Boundary(local, "Local Machine (Default)") {
        System_Ext(workspace, "Workspace & ~/.swainiti/", "Git repo, SQLite,<br/>staging & cache")
        System(swainiti, "Swainiti", "Local-first coding<br/>CLI & REPL")
        System_Ext(ollama, "Local LLM", "Ollama Gemma 4<br/>default & fallback")
    }

    Boundary(remote, "Optional Cloud & Web") {
        System_Ext(cloud, "Cloud LLMs", "Gemini 4 & Claude<br/>complex tasks")
        System_Ext(registries, "Official Docs", "PyPI, npm, Maven,<br/>endoflife.date")
    }

    Rel(dev, swainiti, "TTY")
    Rel(swainiti, workspace, "I/O")
    Rel(swainiti, ollama, "Local")
    Rel(swainiti, cloud, "Cloud")
    Rel(swainiti, registries, "Docs")

    UpdateRelStyle(dev, swainiti, $offsetX="20", $offsetY="-10")
    UpdateRelStyle(swainiti, workspace, $offsetX="0", $offsetY="-16")
    UpdateRelStyle(swainiti, ollama, $offsetX="0", $offsetY="-16")
    UpdateRelStyle(swainiti, cloud, $offsetX="-20", $offsetY="-10")
    UpdateRelStyle(swainiti, registries, $offsetX="24", $offsetY="0")
    UpdateLayoutConfig($c4ShapeInRow="3", $c4BoundaryInRow="1")
```

### Pipeline Stages

Detailed system container and per-stage architecture diagrams live in [docs/architecture.md](docs/architecture.md):

| Stage | Key Agents & Services | Deep-Dive |
| :--- | :--- | :--- |
| **Stage 0: Intake, Resume & Routing** | Workspace Permission Gate, `IntentClassifier`, `TaskStore`, `TaskClassifierAgent`, `ModelRouter`, `BackendHealthService`, `LocalModelSelector` | [Stage 0](docs/architecture.md#stage-0-intake-resume-and-model-routing) |
| **Stage 1: Planning & Specification** | `TechDiscoveryAgent`, `ClarifierAgent`, `ResearcherAgent`, `RepoSummarizer`, `PlannerAgent`, `SpecAgent`, `QAEngineerAgent` (test plan), Spec Approval Gate | [Stage 1](docs/architecture.md#stage-1-planning-and-specification-planningstage) |
| **Stage 2: Coding, Verification & QA Gate** | `TaskDAG` (`swainiti.task_dag`), `SimpleCoderAgent` / `SpecCoderAgent`, `CodeCompletionVerifierAgent`, `QAEngineerAgent`, `test_runner` (isolated compile/build/test), `ResearcherAgent` | [Stage 2](docs/architecture.md#stage-2-coding-verification-and-qa-buildtest-gate-codingstage--qastage) |
| **Stage 3: Review & Promotion** | Pre-Review Staging, `ReviewerAgent`, Collaborative Rebuttal & `ResearcherAgent` Tie-Breaker (`swainiti.review_rebuttal`), Coder Revision Loop, `WorkspaceManager` (`.swainiti/<task>/staging/` & atomic promotion), `TaskStore` | [Stage 3](docs/architecture.md#stage-3-pre-review-staging-audit-and-workspace-promotion-reviewstage) |

---

## 🛠️ Setup

### Prerequisites

| Prerequisite | Requirement | Notes |
| :--- | :--- | :--- |
| **[`uv`](https://docs.astral.sh/uv/)** | **Required** | Manages `.venv` and `uv.lock`. |
| **Python** | **3.11.5+** | Installable via `uv python install 3.11`. |
| **Git** | **Required** | Repository cloning and `pre-commit` hooks. |
| **Ollama** | Optional (local LLM & E2E) | Auto-configured by `setup_local_llm.sh` / `setup_local_llm.ps1`. |
| **API Keys** | Optional | `GEMINI_API_KEY` and/or `CLAUDE_API_KEY` for cloud routing. |

### 1. Install `uv`

- **macOS / Linux:** `curl -LsSf https://astral.sh/uv/install.sh | sh` (or `brew install uv`)
- **Windows (PowerShell):** `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"` (or `winget install --id=astral-sh.uv -e`)
- **Managed Python 3.11.5+ (optional):** `uv python install 3.11`

### 2. Install & Run

Use [local/scripts](local/scripts) to sync `.venv`, install `pre-commit`, run checks, and configure Ollama/Gemma:

- **Linux / macOS:** `./local/scripts/install.sh && ./local/scripts/run.sh` (Local LLM only: `./local/scripts/setup_local_llm.sh`, or family wrappers `setup_gemma.sh` / `setup_qwen.sh` / `setup_phi.sh` / `setup_gpt_oss.sh` / `setup_granite.sh` / `setup_llama.sh` / `setup_deepseek.sh` / `setup_mistral.sh`)
- **Windows (PowerShell):** `.\local\scripts\install.ps1; .\local\scripts\run.ps1` (Local LLM only: `.\local\scripts\setup_local_llm.ps1`, or family wrappers `setup_gemma.ps1` / `setup_qwen.ps1` / `setup_phi.ps1` / `setup_gpt_oss.ps1` / `setup_granite.ps1` / `setup_llama.ps1` / `setup_deepseek.ps1` / `setup_mistral.ps1`)
- **Manual `uv` (any OS):** `uv sync --locked` (or `--no-dev`) then `uv run swainiti --help`

### 3. Memory-Aware Multi-Family Local Model Selection

`setup_local_llm.sh` / `setup_local_llm.ps1` detect host RAM via `src/swainiti/local_model_selector.py`, enable `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0`, persist those tuning variables for OS-managed Ollama services (`launchctl setenv` on macOS, Windows `User` environment variables, and non-destructive `systemd` drop-in guidance on Linux — warning with restart instructions if an already-running Ollama daemon needs a restart without force-killing it), select the optimal local open-weight model and scaled context length (minimum `16384`), and save settings to `~/.swainiti/local_model.env` (`SWAINITI_LOCAL_MODEL_CONFIG`).

The setup scripts report the CI-pinned Ollama version and the detected local version. They reuse a working local installation and never update it; if no usable installation or running service exists, they install the CI-pinned version. Update an existing local Ollama installation manually from the [official downloads page](https://ollama.com/download) using the instructions for your OS, then rerun the setup script. Local and CI versions may differ.

**Default Gemma 4 (`Q4_K_M`) RAM Tiers:**

| System RAM | Selected Model (`Q4_K_M`) | `OLLAMA_NUM_CTX` | Notes |
| :--- | :--- | :--- | :--- |
| `> 36 GB` | `gemma4:31b-it-q4_K_M` | `131072` | 31B dense (128K context) |
| `> 24 GB` to `36 GB` | `gemma4:26b-a4b-it-q4_K_M` | `65536` | 26B-A4B MoE (64K context) |
| `> 10 GB` to `24 GB` | `gemma4:12b-it-q4_K_M` | `32768` | 12B workstation (32K context) |
| `8 GB` to `10 GB` | `gemma4:e4b-it-q4_K_M` | `16384` | E4B edge (16K context) |
| `6 GB` to `< 8 GB` | `gemma4:e2b-it-q4_K_M` | `16384` | E2B edge (16K context) |
| `< 6 GB` | *(not supported)* | — | Refuses local run; recommends a machine with >= 8 GB RAM |

**All 8 Supported Local Open-Weight Model Families (`--family` / `--model`):**

| Family | Setup Wrappers (`.sh` / `.ps1`) | RAM Tiers (Smallest → Largest) | Thinking & Runtime Profile |
| :--- | :--- | :--- | :--- |
| **`gemma`** *(default)* | `setup_gemma` | `gemma4:e2b-it-q4_K_M` (6–8 GB) → `e4b` (8–10 GB) → `12b` (10–24 GB) → `26b-a4b` (24–36 GB) → `31b` (>36 GB) | Adaptive `think` (`false`/`low`/`medium`/`high`) |
| **`qwen`** | `setup_qwen` | `qwen3:4b` (6–8 GB) → `qwen3:8b` (8–10 GB) → `qwen3:14b` (10–24 GB) → `qwen4:35b-a3b` (24–36 GB & >36 GB) | Adaptive `think` + inline `<think>` stripping (`qwen3`/`qwen4`) |
| **`phi`** | `setup_phi` | `phi4-mini:3.8b-q4_K_M` (6–8 GB) → `phi4-mini-reasoning:3.8b-q4_K_M` (8–10 GB) → `phi4:14b-q4_K_M` (10–24 GB) → `phi4-reasoning:14b-q4_K_M` (24–36 GB) → `phi4-reasoning:14b-plus-q4_K_M` (>36 GB) | Adaptive `think` on `phi4-reasoning*`; non-thinking on base `phi4` |
| **`gpt-oss`** | `setup_gpt_oss` | `gpt-oss:20b` (16–24 GB @ 16K, 24–36 GB @ 64K, >36 GB @ 128K) → `gpt-oss:120b` (>80 GB @ 128K; requires >=96 GB RAM) | Effort-level `think` only (`low`/`medium`/`high`; `false` normalized to `low`; minimum >=16 GB RAM) |
| **`granite`** | `setup_granite` | `granite4:micro-h` (6–10 GB) → `granite4:tiny-h` (10–24 GB) → `granite4:small-h` (24–36 GB @ 64K, >36 GB @ 128K) | Non-thinking hybrid MoE (`supports_think=False`; `granite4:tiny-h` 1B active for fast CPU CI) |
| **`llama`** | `setup_llama` | `llama3.2:3b` (6–10 GB) → `llama3.1:8b` (10–24 GB @ 32K, 24–36 GB @ 64K, >36 GB @ 128K) → `llama3.3:70b` (>52 GB @ 32K) → `llama4:scout` (>80 GB @ 128K; requires >=96 GB RAM) | Non-thinking (`supports_think=False`) |
| **`deepseek`** | `setup_deepseek` | `deepseek-r1:1.5b` (6–8 GB) → `deepseek-r1:8b` (8–10 GB) → `deepseek-r1:14b` (10–24 GB) → `deepseek-r1:32b` (24–36 GB & >36 GB) → `deepseek-r1:70b` (>52 GB @ 32K) | Boolean `think` (`true`/`false`), inline `<think>` & stray `</think>` stripping, anti-repetition guardrails (`repeat_penalty=1.1`, temperature floor `0.5`); `deepseek-coder-v2:16b` recognized as non-thinking |
| **`mistral`** | `setup_mistral` | `ministral-3:3b` (6–8 GB) → `ministral-3:8b` (8–10 GB) → `ministral-3:14b` (10–24 GB) → `devstral-small-2:24b` (24–36 GB @ 64K, >36 GB @ 128K) → `devstral-2:123b` (>96 GB @ 128K; requires >=128 GB RAM) | Non-thinking (`devstral*`/`ministral*`/`mistral*`); boolean `think` on `magistral*` |

Override via flags (`./local/scripts/setup_local_llm.sh --family gpt-oss --headroom-gb 12`, `./local/scripts/setup_<family>.sh`, `.\local\scripts\setup_local_llm.ps1 -Family mistral -HeadroomGb 12`, `.\local\scripts\setup_<family>.ps1`), env vars (`OLLAMA_MODEL`, `SWAINITI_LOCAL_MODEL_FAMILY`, `SWAINITI_PROBE_INSTALLED_MODELS`, `OLLAMA_NUM_CTX`, `SWAINITI_OS_HEADROOM_GB`), or `uv run python -m swainiti.local_model_selector --family deepseek --write-config` (supports `auto`, `gemma`, `qwen`, `phi`, `gpt-oss`, `granite`, `llama`, `deepseek`, `mistral`, plus `--probe-installed` to pick the best already-pulled local model).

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
export SWAINITI_CONTEXT_TOKEN_BUDGET="16384"            # Optional global cap (0 disables)
export SWAINITI_GEMINI_CONTEXT_WINDOW="50000"
export SWAINITI_CLAUDE_CONTEXT_WINDOW="50000"
export SWAINITI_CONTEXT_OUTPUT_RESERVE_RATIO="0.30"     # Clamped 0.05..0.80
export SWAINITI_CONTEXT_BUDGET_ENABLED="true"
export SWAINITI_ADAPTIVE_THINKING="true"                # Per-call Ollama thinking (false/low/medium/high)
export OLLAMA_THINK=""                              # Optional global override (false|true|low|medium|high)
export SWAINITI_LLM_TEMPERATURE="0.1"                   # Default sampling temperature across Ollama, Gemini, Claude
export OLLAMA_REPEAT_PENALTY="1.1"                  # Anti-repetition penalty for local Ollama (1.0 disables)
export OLLAMA_NUM_PREDICT="0"                       # Optional max generated tokens cap for Ollama (0 disables)
export SWAINITI_KNOWLEDGE_DIR="$HOME/.swainiti/knowledge"
export SWAINITI_KNOWLEDGE_TTL_HOURS="24"
export SWAINITI_MODEL_KNOWLEDGE_CUTOFF="2026-03-01"     # Optional override
export GOOGLE_SEARCH_API_KEY="your-google-cse-key"  # Optional Google Programmable Search API key for official docs
export GOOGLE_SEARCH_CX="your-search-engine-id"     # Optional Google Programmable Search Engine ID (falls back to GEMINI_API_KEY Google Search grounding)
export SWAINITI_RESEARCHER_GOOGLE_SEARCH_ENABLED="true" # Enable Google Search official-docs discovery & URL following
```

### 5. Local Build, Tests & Static Analysis

Swainiti enforces **Ruff** (lint + format via `pre-commit`), **Mypy**, **Bandit**, **unittest**, **output quality evals**, and **live Ollama E2E** locally and in GitHub Actions on Linux, Windows, and Intel macOS (`macos-15-intel`). All three OS jobs retain the real E2E gate using Gemma 4 E4B Q4_0 4-bit `gemma4:e4b-it-qat`; model and runner labels are configurable via the `SWAINITI_CI_OLLAMA_MODEL*` and `SWAINITI_CI_OLLAMA_RUNNER*` repository variables. The shared Ollama release pin is `.github/ollama-version`; CI and local setup scripts read it. Local setup reports the CI pin and detected local version, reuses a working Ollama installation without updating it, and installs the pin only when no usable local installation or running service exists. Update local Ollama manually from [ollama.com/download](https://ollama.com/download). The weekly `Update Ollama version` workflow checks upstream each Monday and opens a PR when a newer stable release exists. It runs Linux, macOS, and Windows CI against the PR and squash-merges it only when all three pass; it can also be started manually. Binary caches are OS-specific, while the model cache is shared across OSes to avoid tripling its cache footprint. Cache misses fall back to downloading the pinned binary and pulling the model, so caches only improve speed and are not required for correctness. Warm runners with the pinned Ollama version and model already available skip redundant installation and model downloads. Superseded PR runs are cancelled, and E2E logs report timings for Ollama readiness, model check/pull, model warmup, and Swainiti generation. Each E2E job is bounded to 35 minutes, with Swainiti generation limited to 25 minutes. CI sets `OLLAMA_TIMEOUT_SECONDS=300` and ties `OLLAMA_TIMEOUT_NO_THINK` to it, giving no-thinking requests the same 300-second allowance instead of their 180-second default.

All tasks are defined once in [pyproject.toml](pyproject.toml) via [`poethepoet`](https://poethepoet.natn.io/) (installed automatically by `uv sync`) and run identically on **Linux, macOS, and Windows**:

```sh
# Identical on Linux, macOS, and Windows (no make or extra tools required)
uv run poe build                                     # Full CI-parity (check + live evals + live Ollama E2E)
uv run poe check                                     # Fast loop (lock-check, workflow-check, lint, format, mypy, bandit, test)
uv run poe format                                    # Auto-format and fix import order
uv run poe wheel-test                                # Local wheel/sdist build + isolated venv install smoke test
uv run poe clean                                     # Remove local cache directories
uv run poe --help                                    # List all tasks
```

Standalone E2E runner (`local/scripts/validate_ollama_e2e.py`, supports `--start-server`, `--model`, `--pull`, `--gate-only`, `OLLAMA_TIMEOUT_SECONDS=120`, `OLLAMA_THINK=false`):
```sh
uv run poe e2e                                       # Readiness gate + live E2E
uv run poe e2e --model gemma4:e4b --pull             # Target a specific Ollama model
```

Nightly regression test suite ([.github/workflows/nightly-e2e.yml](.github/workflows/nightly-e2e.yml) / [local/scripts/run_nightly_e2e.py](local/scripts/run_nightly_e2e.py)) runs automatically every night (`0 2 * * *` UTC) on **Ubuntu (`ubuntu-24.04-arm`, overridable via `SWAINITI_NIGHTLY_RUNNER`)** as a parallel `(family × scenario)` matrix on **Gemma only** (`gemma4:e4b-it-q4_K_M`) by default, while all 8 open-weight model families (**Gemma**, **Qwen**, **Phi**, **gpt-oss**, **Granite**, **Llama**, **DeepSeek**, and **Mistral / Devstral**) remain selectable via manual `workflow_dispatch` (`family` / `model` inputs) or locally via `uv run poe nightly-e2e`, using checked-in prompts and fixtures in [eval/nightly/scenarios.json](eval/nightly/scenarios.json) and [eval/nightly/fixtures/brownfield_commerce](eval/nightly/fixtures/brownfield_commerce) (`new_project`, `modify_brownfield`, `continue_resume`, `interrupt_refine_resume`, 12K context, 45-minute per-scenario cap / 55-minute job cap), publishing a `$GITHUB_STEP_SUMMARY` matrix and uploading `.swainiti/` diagnostics:
```sh
uv run poe nightly-e2e                               # Run all 4 scenarios on default Gemma Q4_K_M
uv run poe nightly-e2e --family granite --scenarios new_project,modify_brownfield --pull
uv run poe nightly-e2e --family gpt-oss --model gpt-oss:20b --scenarios all --pull
uv run poe nightly-e2e --family mistral --model ministral-3:3b-instruct-2512-q4_K_M --scenarios all --pull
```

*(Shell wrappers `./local/scripts/build.sh [--skip-e2e]` and `.\local\scripts\build.ps1 [-SkipE2E]` remain available and delegate directly to `uv run poe`.)*

---

## 💻 Usage

```sh
uv run swainiti --version                                           # Print installed package version (swainiti <version>) and exit
uv run swainiti                                                     # Interactive REPL
uv run swainiti "write a hello world script in output.py"           # Single task
uv run swainiti --model local "implement a custom tokenizer"        # Auto-select latest best local Ollama model
uv run swainiti --family gpt-oss "implement a custom tokenizer"     # Target a local family (gemma|qwen|phi|gpt-oss|granite|llama|deepseek|mistral)
uv run swainiti --model qwen4:35b-a3b "implement a custom tokenizer" # Select any specific Ollama <model>:<tag>
uv run swainiti --model gemini "implement a custom tokenizer"       # Override model (local|<family>|gemini|claude|<model>:<tag>)
uv run swainiti continue                                            # Browse all previous conversations (10 per page) & resume
uv run swainiti continue <task_id>                                  # Resume a specific conversation directly by ID
uv run swainiti --resume <task_id>                                  # Resume a specific conversation directly by ID flag
uv run swainiti --clean                                             # Prune .swainiti/ task artifacts
uv run swainiti-eval                                                # Live output quality evals (local Gemma by default)
uv run swainiti-eval --model gemini                                 # Live output quality evals on Gemini
```

- **Tracing, Usage & Sessions:** Resumable sessions persist in `.swainiti/adk_sessions.db`; OpenTelemetry spans (including token usage attributes) record to `.swainiti/traces.db` (`SWAINITI_TRACE_DB`, disable with `SWAINITI_TELEMETRY_ENABLED=false`). Per-agent token counts, per-attempt timings, and stage-level execution summaries are persisted in `.swainiti/<task>/task.json` & `.swainiti/<task>/progress.md` and printed in the CLI at task completion or failure.
- **Permissions:** Workspace write approvals persist in `~/.swainiti/permissions.json` (`SWAINITI_PERMISSIONS_FILE`). Allowlisted official docs and package registries are accessed automatically over HTTPS without prompting.
- **Conversation resume & pagination:** `swainiti continue` (or `/resume` in the REPL) lists **all** previous conversations in reverse chronological order (paginated 10 at a time, with `n`/`p` navigation and no 5-minute cutoff) and lets you resume by row number or ID. Pass an ID directly via `swainiti continue <task_id>`, `swainiti resume <task_id>`, or `swainiti --resume <task_id>`. Resuming from `qa_passed` / `staged` skips directly to Reviewer without re-running completed verification or QA gates. Whenever a task is paused, terminated/killed (`Ctrl+C`, `SIGTERM`/`SIGHUP`), or fails, Swainiti prints the exact resume command (`swainiti --resume <task_id>`).
- **Security (OWASP Top 10 for LLM Applications 2026):** See [docs/security.md](docs/security.md) for Swainiti's `LLM01:2026`–`LLM10:2026` control matrix (`src/swainiti/security/`), covering indirect prompt-injection sanitization, secret-file blocking and outbound/trace redaction, knowledge cache integrity validation, configurable token/duration caps (`SWAINITI_MAX_TASK_TOKENS`, `SWAINITI_MAX_TASK_DURATION_SECONDS`), hidden-context leakage detection, and strict output-path & terminal escape sanitization.
- **Transient timeout auto-recovery:** When a transient LLM timeout or transport error occurs (such as an Ollama socket read timeout or HTTP 429/5xx), Swainiti automatically retries/resumes from the last persisted checkpoint with progressive backoff and a temporary Ollama timeout bump (`SWAINITI_AUTO_RESUME_MAX_RETRIES=2`, `SWAINITI_AUTO_RESUME_BACKOFF_SECONDS=3.0`, `SWAINITI_AUTO_RESUME_TIMEOUT_STEP_SECONDS=60.0`), recording each event in `progress.md` and `task.json` while failing fast on permanent auth/config errors.
