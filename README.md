# Multi-Agent Coding Assistant (MACA)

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
  - **Medium complexity tasks:** Google Gemini (`gemini-3.5-flash`) via REST API. If Gemini is offline/unconfigured, falls back to Anthropic Claude, then local Gemma.
  - **Complex / Very Complex tasks:** Anthropic Claude (default `claude-opus-4-8` or custom model) via Messages API. If Claude is offline/unconfigured, falls back to Google Gemini, then local Gemma.
- **7-Agent autonomous orchestration:** specialized agents collaborate through a staged pipeline coordinated by the Orchestrator.
  - **Task Classifier Agent:** evaluates task complexity (`SIMPLE`, `MEDIUM`, `COMPLEX`, `VERY_COMPLEX`).
  - **Clarifier Agent:** dynamically analyzes greenfield framework requests (Spring Boot, Next.js, React, FastAPI, etc.) and elicits architectural choices (build tool, runtime version, language).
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

MACA is organized around a single **Orchestrator** (`WorkflowPipeline`) that coordinates four high-level stages. Sub-agents never call each other directly — every invocation flows through the Orchestrator over a persistent **JSON-RPC 2.0** stdio worker with pre-flight **TokenBudgeter** protection and **HistoryCompactor** rolling summaries.

### High-Level Pipeline Stages

```mermaid
flowchart LR
    User(["User Prompt"]) --> S0["Stage 0: Intake & Routing\n(Intent, Resume, Complexity, Model)"]
    S0 --> S1["Stage 1: Planning & Spec\n(PlanningStage)"]
    S1 --> S2["Stage 2: Coding & Verification\n(CodingStage)"]
    S2 --> S3["Stage 3: Review & Promotion\n(ReviewStage)"]
    S3 --> Done(["Workspace Updated\n& Task Recorded"])

    XC["Cross-Cutting Runtime\nJsonRpcService | TokenBudgeter | HistoryCompactor | WorkspaceManager"]
    S0 -.-> XC
    S1 -.-> XC
    S2 -.-> XC
    S3 -.-> XC
```

> For detailed architectural invariants, JSON-RPC 2.0 payloads, context deduplication, and full agent tables, see [docs/architecture.md](docs/architecture.md).

---

### Stage-by-Stage Agents & Workflows

#### Stage 0: Intake, Resume & Model Routing

```mermaid
flowchart TD
    Prompt(["User Prompt"]) --> Intent["IntentClassifier\n(CONTINUE vs NEW_TASK)"]
    Intent -->|"CONTINUE"| Store["TaskStore (.maca/tasks.json)\nLookup & Disambiguate Recent Tasks"]
    Store -->|"Confirmed"| Resume["Orchestrator.resume_task()\n(Reuse complexity, plan.md, spec.md)"]
    Store -->|"Cancelled / None"| Stop(["Continue Aborted"])

    Intent -->|"NEW_TASK"| Init["Orchestrator.run_task()\nInit TaskContext & Sandbox Bounds"]
    Init --> Classifier["TaskClassifierAgent\n(SIMPLE | MEDIUM | COMPLEX | VERY_COMPLEX)"]
    Classifier -.->|"Persist task record"| Store
    Classifier --> Router["ModelRouter + BackendHealthService\n+ LocalModelSelector"]
    Resume --> Router
    Router --> Next(["Enter Stage 1: PlanningStage"])
```

- **Agents & Services in play:**
  - `IntentClassifier` detects `CONTINUE` vs `NEW_TASK` before complexity evaluation.
  - `TaskStore` reads and updates `.maca/tasks.json` so `maca continue` can resume saved tasks without re-classifying.
  - `TaskClassifierAgent` classifies complexity (`SIMPLE`, `MEDIUM`, `COMPLEX`, `VERY_COMPLEX`) via local Gemma 4 with a deterministic regex/word-count fallback.
  - `ModelRouter`, `BackendHealthService`, and `LocalModelSelector` route `SIMPLE` → Local Gemma 4 (Ollama), `MEDIUM` → Gemini (fallback Claude → Gemma), and `COMPLEX`/`VERY_COMPLEX` → Claude (fallback Gemini → Gemma).

#### Stage 1: Planning & Specification (`PlanningStage`)

```mermaid
flowchart TD
    In1(["From Stage 0"]) --> Clarifier["ClarifierAgent\n(Fallback: FrameworkBootstrapClarifier)"]
    Clarifier -->|"bootstrap_config + clarifier.todo"| RepoMap["RepoSummarizer\n(Compact AST/Symbol Repo Map)"]
    RepoMap --> Planner["PlannerAgent\n(Generates plan.md & planner.todo)"]
    Planner --> Gate{"Task Complexity?"}
    Gate -->|"SIMPLE"| Out1(["Enter Stage 2: CodingStage"])
    Gate -->|"MEDIUM / COMPLEX / VERY_COMPLEX"| Spec["SpecAgent\n(Generates spec.md & spec.todo)"]
    Spec --> Approval{"Human Spec Review\n(Approve or /cancel)"}
    Approval -->|"Approved"| Out1
    Approval -->|"Cancelled"| Abort(["Task Paused / Aborted"])
```

- **Agents & Services in play:**
  - `ClarifierAgent` (with deterministic `FrameworkBootstrapClarifier` fallback) elicits stack choices for greenfield frameworks (Spring Boot, Next.js, React, FastAPI, etc.) and records `.maca/<task>/clarifier.todo`.
  - `RepoSummarizer` builds a compact AST/symbol repository map so planning stays token-efficient on existing repos.
  - `PlannerAgent` produces `.maca/<task>/plan.md` and `.maca/<task>/planner.todo`.
  - `SpecAgent` drafts `.maca/<task>/spec.md` for `MEDIUM`+ tasks and pauses at an interactive human approval checkpoint (`Enter` to approve or `/cancel` to pause).

#### Stage 2: Coding & Completion Verification (`CodingStage`)

```mermaid
flowchart TD
    In2(["From Stage 1"]) --> Context["RepoSummarizer\n(Target Files + Optional Reference Summaries)"]
    Context --> Coder["SimpleCoderAgent (SIMPLE)\nor SpecCoderAgent (MEDIUM+)"]
    Coder -->|"Parse [FILE: path] & flush incrementally"| Staging[("Staging Checkpoint\n.maca/<task>/staging/")]
    Staging --> Verifier["CodeCompletionVerifierAgent\n(Checks all spec/plan steps)"]
    Verifier --> DoneCheck{"All Steps\nComplete?"}
    DoneCheck -->|"NO (up to 10 iterations)"| Nudge["NudgeLoopRunner + DeltaContext\n+ Compact coder.todo"]
    Nudge -->|"Delta-only context & pending items"| Coder
    DoneCheck -->|"YES"| Out2(["Enter Stage 3: ReviewStage"])
```

- **Agents & Services in play:**
  - `RepoSummarizer` gathers target file contents (with optional read-only reference skeleton summaries).
  - `SimpleCoderAgent` (plan-driven) or `SpecCoderAgent` (spec-driven) generates `[FILE: path]` blocks and flushes incrementally to `.maca/<task>/staging/`.
  - `CodeCompletionVerifierAgent` verifies completeness against the plan/spec.
  - `NudgeLoopRunner`, `DeltaContext`, and `format_compact_todo` drive up to 10 continuation iterations using delta-only file context and collapsed completed `.todo` items so the coder resumes without restarting.

#### Stage 3: Pre-Review Staging, Audit & Workspace Promotion (`ReviewStage`)

```mermaid
flowchart TD
    In3(["From Stage 2"]) --> PreReview["WorkspaceManager.flush_to_staging\nRecord progress.md & task.json (Workspace Clean)"]
    PreReview --> Reviewer["ReviewerAgent\n(Audits staged files & line diff blocks)"]
    Reviewer --> ReviewGate{"Decision?"}
    ReviewGate -->|"REVISIONS REQUESTED\n(up to 10 iterations)"| RevNudge["NudgeLoopRunner + DeltaContext\n-> CoderAgent fixes staged files"]
    RevNudge --> Reviewer
    ReviewGate -->|"APPROVED"| Promote["WorkspaceManager.promote_staging_files\n(Atomic apply or Dry-Run preview)"]
    Promote --> Finalize["WorkflowPipeline Finalize\nUpdate TaskStore & Conversation History"]
    Finalize --> Done3(["Task Completed"])
```

- **Agents & Services in play:**
  - `WorkspaceManager` keeps the active workspace untouched during review by staging files in `.maca/<task>/staging/` and recording line-block metadata in `.maca/<task>/progress.md` and `.maca/<task>/task.json`.
  - `ReviewerAgent` audits staged files and line-level diff blocks for correctness, clean code standards, and framework fidelity.
  - `NudgeLoopRunner` + `DeltaContext` + `CoderAgent` apply requested revisions directly in staging for up to 10 review cycles.
  - `WorkspaceManager.promote_staging_files` atomically promotes approved files to the repository root (enforcing sandbox path safety and dry-run mode) and updates `TaskStore`.


## 🛠️ Setup Instructions

### 1. Install and run the CLI
Use the cross-platform launcher scripts under [local/scripts](local/scripts):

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

### 2. Local Model Selection (Memory-Aware Gemma 4 on Ollama)
During setup, `./local/scripts/setup_gemma.sh` (Linux / Unix) and `.\local\scripts\setup_gemma.ps1` (Windows PowerShell) automatically detect total system memory, reserve **10 GB free for the OS and other applications**, enable `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0`, and pull the best-fitting **Gemma 4** model on Ollama:

| System RAM | Available Model Budget (10 GB OS Headroom) | Selected Gemma 4 Model | Approx. Size | Context Window (`OLLAMA_NUM_CTX`) |
| :--- | :--- | :--- | :--- | :--- |
| `>= 40 GB` | `>= 30 GB` | `gemma4:26b-a4b-it-q8_0` | ~28 GB | 32K (`32768`) |
| `28–39 GB` | `18–29 GB` | `gemma4:26b` (`Q4_K_M`) | ~16 GB | 16K (`16384`) |
| `16–27 GB` | `6–17 GB` | `hf.co/crucible-labs/Gemma4-26B-A4B-REAP-25-GGUF:Q3_K-mixed` | ~10.3 GB | 16K (`16384`) |
| `12–15 GB` | `2–5 GB` | `gemma4:e4b` | ~5 GB | 16K (`16384`) |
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
    python -m maca.local_model_selector --model gemma4:e4b --write-config
    ```

### 3. Configure API Keys (Environment or OS Secret Storage)
MACA uses Google Gemini and Anthropic Claude for medium and above tasks. For secure OS-specific credential storage instructions (Linux `secret-tool`, Windows Credential Manager, and macOS Keychain), see [docs/keys_setup.md](docs/keys_setup.md).

* **Quick Env Setup (Linux / Unix)**:
  ```bash
  export GEMINI_API_KEY="your-gemini-api-key"
  export CLAUDE_API_KEY="your-claude-api-key"
  ```

  You can optionally customize the models, request timeouts (in seconds), and pre-flight context token budget:
  ```bash
  export GEMINI_MODEL="gemini-3.5-flash"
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
  $env:GEMINI_MODEL="gemini-3.5-flash"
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

### 4. Run tests
**Linux / Unix:**
```sh
PYTHONPATH=src python -m unittest discover -s tests -v
```

**Windows (PowerShell):**
```powershell
$env:PYTHONPATH="src"; python -m unittest discover -s tests -v
```

### 5. Development & Static Analysis
We enforce code quality and security checks on both local builds and CI pipelines:
- **Ruff**: Code linting and formatting (auto-runs on commit).
- **Mypy**: Strict type-checking.
- **Bandit**: Security scanning for potential vulnerabilities.

The launcher install scripts (`./local/scripts/install.sh` on Linux/Unix or `.\local\scripts\install.ps1` on Windows PowerShell) handle setting these up automatically. They will:
1. Install all dependencies from `requirements-dev.txt`.
2. Install **pre-commit** hooks (`pre-commit install`) that auto-fix code style issues on commit.
3. Run Ruff, Mypy, and Bandit audits locally. If any check fails, the build script exits with a non-zero exit code.

You can also run analysis manually inside your virtual environment:

**Linux / Unix:**
```sh
# Run linter checks
ruff check .
ruff format --check .

# Run type checker
mypy src

# Run security checks
bandit -c pyproject.toml -r src/

# Single full validation one-liner:
PYTHONPATH=src python -m unittest discover -s tests -v && ruff check . && ruff format --check . && mypy src && bandit -c pyproject.toml -r src/
```

**Windows (PowerShell):**
```powershell
# Run tests and static analysis
$env:PYTHONPATH="src"
python -m unittest discover -s tests -v
ruff check .
ruff format --check .
mypy src
bandit -c pyproject.toml -r src/

# Single full validation one-liner (PowerShell 7+):
$env:PYTHONPATH="src"; python -m unittest discover -s tests -v && ruff check . && ruff format --check . && mypy src && bandit -c pyproject.toml -r src/
```

---

## 💻 How to Use

### Run in Interactive REPL Mode
Launch the interactive console:

**Linux / Unix:**
```sh
python3 -B src/maca/main.py
```

**Windows (PowerShell):**
```powershell
python -B src/maca/main.py
```

### Run a Single Command Task
Submit a task directly from your terminal:
```sh
maca "write a simple hello world script in output.py"
```

### Force a Specific Model
Override default task routing:
```sh
maca --model gemini "implement a custom tokenizer"
maca --model claude "implement a custom tokenizer"
```

### Run in Mock Mode (Simulated Run)
Test the orchestrator workflow without local models or API keys:
```sh
maca --mock "create an event logging class in python"
```

### Continue a Previous Task
MACA maintains a timestamped list of tasks per working directory in `.maca/tasks.json`. To resume a previous task without re-classifying the prompt for complexity, enter `continue` in the interactive REPL or from the CLI:
```sh
maca continue
```
- MACA identifies the `continue` intent directly via `IntentClassifier` and bypasses `TaskClassifierAgent`.
- If multiple recent tasks exist within a few minutes of each other (default: 5 minutes, configurable via `MACA_CONTINUE_WINDOW_MINUTES`), MACA displays them and asks you to confirm which task to resume.
- Once confirmed, `Orchestrator.resume_task()` takes over, reusing the recorded complexity and saved `.maca/<task>/plan.md` and `.maca/<task>/spec.md` artifacts when available.
