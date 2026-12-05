# Agent Architecture Overview

**MACA** is powered by a **Google ADK 2 (`google-adk` 2.x)** resumable graph **`Workflow`** ([adk_workflow.py](../src/maca/adk_workflow.py), exposed via [agent.py](../src/maca/agent.py) as `app = App(name="maca", root_agent=root_agent, resumability_config=ResumabilityConfig(is_resumable=True))`) executed through **`MacaAdkRunner`** ([adk_runner.py](../src/maca/adk_runner.py)). All four stages, native **Human-in-the-Loop (`RequestInput`)** gates, and cyclic verification/review loops run as first-class ADK 2 `@node` functions, complemented by direct point-to-point A2A consultation to `ResearcherAgent` (`BaseAgent.consult_researcher`) traced in `.maca/<task>/research_trace.json` and OpenTelemetry spans in `.maca/traces.db`.

## C4 Architecture Diagrams

### Level 1: System Context

```mermaid
%%{init: {'c4': {'c4ShapeMargin': 110, 'messageFontSize': 12}}}%%
C4Context
    title MACA — System Context (C4 Level 1)

    Person(dev, "Developer", "Submits tasks and<br/>HITL approvals")

    Boundary(core, "Core & Authoritative Docs") {
        System(maca, "MACA", "ADK 2 multi-agent<br/>CLI & Dev Web UI")
        System_Ext(docs_api, "Official Docs", "PyPI, npm, Maven,<br/>endoflife.date")
    }

    Boundary(io, "Models & Local Storage") {
        System_Ext(llms, "LLM Backends", "Ollama Gemma 4,<br/>Gemini 4, Claude")
        System_Ext(fs, "Workspace & ~/.maca/", "Git repo, SQLite,<br/>staging & cache")
    }

    Rel(dev, maca, "CLI / UI")
    Rel(maca, docs_api, "Docs")
    Rel(maca, llms, "Prompts")
    Rel(maca, fs, "Stage &<br/>promote")

    UpdateLayoutConfig($c4ShapeInRow="2", $c4BoundaryInRow="1")
```

### Level 2: Container Architecture

```mermaid
%%{init: {'c4': {'c4ShapeMargin': 110, 'messageFontSize': 12}}}%%
C4Container
    title MACA — Containers (C4 Level 2)

    Person(dev, "Developer", "CLI or browser")

    Container_Boundary(entry, "Entrypoints") {
        Container(cli, "CLI & REPL", "Python / Rich", "Flags, REPL &<br/>--ui launcher")
        Container(webui, "ADK 2 Web UI", "adk web", "Graph, sessions<br/>& traces (:8000)")
    }

    Container_Boundary(core, "ADK 2 Core") {
        Container(runner, "MacaAdkRunner", "ADK 2 / SQLite", "HITL loop, sessions<br/>& OTel spans")
        Container(workflow, "ADK 2 Workflow", "12 @nodes", "Stages 0-3 &<br/>cyclic edges")
    }

    Container_Boundary(exec, "Agents & Routing") {
        Container(researcher, "Research & Router", "httpx / Router", "A2A web research<br/>& model routing")
        Container(stages, "Coding Stages", "Python", "Clarifier, Planner,<br/>Coder, Reviewer")
    }

    Boundary(io, "External & Storage") {
        System_Ext(external, "LLMs & Docs", "HTTP / HTTPS", "Ollama, Gemini,<br/>Claude, registries")
        ContainerDb(storage, "Workspace & .maca/", "FS / SQLite", "Repo, staging,<br/>DBs & ~/.maca/")
    }

    Rel(dev, cli, "TTY")
    Rel(dev, webui, "HTTP")
    Rel(cli, runner, "Run")
    Rel(webui, runner, "Load")
    Rel(runner, workflow, "Graph")
    Rel(workflow, stages, "Stages")
    BiRel(stages, researcher, "A2A")
    Rel(researcher, external, "APIs")
    Rel(stages, storage, "I/O")

    UpdateLayoutConfig($c4ShapeInRow="2", $c4BoundaryInRow="1")
```

---

## Stage-by-Stage C4 Component Views

### Stage 0: Intake, Resume, and Model Routing

Resolves `CONTINUE` vs `NEW_TASK` intent, enforces workspace permission via ADK 2 `RequestInput` HITL, classifies complexity, and routes to the optimal healthy model backend.

```mermaid
%%{init: {'c4': {'c4ShapeMargin': 110, 'messageFontSize': 12}}}%%
C4Component
    title Stage 0 — Intake & Routing (C4 Level 3)

    Person(dev, "Developer", "Prompt & consent")

    Container_Boundary(s0_in, "Intake") {
        Component(intake, "Permission HITL", "ADK @node", "Checks permissions<br/>or pauses")
        Component(intent, "Intent Classifier", "Python", "CONTINUE vs<br/>NEW_TASK")
    }

    Container_Boundary(s0_cls, "Classification & State") {
        Component(classify, "Classify & Route", "ADK @node", "Classifies task or<br/>restores context")
        ComponentDb(store, "Task Store", "tasks.json", "Recent tasks &<br/>resume metadata")
    }

    Container_Boundary(s0_rt, "Model Selection") {
        Component(router, "Model Router", "Python", "Gemma, Gemini,<br/>or Claude")
        Component(health, "Health & RAM", "Python", "Probes APIs &<br/>selects Gemma 4")
    }

    Rel(dev, intake, "HITL")
    Rel(dev, intent, "Prompt")
    Rel(intake, classify, "ok")
    Rel(intent, store, "Lookup")
    Rel(classify, store, "Save")
    Rel(classify, router, "Route")
    Rel(health, router, "Status")

    UpdateLayoutConfig($c4ShapeInRow="2", $c4BoundaryInRow="1")
```

- **Routing policy:** `SIMPLE` → local Gemma 4; `MEDIUM` → Google Gemini 4 Hydrogen (`gemini-4-hydrogen`, fallback Claude → Gemma); `COMPLEX` / `VERY_COMPLEX` → Anthropic Claude (`claude-opus-4-8`, fallback Gemini 4 Neon `gemini-4-neon` → Gemma).

---

### Stage 1: Planning and Specification (`PlanningStage`)

Resolves greenfield stack choices from researched global knowledge, builds an AST/regex repository map, generates `plan.md`, and (for `MEDIUM`+ tasks) produces `spec.md` gated by ADK 2 `RequestInput` HITL approval.

```mermaid
%%{init: {'c4': {'c4ShapeMargin': 110, 'messageFontSize': 12}}}%%
C4Component
    title Stage 1 — Planning & Spec (C4 Level 3)

    Person(dev, "Developer", "Q&A & spec sign-off")

    Container_Boundary(s1_c, "Clarification") {
        Component(clarify_n, "Clarify Node", "ADK @node", "ClarifierAgent &<br/>cutoff check")
        Component(researcher, "Researcher", "A2A / Registry", "24h knowledge &<br/>cutoff examples")
    }

    Container_Boundary(s1_p, "Planning") {
        Component(plan_n, "Plan Node", "ADK @node", "PlannerAgent<br/>writes plan.md")
        Component(summarizer, "Repo Summarizer", "AST / Regex", "Compact symbol<br/>repo map")
    }

    Container_Boundary(s1_s, "Specification & Artifacts") {
        Component(spec_n, "Spec & HITL", "ADK @nodes", "SpecAgent +<br/>RequestInput gate")
        ComponentDb(artifacts, "Task Artifacts", ".maca/<task>/", "plan.md, spec.md,<br/>*.todo, trace")
    }

    Rel(dev, clarify_n, "Q&A")
    Rel(clarify_n, researcher, "Lookup")
    Rel(clarify_n, plan_n, "Context")
    Rel(plan_n, summarizer, "Map")
    Rel(plan_n, spec_n, "Spec")
    Rel(spec_n, artifacts, "Save")

    UpdateLayoutConfig($c4ShapeInRow="2", $c4BoundaryInRow="1")
```

- **Artifacts:** `.maca/<task>/clarifier.todo`, `plan.md`, `planner.todo`, `spec.md`, `spec.todo`, `research_trace.json`.
- **Resume & `SIMPLE` fast-path:** Resuming reloads existing `plan.md` / `spec.md`; `SIMPLE` tasks skip `spec_node` via `route="simple"` and reuse `plan.md` as the spec.

---

### Stage 2: Coding and Completion Verification (`CodingStage`)

Collects target and summarized reference files, generates `[FILE: path]` implementations into staging, and iterates via ADK 2's cyclic `nudge` edge until `CodeCompletionVerifierAgent` confirms completeness (max 10 iterations).

```mermaid
%%{init: {'c4': {'c4ShapeMargin': 110, 'messageFontSize': 12}}}%%
C4Component
    title Stage 2 — Coding & Verification (C4 Level 3)

    Container_Boundary(s2_loop, "ADK 2 Cyclic Loop") {
        Component(coder_n, "Coder Node", "ADK @node", "SimpleCoder or<br/>SpecCoder")
        Component(verify_n, "Verify Node", "ADK @node", "Completion check<br/>(max 10 nudges)")
    }

    Container_Boundary(s2_support, "Context & Staging") {
        Component(coding_svc, "Delta & Todo", "Python", "DeltaContext &<br/>compact coder.todo")
        ComponentDb(staging, "Staging Dir", ".maca/<task>/", "staging/* &<br/>*.todo checklists")
    }

    BiRel(coder_n, verify_n, "Nudge")
    Rel(coder_n, coding_svc, "Delta")
    Rel(coding_svc, staging, "Flush")

    UpdateLayoutConfig($c4ShapeInRow="2", $c4BoundaryInRow="1")
```

---

### Stage 3: Pre-Review Staging, Audit, and Workspace Promotion (`ReviewStage`)

Checkpoints all staged changes while keeping the active repository clean, audits line-level diff blocks in a cyclic revision loop (max 10 iterations), and atomically promotes approved files to the workspace.

```mermaid
%%{init: {'c4': {'c4ShapeMargin': 110, 'messageFontSize': 12}}}%%
C4Component
    title Stage 3 — Review & Promotion (C4 Level 3)

    Container_Boundary(s3_top, "Staging & Audit") {
        Component(pre_n, "Pre-Review Node", "ADK @node", "Checkpoints staging<br/>& progress.md")
        Component(rev_n, "Reviewer Node", "ADK @node", "Audits staged files<br/>& line blocks")
    }

    Container_Boundary(s3_mid, "Promotion & Revision") {
        Component(prom_n, "Promote Node", "ADK @node", "Finalizes task &<br/>triggers promotion")
        Component(fix_n, "Revision Node", "ADK @node", "Applies fixes via<br/>nudge_coder()")
    }

    Container_Boundary(s3_bot, "Workspace Persistence") {
        Component(ws_mgr, "Workspace Mgr", "Python", "Sandbox checks &<br/>atomic promotion")
        ComponentDb(repo, "Target Repo", "Filesystem", "Updated only when<br/>APPROVED")
    }

    Rel(pre_n, rev_n, "Staged")
    BiRel(rev_n, fix_n, "Revise")
    Rel(rev_n, prom_n, "Done")
    Rel(prom_n, ws_mgr, "Promote")
    Rel(ws_mgr, repo, "Write")

    UpdateLayoutConfig($c4ShapeInRow="2", $c4BoundaryInRow="1")
```

---

## Components & Responsibilities

| Component | Module | Responsibility |
| :--- | :--- | :--- |
| **Orchestrator / Pipeline** | `maca.orchestrator`, `maca.pipeline` | High-level coordinator exposing `run_task()` / `resume_task()` over `MacaAdkRunner`. |
| **AdkWorkflow** | `maca.adk_workflow` | 12 module-scoped ADK 2 `@node` functions, `RequestInput` HITL gates, and cyclic verification/review edges. |
| **MacaAdkRunner / App** | `maca.adk_runner`, `maca.agent` | Resumable ADK 2 `App` with `SqliteSessionService` (`.maca/adk_sessions.db`), console HITL loop, and `adk web src` discovery. |
| **Telemetry** | `maca.telemetry` | Exports local OpenTelemetry spans to `.maca/traces.db` via ADK 2 `SqliteSpanExporter` with explicit close (`close_local_telemetry()`). |
| **IntentClassifier / TaskStore** | `maca.intent`, `maca.task_store` | Detects `CONTINUE` vs `NEW_TASK` and tracks per-workspace task history in `.maca/tasks.json`. |
| **TaskClassifierAgent** | `maca.agents.task_classifier` | Classifies complexity (`SIMPLE`, `MEDIUM`, `COMPLEX`, `VERY_COMPLEX`). |
| **ClarifierAgent / Bootstrap** | `maca.agents.clarifier`, `maca.clarifier` | Detects greenfield bootstrapping, consults `~/.maca/knowledge/`, and elicits stack/version choices without hardcoded versions. |
| **ResearcherAgent / Registry** | `maca.agents.researcher`, `maca.agents.research_registry` | Point-to-point A2A web researcher (`WebAccessTool` + allowlisted registries/docs), repo manifest detector, and cutoff example synthesizer. |
| **KnowledgeStore / ModelKnowledge** | `maca.knowledge_store`, `maca.model_knowledge` | Atomic `~/.maca/knowledge/` cache (24h TTL), model cutoff checks (`evaluate_model_tech_coverage`), and build-wrapper completeness rules. |
| **Planner / RepoSummarizer / Spec** | `maca.agents.planner`, `maca.repo_summarizer`, `maca.agents.spec` | Builds compact AST/regex repo map, generates `plan.md`, and drafts `spec.md` for `MEDIUM`+ tasks. |
| **Coder / Verifier / Reviewer** | `maca.agents.coder`, `code_completion_verifier`, `reviewer` | Generates `[FILE: path]` code (`SimpleCoder`/`SpecCoder`), verifies plan coverage, and audits modified line blocks. |
| **WorkspaceManager / DeltaContext** | `maca.workspace`, `maca.delta_context` | Enforces sandbox read/write boundaries, `.maca/<task>/staging/` checkpoints, atomic promotion, and delta-only nudge context. |
| **ModelRouter / Health / LocalSelector** | `maca.models.router`, `maca.health`, `maca.local_model_selector` | Complexity routing, backend health probes, and RAM-aware Gemma 4 model selection persisted to `~/.maca/local_model.env`. |
| **HistoryCompactor / TokenBudgeter** | `maca.history_compactor`, `maca.token_budget` | Rolling conversation summaries (`MACA_HISTORY_RECENT_TURNS=3`) and pre-flight context budgeting with head+tail truncation. |

---

## Core Architectural Invariants

- **No Cross-Agent Calls (`tests/test_no_cross_agent_calls.py`)**: AST checks guarantee coding agents never directly import or call peer coding agents (and forbid legacy `maca.jsonrpc` / `maca.a2a_call_helper`). Only `ResearcherAgent` may be consulted point-to-point via `BaseAgent.consult_researcher(...)`.
- **Sandboxed Read/Write & Pre-Review Staging**: Reads are confined to `allowed_directory` (default `"."`); writes are confined to `repo_path`. All coder/revision outputs flush to `.maca/<task>/staging/` first and are promoted to the repo root only upon Reviewer `APPROVED` (or dry-run preview when `SANDBOX_READ_ONLY=true`).
- **Bootstrap Knowledge, Build Wrappers & Model-Cutoff Awareness**:
  - `~/.maca/knowledge/<tech>.json` (`MACA_KNOWLEDGE_DIR`, `MACA_KNOWLEDGE_TTL_HOURS=24`) caches live versions, release dates, official sources, and examples from allowlisted registries (`endoflife.date`, `repo1.maven.org`, `api.adoptium.net`, `services.gradle.org`, `pypi.org`, `registry.npmjs.org`, `nodejs.org`, `go.dev`, `proxy.golang.org`, `crates.io`, `rubygems.org`, `repo.packagist.org`, `api.nuget.org`, `hex.pm`, `pub.dev`, `api.github.com`) plus dynamic LLM-guided discovery.
  - Interactive version prompts accept researched defaults or custom versions; `ResearcherAgent.validate_bootstrap_compatibility(...)` checks model training coverage (`get_knowledge_cutoff()`, `MACA_MODEL_KNOWLEDGE_CUTOFF`) and injects role-targeted examples (`plan`, `spec`, `code`, `tests`, `verify`, `review`, `build`) whenever a target version post-dates the model cutoff.
  - Enforces complete build scaffolding via `src/maca/model_knowledge.py` (Gradle `gradlew`/`gradlew.bat`, Maven `mvnw`/`mvnw.cmd`, Node/TS `package.json`/`tsconfig.json`, Python `pyproject.toml`, Go `go.mod`/`Makefile`, Rust `Cargo.toml`, .NET `*.csproj`, Ruby `Gemfile`, PHP `composer.json`, Elixir `mix.exs`, Dart `pubspec.yaml`, Swift `Package.swift`).
- **Task Metadata & Compact Continuation**:
  - `.maca/adk_sessions.db` (ADK sessions), `.maca/traces.db` (OTel spans), `.maca/tasks.json` (task index), and `.maca/<task>/` (`plan.md`, `spec.md`, `<agent>.todo`, `staging/`, `progress.md`, `task.json`, `research_trace.json`). Cleanable via `maca --clean` or `/clean`.
  - `format_compact_todo` (`src/maca/todo.py`) collapses completed `- [x]` steps (when `>= 2`) into a 1-line progress header on nudges while keeping full checklists on disk.
  - `TaskContext` (`src/maca/context.py`) carries `task`, `task_name`, `complexity`, `repo_path`, `allowed_directory`, `plan`, `spec`, `bootstrap_config`, `tech_context`, `model_coverage`, `version_examples`, `history_summary`, `todo_status`, and `agent_updates`; `build_agent_payload` deduplicates large `plan`/`spec` bodies via `to_compact_dict(...)`.
- **Pre-Flight Token Budgeting (`src/maca/token_budget.py`)**: Queries Ollama `/api/show` (cached, 3s timeout, capped by `OLLAMA_NUM_CTX`) for local models and uses configurable defaults for cloud models (`MACA_GEMINI_CONTEXT_WINDOW=50000`, `MACA_CLAUDE_CONTEXT_WINDOW=50000`, `MACA_CONTEXT_TOKEN_BUDGET`, `MACA_CONTEXT_OUTPUT_RESERVE_RATIO=0.30`, `MACA_CONTEXT_BUDGET_ENABLED=true`), applying head+tail truncation with explicit markers when needed.

---

## Verification & Quality Gates

Dependencies are managed with `uv` (`pyproject.toml` + `uv.lock`; run `uv sync --locked`). GitHub Actions runs identical static analysis, unit tests, ADK 2 evals, and live Ollama E2E tests via `reusable-test.yml` across **Linux** (`ci-linux.yml`, `gemma4:e2b`), **Windows** (`ci-windows.yml`, `gemma4:e2b`), and **macOS** (`ci-macos.yml`, `gemma2:2b-instruct-q4_K_M`).

| Platform | Full CI-Parity Build | Fast Check (No E2E) |
| :--- | :--- | :--- |
| **Linux / macOS** | `make build` or `./local/scripts/build.sh` | `make check` or `./local/scripts/build.sh --skip-e2e` |
| **Windows (PowerShell)** | `.\local\scripts\build.ps1` | `.\local\scripts\build.ps1 -SkipE2E` |

Individual `uv run` gates (any OS):
```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run bandit -c pyproject.toml -r src/
uv run python -m unittest discover -s tests -v
uv run python -m maca.eval_runner
uv run python local/scripts/validate_ollama_e2e.py
```
