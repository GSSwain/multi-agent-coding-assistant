# Agent Architecture Overview

**MACA** is powered by a **Google ADK 2 (`google-adk` 2.x)** resumable graph **`Workflow`** ([adk_workflow.py](../src/maca/adk_workflow.py), exposed via [agent.py](../src/maca/agent.py) as `app = App(name="maca", root_agent=root_agent, resumability_config=ResumabilityConfig(is_resumable=True))`) executed through **`MacaAdkRunner`** ([adk_runner.py](../src/maca/adk_runner.py)). All four stages, native **Human-in-the-Loop (`RequestInput`)** gates, and cyclic verification/review loops run as first-class ADK 2 `@node` functions, complemented by direct point-to-point A2A consultation to `ResearcherAgent` (`BaseAgent.consult_researcher`) traced in `.maca/<task>/research_trace.json` and OpenTelemetry spans in `.maca/traces.db`.

## C4 Architecture Diagrams

### Level 1: System Context

```mermaid
C4Context
    title MACA — System Context (C4 Level 1)

    Person(dev, "Developer", "Submits tasks, approves HITL prompts, inspects traces")

    System_Boundary(maca_sys, "MACA Runtime") {
        System(maca, "MACA", "Google ADK 2 resumable multi-agent coding assistant (CLI + Dev Web UI)")
    }

    Boundary(ext, "LLM Backends, Registries & Local Storage") {
        System_Ext(ollama, "Local Ollama", "Local Gemma 4 inference server")
        System_Ext(gemini, "Google Gemini API", "Gemini 4 Hydrogen / Neon")
        System_Ext(claude, "Anthropic Claude API", "Claude Opus backend")
        System_Ext(docs_api, "Official Registries & Docs", "PyPI, npm, Maven, Adoptium, endoflife.date")
        System_Ext(fs, "Workspace & ~/.maca/", "Git repo, .maca/ SQLite/staging, knowledge cache")
    }

    Rel(dev, maca, "CLI / REPL / ADK Web UI")
    Rel(maca, ollama, "SIMPLE / local fallback", "HTTP")
    Rel(maca, gemini, "MEDIUM / COMPLEX fallback", "HTTPS")
    Rel(maca, claude, "COMPLEX / VERY_COMPLEX", "HTTPS")
    Rel(maca, docs_api, "Versions & docs", "HTTPS allowlist")
    Rel(maca, fs, "Sandbox I/O & SQLite")

    UpdateLayoutConfig($c4ShapeInRow="5", $c4BoundaryInRow="1")
```

### Level 2: Container Architecture

```mermaid
C4Container
    title MACA — Containers (C4 Level 2)

    Person(dev, "Developer", "Terminal CLI or local browser")

    Container_Boundary(entry, "Entrypoints") {
        Container(cli, "CLI & REPL", "maca.main / Rich", "Flags, slash commands, resume, --ui launcher")
        Container(webui, "ADK 2 Web UI", "google-adk web", "Graph viewer, sessions & OTel traces (:8000)")
    }

    Container_Boundary(core, "ADK 2 Orchestration Core") {
        Container(runner, "MacaAdkRunner & App", "maca.adk_runner / agent", "Resumable App & console HITL pause/resume loop")
        Container(workflow, "ADK 2 Workflow", "maca.adk_workflow", "12 module-scoped @node stages & cyclic edges")
        Container(stages, "Stages & Coding Agents", "maca.stages / agents", "Clarifier, Planner, Spec, Coder, Verifier, Reviewer")
    }

    Container_Boundary(support, "Services & Persistence") {
        Container(router, "Model Router & Guardrails", "models / token_budget", "Complexity routing, health probes, token budgeting")
        ContainerDb(storage, "SQLite & Workspace Stores", "SQLite / FS / JSON", ".maca/adk_sessions.db, traces.db, staging/, ~/.maca/")
        Container(researcher, "Researcher & Registry", "researcher / research_registry", "Point-to-point A2A web research & registry lookups")
    }

    Boundary(external, "External Systems") {
        System_Ext(llms, "LLM Backends", "Local Ollama (Gemma 4), Google Gemini API, Anthropic Claude API")
        System_Ext(web, "Official Docs & Registries", "Allowlisted authoritative domains (httpx + markitdown)")
    }

    Rel(dev, cli, "TTY")
    Rel(dev, webui, "HTTP")
    Rel(cli, runner, "Orchestrator")
    Rel(webui, runner, "AgentLoader")
    Rel(runner, workflow, "ADK Runner")
    Rel(workflow, stages, "Delegates stages")
    Rel(runner, storage, "Sessions & spans")
    Rel(stages, storage, "Staging & state")
    Rel(stages, researcher, "Direct A2A")
    Rel(workflow, router, "Selects model")
    Rel(router, llms, "HTTP / HTTPS")
    Rel(researcher, web, "HTTPS allowlist")

    UpdateLayoutConfig($c4ShapeInRow="3", $c4BoundaryInRow="1")
```

---

## Stage-by-Stage C4 Component Views

### Stage 0: Intake, Resume, and Model Routing

Resolves `CONTINUE` vs `NEW_TASK` intent, enforces workspace permission via ADK 2 `RequestInput` HITL, classifies complexity, and routes to the optimal healthy model backend.

```mermaid
C4Component
    title Stage 0 — Intake, Resume & Model Routing (C4 Level 3)

    Person(dev, "Developer", "Prompt & workspace consent")

    Container_Boundary(s0_in, "Intake & Classification") {
        Component(intake, "intake_permission_node", "ADK @node (HITL)", "Checks ~/.maca/permissions.json or pauses via RequestInput")
        Component(classify, "classify_and_route_node", "ADK @node", "Runs TaskClassifierAgent or restores saved TaskContext")
        Component(intent, "IntentClassifier", "maca.intent", "Detects CONTINUE vs NEW_TASK")
    }

    Container_Boundary(s0_rt, "Routing & State") {
        Component(health, "Health & LocalModelSelector", "health / local_model_selector", "Probes backends & reads ~/.maca/local_model.env")
        Component(router, "ModelRouter", "maca.models.router", "Routes SIMPLE->Gemma, MEDIUM->Gemini, COMPLEX->Claude/Gemini")
        ComponentDb(store, "TaskStore", ".maca/tasks.json", "Persists task records & continuation candidates")
    }

    Rel(dev, intake, "HITL consent")
    Rel(dev, intent, "Prompt / continue")
    Rel(intake, classify, "route='approved'")
    Rel(classify, router, "Select model client")
    Rel(health, router, "Availability & RAM tier")
    Rel(classify, store, "Create / update record")
    Rel(intent, store, "Lookup recent tasks")

    UpdateLayoutConfig($c4ShapeInRow="3", $c4BoundaryInRow="1")
```

- **Routing policy:** `SIMPLE` → local Gemma 4; `MEDIUM` → Google Gemini 4 Hydrogen (`gemini-4-hydrogen`, fallback Claude → Gemma); `COMPLEX` / `VERY_COMPLEX` → Anthropic Claude (`claude-opus-4-8`, fallback Gemini 4 Neon `gemini-4-neon` → Gemma).

---

### Stage 1: Planning and Specification (`PlanningStage`)

Resolves greenfield stack choices from researched global knowledge, builds an AST/regex repository map, generates `plan.md`, and (for `MEDIUM`+ tasks) produces `spec.md` gated by ADK 2 `RequestInput` HITL approval.

```mermaid
C4Component
    title Stage 1 — Planning & Specification (C4 Level 3)

    Person(dev, "Developer", "Answers bootstrap Q&A and approves or edits spec.md")

    Container_Boundary(s1_nodes, "ADK 2 Planning Nodes") {
        Component(clarify_n, "clarify_node", "ADK @node", "ClarifierAgent + compatibility & cutoff check")
        Component(plan_n, "plan_node", "ADK @node", "RepoSummarizer map + PlannerAgent -> plan.md")
        Component(spec_n, "spec_node & spec_approval_hitl", "ADK @nodes (HITL)", "SpecAgent -> spec.md + RequestInput sign-off (MEDIUM+)")
    }

    Container_Boundary(s1_deps, "Research & Artifacts") {
        Component(researcher, "ResearcherAgent + ResearchRegistry", "researcher / research_registry", "24h global knowledge refresh, compatibility & cutoff examples")
        Component(summarizer, "RepoSummarizer", "maca.repo_summarizer", "Compact AST/regex structural symbol map")
        ComponentDb(artifacts, "Planning Artifacts", ".maca/<task>/", "plan.md, spec.md, *.todo, research_trace.json")
    }

    Rel(dev, clarify_n, "Bootstrap answers")
    Rel(dev, spec_n, "Enter / /cancel", "RequestInput")
    Rel(clarify_n, plan_n, "Enriched TaskContext")
    Rel(plan_n, spec_n, "route='needs_spec'")
    Rel(clarify_n, researcher, "Knowledge & cutoff check")
    Rel(plan_n, summarizer, "Build repo map")
    Rel(plan_n, artifacts, "Write plan.md")
    Rel(spec_n, artifacts, "Write spec.md")

    UpdateLayoutConfig($c4ShapeInRow="3", $c4BoundaryInRow="1")
```

- **Artifacts:** `.maca/<task>/clarifier.todo`, `plan.md`, `planner.todo`, `spec.md`, `spec.todo`, `research_trace.json`.
- **Resume & `SIMPLE` fast-path:** Resuming reloads existing `plan.md` / `spec.md`; `SIMPLE` tasks skip `spec_node` via `route="simple"` and reuse `plan.md` as the spec.

---

### Stage 2: Coding and Completion Verification (`CodingStage`)

Collects target and summarized reference files, generates `[FILE: path]` implementations into staging, and iterates via ADK 2's cyclic `nudge` edge until `CodeCompletionVerifierAgent` confirms completeness (max 10 iterations).

```mermaid
C4Component
    title Stage 2 — Coding & Verification Loop (C4 Level 3)

    Container_Boundary(s2_loop, "ADK 2 Cyclic Coding Loop") {
        Component(coder_n, "coder_node", "ADK @node", "SimpleCoderAgent (SIMPLE) or SpecCoderAgent (MEDIUM+)")
        Component(verify_n, "verify_completion_node", "ADK @node", "CodeCompletionVerifierAgent (YES / NO + missing steps)")
    }

    Container_Boundary(s2_support, "Context Compaction & Staging") {
        Component(coding_svc, "CodingStage & DeltaContext", "stages/coding / delta_context", "File context, nudge_coder(), compact coder.todo")
        ComponentDb(staging, "Staging & Todos", ".maca/<task>/", "staging/*, coder.todo, code_completion_verifier.todo")
    }

    Rel(coder_n, verify_n, "Generated files")
    Rel(verify_n, coder_n, "Cyclic Edge: route='nudge'")
    Rel(coder_n, coding_svc, "Run coder / delta nudge")
    Rel(coding_svc, staging, "Flush incremental checkpoints")

    UpdateLayoutConfig($c4ShapeInRow="2", $c4BoundaryInRow="1")
```

---

### Stage 3: Pre-Review Staging, Audit, and Workspace Promotion (`ReviewStage`)

Checkpoints all staged changes while keeping the active repository clean, audits line-level diff blocks in a cyclic revision loop (max 10 iterations), and atomically promotes approved files to the workspace.

```mermaid
C4Component
    title Stage 3 — Review & Atomic Promotion (C4 Level 3)

    Container_Boundary(s3_nodes, "ADK 2 Review Nodes") {
        Component(pre_n, "stage_pre_review_node", "ADK @node", "Checkpoints staging/, progress.md & task.json")
        Component(rev_n, "reviewer_node", "ADK @node", "ReviewerAgent audits staged files & modified line blocks")
        Component(fix_n, "coder_revision_node", "ADK @node", "Applies Reviewer fixes via CodingStage.nudge_coder()")
    }

    Container_Boundary(s3_prom, "Promotion") {
        Component(ws_mgr, "WorkspaceManager", "maca.workspace", "Sandbox checks, flush_to_staging(), promote_staging_files()")
        Component(prom_n, "promote_and_finalize_node", "ADK @node", "Promotes approved files & records final status")
    }

    Boundary(s3_fs, "Storage") {
        ComponentDb(repo, "Target Repository & .maca/", "Filesystem", "Workspace updated only on APPROVED (unless Dry-Run)")
    }

    Rel(pre_n, rev_n, "Staged snapshot")
    Rel(rev_n, fix_n, "Cyclic Edge: route='revise'")
    Rel(fix_n, rev_n, "Revised staged files")
    Rel(pre_n, ws_mgr, "Flush & record progress")
    Rel(rev_n, prom_n, "route='done'")
    Rel(prom_n, ws_mgr, "Promote approved files")
    Rel(ws_mgr, repo, "Atomic write & metadata")

    UpdateLayoutConfig($c4ShapeInRow="3", $c4BoundaryInRow="1")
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
