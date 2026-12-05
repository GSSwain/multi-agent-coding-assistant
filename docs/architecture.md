# Agent Architecture Overview

The **MACA** system is powered by a **Google ADK 2 (`google-adk` 2.x)** resumable graph **`Workflow`** (`src/maca/adk_workflow.py`, exposed via `src/maca/agent.py` as `app = App(name="maca", root_agent=root_agent, resumability_config=ResumabilityConfig(is_resumable=True))`) executed through **`MacaAdkRunner`** (`src/maca/adk_runner.py`). All four coding stages, native **Human-in-the-Loop (`RequestInput`)** gates, and cyclic verification/review loops run as first-class ADK 2 workflow nodes, complemented by a **direct point-to-point A2A consultation channel** to `ResearcherAgent` (`BaseAgent.consult_researcher`) with full traceability (`.maca/<task>/research_trace.json`) and local OpenTelemetry span recording (`.maca/traces.db`).

## High-Level Workflow Stages

At a high level, every coding request moves through four cohesive ADK 2 workflow stages backed by shared cross-cutting runtime services and direct point-to-point research consultation:

```mermaid
flowchart LR
    User(["User Prompt\n(Console CLI or ADK Web UI)"]) --> S0["Stage 0: Intake & Routing\nADK HITL Permission, Intent, Resume, Complexity, Model"]
    S0 --> S1["Stage 1: Planning & Spec\nClarify, Plan, Spec + ADK HITL Spec Approval"]
    S1 --> S2["Stage 2: Coding & Verification\nCoder <-> Verifier ADK Cyclic Edge"]
    S2 --> S3["Stage 3: Review & Promotion\nStaging, Reviewer <-> Coder Revision, Promote"]
    S3 --> Done(["Workspace Updated\n& Task Recorded"])

    Researcher["ResearcherAgent + WebAccessTool\n(httpx + Microsoft markitdown\nOfficial Sources Only + Approved Websites\n+ .maca/<task>/research_trace.json)"]
    S1 <-->|"Direct A2A\n(mandatory on local LLM)"| Researcher
    S2 <-->|"Direct A2A\n(mandatory on local LLM)"| Researcher
    S3 <-->|"Direct A2A\n(mandatory on local LLM)"| Researcher

    subgraph CrossCutting ["ADK 2 Cross-Cutting Runtime (Active Across All Stages)"]
        ADK["ADK 2 Workflow + MacaAdkRunner\n(Graph edges, RequestInput HITL, SqliteSessionService)"]
        OTEL["Telemetry & Local Dev UI\n(SqliteSpanExporter -> .maca/traces.db, adk web src)"]
        Budget["TokenBudgeter & HistoryCompactor\n(Pre-flight context cap & rolling summaries)"]
        WS["WorkspaceManager & TaskStore\n(Sandbox I/O, staging, .maca/ state)"]
    end

    S0 -.-> CrossCutting
    S1 -.-> CrossCutting
    S2 -.-> CrossCutting
    S3 -.-> CrossCutting
```

---

## Stage-by-Stage Agents & Workflows

### Stage 0: Intake, Resume, and Model Routing

Determines whether the prompt starts a new task or resumes an existing one, classifies task complexity, and selects the model backend with automatic health-checked fallbacks.

```mermaid
flowchart TD
    User(["User Prompt"]) --> Intent["IntentClassifier\n(CONTINUE vs NEW_TASK)"]

    Intent -->|"CONTINUE"| Store["TaskStore (.maca/tasks.json)\nFind recent tasks within window"]
    Store --> Confirm{"User Confirmation /\nTask Disambiguation"}
    Confirm -->|"Cancelled / None"| Abort(["Continue Aborted"])
    Confirm -->|"Confirmed"| Resume["Orchestrator.resume_task()\nLoad complexity, bootstrap_config,\nplan.md & spec.md"]

    Intent -->|"NEW_TASK"| Init["Orchestrator.run_task()\nCreate TaskContext & task slug"]
    Init --> Classifier["TaskClassifierAgent\n(Gemma 4 via Ollama -> Regex fallback)"]
    Classifier -.->|"Create task record"| Store
    Classifier --> Router["ModelRouter.select_model()"]
    Resume --> Router

    Health["BackendHealthService\n(Gemini / Claude / Ollama status)"] -.-> Router
    MemSel["LocalModelSelector\n(~/.maca/local_model.env)"] -.-> Router
    Router --> Next(["Proceed to Stage 1: PlanningStage"])
```

- **Agents in play:**
  - `TaskClassifierAgent` (`maca.agents.task_classifier`): evaluates complexity (`SIMPLE`, `MEDIUM`, `COMPLEX`, `VERY_COMPLEX`) via local Gemma 4 or heuristic fallback.
- **Workflows & services in play:**
  - `IntentClassifier` (`maca.intent`): separates `CONTINUE` intent from `NEW_TASK` before classification.
  - `TaskStore` (`maca.task_store`): persists per-workspace task metadata in `.maca/tasks.json` and resolves continuation candidates.
  - `ModelRouter` (`maca.models.router`), `BackendHealthService` (`maca.health`), and `LocalModelSelector` (`maca.local_model_selector`): route `SIMPLE` → local Gemma 4, `MEDIUM` → Google Gemini 4 Hydrogen (`gemini-4-hydrogen`, fallback Claude → Gemma), and `COMPLEX`/`VERY_COMPLEX` → Claude (or Google Gemini 4 Neon `gemini-4-neon` in Gemini-configured mode / when Claude is offline, then Gemma).

---

### Stage 1: Planning and Specification (`PlanningStage`)

Resolves architectural defaults for greenfield frameworks, builds a compact repository structure map, drafts an implementation plan, and (for `MEDIUM`+ tasks) produces a human-reviewed technical specification.

```mermaid
flowchart TD
    Start1(["From Stage 0"]) --> ResumePlan{"Resuming with\nsaved plan.md?"}
    ResumePlan -->|"YES"| ReusePlan["Load .maca/<task>/plan.md\ninto TaskContext"]
    ResumePlan -->|"NO"| GlobalKnow["Lookup ~/.maca/knowledge/\n(24h TTL lazy refresh via ResearcherAgent)"]
    GlobalKnow --> Clarify["ClarifierAgent\n(Fallback: FrameworkBootstrapClarifier)"]
    Clarify -->|"bootstrap_config + tech_context\n+ build wrappers (gradlew/mvnw)\n+ model cutoff check & examples"| RepoMap["RepoSummarizer.build_repo_map()\n(AST/regex symbol map)"]
    RepoMap --> Planner["PlannerAgent\n(ADK 2 plan node)"]
    Planner --> PlanArt[(".maca/<task>/plan.md\n& planner.todo")]
    PlanArt --> ComplexityGate{"Task Complexity?"}
    ReusePlan --> ComplexityGate

    ComplexityGate -->|"SIMPLE"| SkipSpec["Skip SpecAgent\n(use plan as spec)"]
    SkipSpec --> Next2(["Proceed to Stage 2: CodingStage"])

    ComplexityGate -->|"MEDIUM / COMPLEX / VERY_COMPLEX"| ResumeSpec{"Resuming with\nsaved spec.md?"}
    ResumeSpec -->|"YES"| ReuseSpec["Load .maca/<task>/spec.md"]
    ReuseSpec --> Next2
    ResumeSpec -->|"NO"| Spec["SpecAgent\n(ADK 2 spec node)"]
    Spec --> SpecArt[(".maca/<task>/spec.md\n& spec.todo")]
    SpecArt --> Approval{"ADK 2 RequestInput HITL\n(Enter to approve / /cancel)"}
    Approval -->|"Approved (re-read edits)"| Next2
    Approval -->|"Cancelled"| Paused(["Task Paused in TaskStore"])
```

- **Agents in play:**
  - `ClarifierAgent` (`maca.agents.clarifier`): LLM-based stack detection & interactive architectural Q&A (falls back to `FrameworkBootstrapClarifier`).
  - `PlannerAgent` (`maca.agents.planner`): produces a structured Markdown implementation plan with `[NEW]` / `[MODIFY]` file tags.
  - `SpecAgent` (`maca.agents.spec`): turns the plan into a formal technical specification for `MEDIUM` / `COMPLEX` / `VERY_COMPLEX` tasks.
- **Workflows & services in play:**
  - `PlanningStage` (`src/maca/stages/planning.py`): orchestrates classification, clarification, planning, spec generation, and human approval checkpoints.
  - `RepoSummarizer` (`maca.repo_summarizer`): generates a compact AST/regex structural repo map injected into `PlannerAgent`.
  - `build_agent_payload` + `HistoryCompactor` + `TaskContext.to_compact_dict()`: compacts older history turns and avoids duplicating plan/spec bodies in agent payloads.
- **Artifacts produced:** `.maca/<task>/clarifier.todo`, `.maca/<task>/plan.md`, `.maca/<task>/planner.todo`, `.maca/<task>/spec.md`, `.maca/<task>/spec.todo`.

---

### Stage 2: Coding and Completion Verification (`CodingStage`)

Gathers relevant repository context, implements code changes with incremental staging checkpoints, and iterates with the completion verifier until all planned requirements are satisfied.

```mermaid
flowchart TD
    Start2(["From Stage 1"]) --> Gather["CodingStage.collect_repo_files_content()\n+ RepoSummarizer (target vs reference files)"]
    Gather --> CoderDispatch{"Complexity == SIMPLE?"}
    CoderDispatch -->|"YES"| SimpleCoder["SimpleCoderAgent\n(Plan-driven ADK 2 coder node)"]
    CoderDispatch -->|"NO"| SpecCoder["SpecCoderAgent\n(Spec-driven ADK 2 coder node)"]

    SimpleCoder --> ParseStage["Parse [FILE: path] & compute line blocks\nFlush to .maca/<task>/staging/"]
    SpecCoder --> ParseStage
    ParseStage --> Verifier["CodeCompletionVerifierAgent\n(Validates generated files vs spec)"]
    Verifier --> CompleteCheck{"All Steps\nImplemented?"}

    CompleteCheck -->|"NO (max 10 iterations)"| DeltaNudge["DeltaContext.build_delta_file_context()\n+ format_compact_todo(coder.todo)\n+ ADK 2 cyclic nudge Edge"]
    DeltaNudge -->|"Nudge with pending items & delta files"| CoderDispatch
    CompleteCheck -->|"YES (or max attempts)"| Next3(["Proceed to Stage 3: ReviewStage"])
```

- **Agents in play:**
  - `SimpleCoderAgent` / `SpecCoderAgent` (`maca.agents.coder`): generates complete `[FILE: path]` implementations and tracks progress in `.maca/<task>/coder.todo`.
  - `CodeCompletionVerifierAgent` (`maca.agents.code_completion_verifier`): audits generated files against the plan/spec and returns `YES` or `NO` with missing items.
- **Workflows & services in play:**
  - `CodingStage` (`src/maca/stages/coding.py`): manages file collection, coder execution, `nudge_coder(...)` follow-ups, staging flushes, and completion verification.
  - `adk_workflow.py` cyclic `Edge` (`verify_completion -> coder [nudge]`): executes iterative continuation nudges via native ADK 2 graph routing.
  - `DeltaContext` (`maca.delta_context`): compacts unchanged unreferenced files into 1-line summaries during nudge rounds while keeping referenced files full.
  - `format_compact_todo` (`maca.todo`): collapses completed `- [x]` steps into a single summary header while preserving pending `- [ ]` items.
- **Artifacts produced:** `.maca/<task>/coder.todo`, `.maca/<task>/code_completion_verifier.todo`, `.maca/<task>/staging/*`.

---

### Stage 3: Pre-Review Staging, Audit, and Workspace Promotion (`ReviewStage`)

Checkpoints all generated files in staging while keeping the active workspace clean, runs the line-block review/correction loop, and atomically promotes approved files to the workspace repository.

```mermaid
flowchart TD
    Start3(["From Stage 2"]) --> PreReview["ReviewStage.persist_pre_review()\nWorkspaceManager.flush_to_staging()\nWrite progress.md & task.json"]
    PreReview --> StagingDisk[("Staged Files on Disk\n.maca/<task>/staging/\n(Active Workspace Clean)")]
    StagingDisk --> Reviewer["ReviewerAgent\n(Audits staged files & modified line blocks)"]
    Reviewer --> ReviewDecision{"Reviewer Decision?"}

    ReviewDecision -->|"REVISIONS REQUESTED\n(max 10 iterations)"| ReviewNudge["DeltaContext.build_delta_file_context()\n+ ADK 2 coder_revision node -> CoderAgent"]
    ReviewNudge -->|"Flush revised files to staging"| Reviewer

    ReviewDecision -->|"APPROVED"| Promote["WorkspaceManager.promote_staging_files()\n(Apply staged files or Dry-Run preview)"]
    ReviewDecision -->|"Max attempts reached\n(Unapproved)"| KeepStaged["Keep in .maca/<task>/staging/\n(Do not modify workspace)"]
    Promote --> Finalize["promote_and_finalize node\nUpdate TaskStore & conversation_history"]
    KeepStaged --> Finalize
    Finalize --> Done(["Task Completed"])
```

- **Agents in play:**
  - `ReviewerAgent` (`maca.agents.reviewer`): audits staged code and modified line blocks against clean code guidelines, logic correctness, and language/framework conformance.
  - `SimpleCoderAgent` / `SpecCoderAgent` (`maca.agents.coder`): invoked via the ADK 2 `coder_revision` node (`CodingStage.nudge_coder`) whenever the Reviewer requests revisions.
- **Workflows & services in play:**
  - `ReviewStage` (`src/maca/stages/review.py`): coordinates pre-review staging persistence, reviewer invocation, and the revision cycle.
  - `DeltaContext` (`maca.delta_context`) & ADK 2 `coder_revision` node: pass focused reviewer feedback and delta file context to the coder during revision cycles.
  - `WorkspaceManager` (`maca.workspace`): enforces sandbox boundaries, flushes changes to `.maca/<task>/staging/`, records `.maca/<task>/progress.md` / `task.json`, and atomically promotes approved files via `promote_staging_files`.
  - `WorkflowPipeline` (`src/maca/pipeline.py`) & `TaskStore` (`maca.task_store`): record final task status (`completed` / `revision_failed`) and append outcome summaries to conversation history.
- **Artifacts produced:** `.maca/<task>/progress.md`, `.maca/<task>/task.json`, `.maca/<task>/reviewer.todo`, and promoted repository files upon approval.

## Why the Orchestrator is the Central Coordinator
- **Single Point of Control** – The Orchestrator manages the execution lifecycle, routing state, and conversation history. Sub-agents remain decoupled from the workflow graph.
- **Explicit Graph Boundaries** – Sub-agents run inside typed Google ADK 2 `@node` workflow stages with structured session state, native `RequestInput` HITL pauses, and OpenTelemetry tracing, keeping coding agents strictly decoupled from one another.
- **Single Responsibility** – Neither the Orchestrator nor the sub-agents handle responsibilities outside their scope. Specialized tasks such as code completion verification and workspace file operations are encapsulated in dedicated modules.
- **Pre-Review Staging Persistence & Line-Level Auditing** – Generated code output is flushed incrementally to `.maca/<task>/staging/` during coder and verification iterations. At Step 6, all files are staged and checkpointed with progress recorded in `.maca/<task>/task.json` and `.maca/<task>/progress.md`. The user's active workspace repository files remain clean and uncorrupted until review approval. The Reviewer Agent audits the staged files and modified file and line blocks to ensure targeted, high-precision review. Upon approval at Step 8, `promote_staging_files` safely applies the changes to the repository root.
- **Agent Task Progress & Continuation on Nudge** – Each agent records its ongoing progress in a dedicated todo checklist at `.maca/<task>/<agent>.todo`. When an agent is nudged by the Orchestrator with feedback, it reads its existing `.todo` file and continues remaining or revised items rather than restarting the entire task from scratch.

## Agent Responsibilities

| Agent / Service | Module | Responsibility |
| :--- | :--- | :--- |
| **Orchestrator** | `maca.orchestrator` | Central agent controlling the workflow, model selection, task resumption, and nudge loops. |
| **IntentClassifier** | `maca.intent` | Identifies `CONTINUE` vs `NEW_TASK` prompt intent prior to complexity classification. |
| **TaskStore** | `maca.task_store` | Maintains a timestamped list of tasks per working directory in `.maca/tasks.json` and resolves recent continuation candidates. |
| **TaskClassifierAgent** | `maca.agents.task_classifier` | Classifies task complexity (`SIMPLE`, `MEDIUM`, `COMPLEX`, `VERY_COMPLEX`). |
| **ClarifierAgent** | `maca.agents.clarifier` | Consults global `~/.maca/knowledge/` first (lazily refreshing via `ResearcherAgent`), detects greenfield bootstrapping, extracts pre-specified parameters, and dynamically formulates architectural & build-system questions without hardcoded versions. |
| **FrameworkBootstrapClarifier** | `maca.clarifier` | Deterministic fallback rules for framework clarification fed dynamically from researched knowledge (with non-hardcoded `"latest"` / `"latest LTS"` offline fallback and build-wrapper metadata). |
| **ResearcherAgent** | `maca.agents.researcher` | Point-to-point authoritative web researcher (`WebAccessTool` + official registries/docs) that populates/refreshes `~/.maca/knowledge/` on a 24h TTL and synthesizes concise version-specific examples when a target tech version post-dates the active model's training cutoff. |
| **KnowledgeStore** | `maca.knowledge_store` | Cross-platform atomic JSON store at `~/.maca/knowledge/` (`MACA_KNOWLEDGE_DIR`, 24h TTL via `MACA_KNOWLEDGE_TTL_HOURS`) persisting researched versions, release dates, official sources, build requirements, and examples. |
| **ModelKnowledge** | `maca.model_knowledge` | Resolves model training knowledge cutoffs (`get_knowledge_cutoff()`, `MACA_MODEL_KNOWLEDGE_CUTOFF`), evaluates pre- vs. post-cutoff coverage (`evaluate_model_tech_coverage`), and supplies build-system/wrapper completeness rules (`gradlew`, `mvnw`, `package.json`, `pyproject.toml`, `go.mod`, `Cargo.toml`). |
| **PlannerAgent** | `maca.agents.planner` | Analyzes user request, repo file list, and compact AST/symbol repository map to generate an implementation plan. |
| **RepoSummarizer** | `maca.repo_summarizer` | Builds compact AST/regex structural repository maps for planning and classifies/summarizes read-only reference files. |
| **SpecAgent** | `maca.agents.spec` | Converts implementation plan into a formal technical specification for complex tasks. |
| **CoderAgent** | `maca.agents.coder` | Implements requested code changes based on plan or specification (`SimpleCoder` / `SpecCoder`). |
| **CodeCompletionVerifierAgent** | `maca.agents.code_completion_verifier` | Verifies whether all planned steps in the specification are fully implemented. |
| **ReviewerAgent** | `maca.agents.reviewer` | Audits code for clean code guidelines, bug safety, and gives approval or corrections. |
| **WorkspaceManager** | `maca.workspace` | Handles safe file reading, writing, and repository directory walking within sandbox boundaries. |
| **DeltaContext** | `maca.delta_context` | Builds delta-only file context (full content for referenced files, compact 1-line summaries for unchanged files) and targeted unified diffs for verifier and reviewer nudges. |
| **AdkWorkflow** | `maca.adk_workflow` | Defines the 12-node Google ADK 2 `Workflow` graph, native `RequestInput` HITL gates, and cyclic verification/review edges. |
| **MacaAdkRunner** | `maca.adk_runner` | Runs the resumable ADK 2 `App` with `SqliteSessionService` (`.maca/adk_sessions.db`) and console HITL pause/resume loop. |
| **Telemetry** | `maca.telemetry` | Exports local OpenTelemetry node spans to `.maca/traces.db` via ADK 2's `SqliteSpanExporter`. |
| **ResearchRegistry** | `maca.agents.research_registry` | Houses the technology catalog, repo manifest detection, and table-driven package registry lookup handlers. |
| **BackendHealthService** | `maca.health` | Probes local and remote model connectivity and API status. |
| **LocalModelSelector** | `maca.local_model_selector` | Detects total system memory across Linux, Windows, and Unix, reserves 10 GB OS headroom, selects the optimal Gemma 4 Ollama model and context window (`num_ctx`), and persists settings to `~/.maca/local_model.env`. |
| **ModelRouter** | `maca.models.router` | Selects optimal model client based on complexity evaluation, overrides, and health status. |
| **HistoryCompactor** | `maca.history_compactor` | Deterministically compacts older conversation turns into a bounded rolling summary while retaining recent turns verbatim in agent payloads. |
| **TokenBudgeter** | `maca.token_budget` | Enforces pre-flight input token budgets with completion headroom and head+tail truncation to prevent silent local context truncation. |

## Workflow Stages & Pipeline
The multi-agent workflow is structured into cohesive stages coordinated by `WorkflowPipeline` (`src/maca/pipeline.py`):
1. **PlanningStage** (`src/maca/stages/planning.py`):
   - Evaluates complexity (`TaskClassifierAgent`).
   - Elicits framework bootstrap configuration (`ClarifierAgent`).
   - Builds a compact structural repository map (`RepoSummarizer`) and generates an implementation plan (`PlannerAgent`).
   - For medium, complex, and very complex tasks, drafts formal specification (`SpecAgent`) and pauses for user interactive review or `/cancel`.
2. **CodingStage** (`src/maca/stages/coding.py`):
   - Collects target file contents (with optional read-only reference skeleton summarization via `RepoSummarizer`).
   - Executes code generation (`SimpleCoderAgent` for simple tasks, `SpecCoderAgent` for complex tasks).
   - Runs iterative verification loop with `CodeCompletionVerifierAgent` (up to 10 iterations) to guarantee completeness.
   - Nudges coder with remaining items from `.maca/<task>/coder.todo` and delta-only file context (`maca.delta_context.build_delta_file_context`) so unmentioned unchanged files are compacted into 1-line summaries.
3. **ReviewStage** (`src/maca/stages/review.py`):
   - Flushes and checkpoints code to the staging directory (`.maca/<task>/staging/`) before the reviewer inspects them, checkpointing changes and recording metadata in `.maca/<task>/progress.md` and `.maca/<task>/task.json` while keeping the active workspace clean.
   - Audits changes with `ReviewerAgent` against the staged files and modified line blocks relative to the existing repository.
   - Runs reviewer correction loop (up to 10 iterations) until approved, passing delta-only file context via `maca.delta_context.build_delta_file_context` and updating staged files when nudging the coder to fix identified issues.
   - Upon final approval, `promote_staging_files` in `WorkflowPipeline` safely applies the staged files to the real repository.

## Framework Bootstrap Clarification, Global Knowledge Cache & Build Completeness
To prevent agents from relying on stale hardcoded defaults or generating incomplete single-file scaffolding when bootstrapping new projects:
- **Global Knowledge Store (`~/.maca/knowledge/`) with 24h Lazy Refresh**:
  - `src/maca/knowledge_store.py` persists per-technology records atomically under `~/.maca/knowledge/<tech>.json` (overridable via `MACA_KNOWLEDGE_DIR`, TTL via `MACA_KNOWLEDGE_TTL_HOURS=24`), capturing `latest_version`, `lts_version`, `release_date`, `recommended_defaults`, `build_requirements`, `official_sources`, `examples`, and `refreshed_at`.
  - As the **first step** during greenfield project bootstrapping, `ClarifierAgent` consults `~/.maca/knowledge/` via `ResearcherAgent.research_for_bootstrap(...)` (backed by the registry lookup dispatch in `src/maca/agents/research_registry.py`). Fresh entries (`< 24h`) are reused immediately; missing or stale (`>= 24h`) entries are lazily refreshed from official registries/release APIs across **any** language or framework (`endoflife.date`, `repo1.maven.org`, `api.adoptium.net`, `services.gradle.org`, `pypi.org`, `registry.npmjs.org`, `nodejs.org`, `go.dev`, `proxy.golang.org`, `crates.io`, `rubygems.org`, `repo.packagist.org`, `api.nuget.org`, `hex.pm`, `pub.dev`, `api.github.com`) — plus dynamic LLM-guided registry discovery for unlisted stacks — with graceful stale-cache/offline fallback.
- **Zero Hardcoded Versions & Custom User Version Compatibility Check**:
  - Interactive clarifying prompts allow users to accept researched latest/LTS defaults OR type any **custom version** directly (`choices=None` on version prompts in `ClarifierAgent` and `FrameworkBootstrapClarifier`).
  - Selected/custom versions and all prior choices are fed back to `ResearcherAgent.validate_bootstrap_compatibility(...)` in `PlanningStage.clarify_task`:
    - Resolves the exact release date for the user's chosen version(s) and checks whether the active model was trained on them (`evaluate_model_tech_coverage`).
    - **Model-trained:** verifies cross-component compatibility and compatible build-tool/wrapper versions directly with the active model.
    - **Post-cutoff / uncertain:** searches official authoritative sources (`WebAccessTool` + `~/.maca/knowledge/`) with all prior choices in context to verify compatibility, determine compatible build-tool versions, surface warnings/adjustments interactively, and inject version-tailored examples into every stage (recorded under `stage="compatibility_check"` in `.maca/<task>/research_trace.json`).
- **Complete Build-System & Wrapper Scaffolding (`src/maca/model_knowledge.py`)**:
  - **Gradle**: requires `build.gradle.kts`/`build.gradle`, `settings.gradle.kts`/`settings.gradle`, `gradlew`, `gradlew.bat`, and `gradle/wrapper/gradle-wrapper.properties`.
  - **Maven**: requires `pom.xml`, `mvnw`, `mvnw.cmd`, and `.mvn/wrapper/maven-wrapper.properties`.
  - **Node / TypeScript / Next.js / React / Vue / Angular / Svelte**: requires `package.json` (`scripts`, `engines`, `packageManager`), `tsconfig.json` (when TypeScript), and framework config (`next.config.*` / `vite.config.*`).
  - **Python / Go / Rust / .NET / Ruby / PHP / Elixir / Dart-Flutter / Swift**: requires PEP 621 `pyproject.toml` + `.python-version`, `go.mod` + `Makefile`, `Cargo.toml` + `rust-toolchain.toml`, `global.json` + `*.sln`/`*.csproj`, `Gemfile` + `.ruby-version`, `composer.json` + `phpunit.xml`, `mix.exs` + `.tool-versions`, `pubspec.yaml`, or `Package.swift`.
- **Model Training-Cutoff Check & Role-Specific Example Injection**:
  - `LocalGemmaClient`, `GeminiClient`, and `ClaudeClient` expose `get_knowledge_cutoff()` (backed by `MACA_MODEL_KNOWLEDGE_CUTOFF`, Ollama `/api/show` metadata, or model-family metadata).
  - `PlanningStage.clarify_task` evaluates `evaluate_model_tech_coverage(...)` against the target versions' release dates. Whenever a target technology post-dates (or cannot be verified for) the active model's training cutoff, `ResearcherAgent.get_version_examples(...)` retrieves or refreshes concise official examples and injects role-appropriate blocks (`plan`, `spec`, `code`, `tests`, `verify`, `review`, `build`) into every stage within `TokenBudgeter` limits, tracing the check in `.maca/<task>/research_trace.json`.
- **Universal Context Propagation**: Resolved selections (`bootstrap_config`, `tech_context`, `model_coverage`, `version_examples`) are persisted in `TaskContext` (and preserved across `maca continue` / `resume_task()`) and formatted via `format_tech_context_block` (`src/maca/stages/common.py`) for **every agent** (`PlannerAgent`, `SpecAgent`, `SimpleCoderAgent`, `SpecCoderAgent`, `CodeCompletionVerifierAgent`, `ReviewerAgent`).

## Google ADK 2 Workflow Graph, Runner & Local Tracing
- **Resumable Workflow Graph (`src/maca/adk_workflow.py`)**: Defines 12 module-scoped ADK 2 `@node` functions wired via `Edge` transitions inside `create_maca_workflow()`, including native `RequestInput` HITL pauses (`intake_permission`, `spec_approval_hitl`) and cyclic verification/review edges (`verify_completion -> coder [nudge]`, `reviewer -> coder_revision -> reviewer [revise]`).
- **ADK App & Console Runner (`src/maca/agent.py`, `src/maca/adk_runner.py`)**: Exposes `app = App(name="maca", root_agent=root_agent, resumability_config=ResumabilityConfig(is_resumable=True))` for both `MacaAdkRunner` (console CLI) and `maca --ui` / `adk web src` (local Dev Web UI). Sessions persist in `.maca/adk_sessions.db` via `SqliteSessionService`.
- **OpenTelemetry Local Tracing (`src/maca/telemetry.py`)**: Exports node spans to `.maca/traces.db` using ADK 2's `SqliteSpanExporter` wrapped in a switchable global exporter with explicit connection shutdown (`close_local_telemetry()`) for cross-OS file-handle safety.
- **Registry Lookup & Tech Catalog (`src/maca/agents/research_registry.py`)**: Houses the ecosystem technology catalog, repository manifest detector (`detect_repo_tech_stack`), table-driven package registry lookup handlers (`_REGISTRY_HANDLERS`), and JSON extraction helpers shared by `ResearcherAgent` and `ClarifierAgent`.

## Architectural Enforcement
A dedicated unit test (`tests/test_no_cross_agent_calls.py`) parses the AST of all `src/maca/agents/*.py` source files to verify that agents never directly import or invoke peer coding agents — only `ResearcherAgent` may be consulted point-to-point via `BaseAgent.consult_researcher(...)` (and `ClarifierAgent` may use `FrameworkBootstrapClarifier` fallback). All multi-stage handoffs flow exclusively through the ADK 2 `Workflow` graph.

## Task Progress & Todo Checklists (.todo)
To ensure reliable recovery and avoid re-executing already completed work during multi-round nudge cycles:
- All task metadata is isolated strictly under `.maca/` and `.maca/<task>/` (where `<task>` is generated via `WorkspaceManager.generate_task_slug` with a deterministic 6-character SHA-256 suffix for long descriptions to prevent prefix truncation collisions):
  - `.maca/tasks.json` – Timestamped per-working-directory registry of tasks (`task_id`, `task_name`, `task_description`, `complexity`, `stage`, `status`, `updated_at_ts`) used by `TaskStore` for the `continue` prompt flow.
  - `.maca/<task>/plan.md` – Markdown implementation plan.
  - `.maca/<task>/spec.md` – Technical specification document.
  - `.maca/<task>/<agent>.todo` – Step-by-step checklist tracking completion status per agent.
  - `.maca/<task>/staging/` – Staging directory checkpointing generated and revised files before reviewer approval.
  - `.maca/<task>/progress.md` – Human-readable stage progress log.
  - `.maca/<task>/task.json` – Machine-readable state, metadata, and agent updates.
- Staging and task directories can be pruned on demand via `WorkspaceManager.cleanup_tasks(...)`, the `maca --clean` CLI flag, or the `/clean` interactive command.
- The **CoderAgent** initializes `.maca/<task>/coder.todo` directly from the implementation plan or specification.
- As files are generated and tasks are completed, the checklist entries transition from `- [ ]` to `- [x]`.
- When nudged (e.g. by the completion verifier or reviewer), the agent receives its current `.todo` checklist and continuation instructions explicitly instructing it **not to start over**, but to resume execution starting from the pending tasks and nudge requirements.
- **Compact `.todo` Prompt Formatting**: Before injecting `.maca/<task>/coder.todo` into coder continuation/nudge prompts, `format_compact_todo` (`src/maca/todo.py`) collapses completed `- [x]` items (when 2 or more steps are already done) into a concise 1-line progress header (`Completed: X/Y steps`) while preserving section headings and all remaining `- [ ]` items verbatim. The full checklist continues to be persisted on disk in `.maca/<task>/coder.todo`.

## Structured Context Management (`TaskContext`) & Allowed Directory
To provide context engineering and explicit repository boundaries across agent invocations:
- **`src/maca/context.py`** manages a `TaskContext` payload containing:
  - `task`: The task description and user requirements.
  - `task_name`: Safe task identifier used for `.maca/<task>/` directories.
  - `complexity`: Evaluated task complexity (`SIMPLE`, `MEDIUM`, `COMPLEX`, `VERY_COMPLEX`).
  - `repo_path`: Absolute path of the target workspace repository (permitted for modifications).
  - `allowed_directory`: Root directory boundary permitted for reading context files (defaults to `"."`).
  - `plan` & `spec`: Structured implementation plan and formal specification documents.
  - `bootstrap_config`: Resolved architectural choices (framework, build tool, build wrapper, runtime version, language).
  - `tech_context`: Structured, universal technology & build-system context (language, framework, versions, required build/wrapper files, build commands, official sources, and knowledge cache hits/refreshes) passed to every agent across Stages 1–3.
  - `model_coverage`: Model training-cutoff evaluation (`model_id`, `model_knowledge_cutoff`, `needs_examples`, `post_cutoff_technologies`, `uncertain_technologies`, `covered_technologies`, `examples_injected`).
  - `version_examples`: Role-targeted concise official examples (`plan`, `spec`, `code`, `tests`, `verify`, `review`, `build`) injected whenever `model_coverage.needs_examples` is True.
  - `history_summary`: Rolling bullet summary of compacted older conversation turns populated automatically when conversation history exceeds the recent-turn window (`MACA_HISTORY_RECENT_TURNS`, default `3`).
  - `todo_status`: Aggregated checklist status across all agents from `.maca/<task>/<agent>.todo`.
  - `agent_updates`: Status dictionary tracking completion (`completed: bool`) and details from each agent.
- Every ADK 2 workflow node reads and persists this structured context in session state, and each stage records completion and update metadata in `TaskContext` and `.maca/<task>/task.json`.
- **Compact Context Deduplication**: When `build_agent_payload` (`src/maca/stages/common.py`) constructs stage payloads where `plan`, `spec`, or `plan_or_spec` are already provided as top-level keys, it serializes `payload["context"]` via `TaskContext.to_compact_dict(omit_plan=..., omit_spec=...)`. Omitted bodies are replaced with lightweight metadata (`plan_omitted`/`plan_chars` and `spec_omitted`/`spec_chars`) to avoid duplicating large plan/spec text in agent payloads, while `TaskContext.to_dict()` remains full and unchanged for `.maca/<task>/task.json` persistence.
- **Strict Directory & Workspace Enforcement**: Every agent (via `BaseAgent.read_file`) and `WorkspaceManager.read_file` verify that any file read resides strictly under the `allowed_directory` (read-only boundary). For modifications, `BaseAgent.write_file` and `WorkspaceManager.write_file` / `apply_changes` verify that modifications reside strictly within the target `workspace` (`repo_path`), preventing sandbox escapes. Attempts to read outside `allowed_directory` or write outside `workspace` are automatically rejected.

## Pre-Flight Token Budgeting
To prevent local runtimes (such as Ollama/Gemma) from silently truncating prompts while keeping cloud models unconstrained by small local defaults:
- **`src/maca/token_budget.py`** provides deterministic token estimation (`estimate_tokens`), output-headroom calculation (`compute_input_budget`), and budget enforcement (`enforce_token_budget` returning a frozen `TokenBudgetResult`).
- **Model-Aware Context Discovery**:
  - `LocalGemmaClient.get_context_window()` queries Ollama `POST /api/show` (3s timeout, cached in-memory per `(url, model)`) to inspect `model_info` `*.context_length` and `parameters` `num_ctx`, capping with `OLLAMA_NUM_CTX` when configured and falling back gracefully to `CONTEXT_TOKEN_BUDGET` when offline or in mock mode.
  - `GeminiClient.get_context_window()` and `ClaudeClient.get_context_window()` return smart configured defaults (`MACA_GEMINI_CONTEXT_WINDOW`, default `50000`; `MACA_CLAUDE_CONTEXT_WINDOW`, default `50000`) with zero cloud metadata API calls.
- **`BaseAgent._resolve_context_budget` & `BaseAgent._generate`** resolve the active model's context window (honoring `CONTEXT_BUDGET_ENABLED` and explicit `MACA_CONTEXT_TOKEN_BUDGET` overrides) and run pre-flight token budgeting before invoking `model_client.generate(...)` across all `BaseAgent` subclasses (`PlannerAgent`, `SpecAgent`, `SimpleCoderAgent`, `SpecCoderAgent`, `ReviewerAgent`, `ClarifierAgent`, `CodeCompletionVerifierAgent`).
- When estimated input tokens fit within the budget, prompts and system instructions pass through untouched. When over budget, `system_instruction` is preserved alongside the opening task/plan (head) and closing directives/nudges (tail) of the prompt, inserting an explicit `[... truncated N chars to fit context budget ...]` marker and logging an actionable warning.
- Configured via `MACA_CONTEXT_TOKEN_BUDGET` (optional global override; `0` disables), `OLLAMA_NUM_CTX`, `MACA_GEMINI_CONTEXT_WINDOW`, `MACA_CLAUDE_CONTEXT_WINDOW`, `MACA_CONTEXT_OUTPUT_RESERVE_RATIO` (default `0.30`, clamped to `0.05..0.80`), and `MACA_CONTEXT_BUDGET_ENABLED` (default `true`).

---

## Verification & Quality Gates

Environment and dependencies are managed with `uv` (`pyproject.toml` + `uv.lock`; run `uv sync --locked` to provision `.venv`). Before committing or submitting changes, run `make build` / `./local/scripts/build.sh` on Linux/Unix/macOS (or `make check` for fast local iteration without E2E), `.\local\scripts\build.ps1` on Windows PowerShell, or validate each gate manually via `uv run`. GitHub Actions runs the same static analysis, unit tests, and E2E tests via `astral-sh/setup-uv` across **Linux** (`ci-linux.yml`, `gemma4:e2b`), **Windows** (`ci-windows.yml`, `gemma4:e2b`), and **macOS** (`ci-macos.yml`, `gemma2:2b-instruct-q4_K_M`) via `reusable-test.yml`:

### Linux / Unix
```sh
# 1. Run all unit tests
uv run python -m unittest discover -s tests -v

# 2. Linting and formatting checks
uv run ruff check .
uv run ruff format --check .

# 3. Static type analysis
uv run mypy src

# 4. Security vulnerability audit
uv run bandit -c pyproject.toml -r src/

# 5. ADK 2 output quality eval suite
uv run python -m maca.eval_runner

# 6. E2E tests (gates on Ollama readiness)
uv run python local/scripts/validate_ollama_e2e.py
```

Single one-liner:
```sh
uv run python -m unittest discover -s tests -v && uv run python -m maca.eval_runner && uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run bandit -c pyproject.toml -r src/ && uv run python local/scripts/validate_ollama_e2e.py
```

### Windows (PowerShell)
```powershell
# 1. Run all unit tests
uv run python -m unittest discover -s tests -v

# 2. Linting and formatting checks
uv run ruff check .
uv run ruff format --check .

# 3. Static type analysis
uv run mypy src

# 4. Security vulnerability audit
uv run bandit -c pyproject.toml -r src/

# 5. E2E tests (gates on Ollama readiness)
uv run python local/scripts/validate_ollama_e2e.py
```

Single one-liner (PowerShell 7+):
```powershell
uv run python -m unittest discover -s tests -v && uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run bandit -c pyproject.toml -r src/ && uv run python local/scripts/validate_ollama_e2e.py
```

