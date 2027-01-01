# Architecture Overview

**Swainiti** coordinates specialized planning, coding, verification, and review agents through a resumable multi-stage workflow ([adk_workflow.py](../src/swainiti/adk_workflow.py), [adk_runner.py](../src/swainiti/adk_runner.py), built on `google-adk`). Interactive human approvals, iterative verification/review loops, SQLite session checkpointing (`.swainiti/adk_sessions.db`), and local OpenTelemetry tracing (`.swainiti/traces.db`) run in-process, complemented by direct point-to-point consultation with `ResearcherAgent` (`BaseAgent.consult_researcher`) logged to `.swainiti/<task>/research_trace.json`.

## System Overview

### System Context

```mermaid
%%{init: {'c4': {'c4ShapeMargin': 65, 'c4ShapePadding': 14, 'messageFontSize': 12}}}%%
C4Context
    title Swainiti — System Context

    Person(dev, "Developer", "Submits tasks and<br/>approves changes")

    Boundary(local, "Local Machine (Default)") {
        System_Ext(fs, "Workspace & ~/.swainiti/", "Git repo, SQLite,<br/>staging & cache")
        System(swainiti, "Swainiti", "Local-first coding<br/>CLI & REPL")
        System_Ext(ollama, "Local LLM", "Ollama Gemma 4<br/>default & fallback")
    }

    Boundary(remote, "Optional Cloud & Web") {
        System_Ext(cloud, "Cloud LLMs", "Gemini 4 & Claude<br/>complex tasks")
        System_Ext(docs_api, "Official Docs", "PyPI, npm, Maven,<br/>endoflife.date")
    }

    Rel(dev, swainiti, "TTY")
    Rel(swainiti, fs, "I/O")
    Rel(swainiti, ollama, "Local")
    Rel(swainiti, cloud, "Cloud")
    Rel(swainiti, docs_api, "Docs")

    UpdateRelStyle(dev, swainiti, $offsetX="20", $offsetY="-10")
    UpdateRelStyle(swainiti, fs, $offsetX="0", $offsetY="-16")
    UpdateRelStyle(swainiti, ollama, $offsetX="0", $offsetY="-16")
    UpdateRelStyle(swainiti, cloud, $offsetX="-20", $offsetY="-10")
    UpdateRelStyle(swainiti, docs_api, $offsetX="24", $offsetY="0")
    UpdateLayoutConfig($c4ShapeInRow="3", $c4BoundaryInRow="1")
```

### System Containers

```mermaid
%%{init: {'c4': {'c4ShapeMargin': 65, 'c4ShapePadding': 14, 'messageFontSize': 12}}}%%
C4Container
    title Swainiti — System Containers

    Person(dev, "Developer", "Terminal / TTY")

    Boundary(local_machine, "Local Machine (Default)") {
        Container(cli, "CLI & REPL", "Python / Rich", "Flags, REPL &<br/>interactive TTY")
        Container(runner, "Workflow Runner", "Python / SQLite", "Stages 0-3, HITL<br/>& OTel spans")
        ContainerDb(storage, "Workspace & .swainiti/", "FS / SQLite", "Repo, staging,<br/>DBs & ~/.swainiti/")
        Container(stages, "Coding Stages", "Python", "Clarifier, Planner,<br/>Coder, Reviewer")
        System_Ext(ollama, "Local LLM", "Ollama Gemma 4<br/>default & fallback")
        Container(router, "Router & Research", "Python / httpx", "Local-first routing<br/>& A2A web lookup")
    }

    Boundary(cloud_remote, "Optional Cloud & Web") {
        System_Ext(cloud, "Cloud LLMs", "Gemini 4 & Claude<br/>complex tasks")
        System_Ext(docs_api, "Official Docs", "PyPI, npm, Maven,<br/>endoflife.date")
    }

    Rel(dev, cli, "TTY")
    Rel(cli, runner, "Run")
    Rel(runner, storage, "State")
    Rel(runner, stages, "Stages")
    Rel(stages, storage, "I/O")
    BiRel(stages, router, "Route")
    Rel(router, ollama, "Local")
    Rel(router, cloud, "Cloud")
    Rel(router, docs_api, "Docs")

    UpdateRelStyle(dev, cli, $offsetX="-28", $offsetY="0")
    UpdateRelStyle(cli, runner, $offsetX="0", $offsetY="-16")
    UpdateRelStyle(runner, storage, $offsetX="-20", $offsetY="-12")
    UpdateRelStyle(runner, stages, $offsetX="28", $offsetY="0")
    UpdateRelStyle(stages, storage, $offsetX="0", $offsetY="-16")
    UpdateRelStyle(stages, router, $offsetX="28", $offsetY="0")
    UpdateRelStyle(router, ollama, $offsetX="0", $offsetY="-16")
    UpdateRelStyle(router, cloud, $offsetX="-22", $offsetY="-12")
    UpdateRelStyle(router, docs_api, $offsetX="24", $offsetY="0")
    UpdateLayoutConfig($c4ShapeInRow="2", $c4BoundaryInRow="1")
```

---

## Stage-by-Stage Architecture

### Stage 0: Intake, Resume, and Model Routing

Resolves `CONTINUE` vs `NEW_TASK` intent, enforces workspace permission via human-in-the-loop confirmation, classifies complexity, and routes to the optimal healthy model backend.

```mermaid
%%{init: {'c4': {'c4ShapeMargin': 65, 'c4ShapePadding': 14, 'messageFontSize': 12}}}%%
C4Component
    title Stage 0 — Intake & Routing

    Person(dev, "Developer", "Prompt & consent")

    Container_Boundary(s0, "Stage 0: Intake, Resume & Routing") {
        Component(intake, "Permission Gate", "HITL Gate", "Checks permissions<br/>or asks consent")
        Component(intent, "Intent Classifier", "Python", "CONTINUE vs<br/>NEW_TASK")
        Component(classify, "Task Classifier", "Workflow Step", "Classifies task or<br/>restores context")
        ComponentDb(store, "Task Store", "tasks.json", "Recent tasks &<br/>resume metadata")
        Component(router, "Model Router", "Python", "Local Gemma 4 first;<br/>cloud on complex")
        Component(health, "Health & RAM", "Python", "Probes APIs &<br/>selects Gemma 4")
    }

    Rel(dev, intake, "HITL")
    Rel(dev, intent, "Prompt")
    Rel(intake, classify, "ok")
    Rel(intent, store, "Lookup")
    Rel(classify, store, "Save")
    Rel(classify, router, "Route")
    Rel(health, router, "Status")

    UpdateRelStyle(dev, intake, $offsetX="-24", $offsetY="0")
    UpdateRelStyle(dev, intent, $offsetX="18", $offsetY="-12")
    UpdateRelStyle(intake, classify, $offsetX="-20", $offsetY="0")
    UpdateRelStyle(intent, store, $offsetX="30", $offsetY="0")
    UpdateRelStyle(classify, store, $offsetX="0", $offsetY="-16")
    UpdateRelStyle(classify, router, $offsetX="-28", $offsetY="0")
    UpdateRelStyle(health, router, $offsetX="0", $offsetY="-16")
    UpdateLayoutConfig($c4ShapeInRow="2", $c4BoundaryInRow="1")
```

- **Routing policy:** `SIMPLE` → local Gemma 4; `MEDIUM` → Google Gemini 4 Hydrogen (`gemini-4-hydrogen`, fallback Claude → Gemma); `COMPLEX` / `VERY_COMPLEX` → Anthropic Claude (`claude-opus-5-5`, fallback Gemini 4 Neon `gemini-4-neon` → Gemma).

---

### Stage 1: Planning and Specification (`PlanningStage`)

Runs agentic brownfield tech-stack discovery (`TechDiscoveryAgent` in `src/swainiti/tech_discovery.py` — inspecting file types & counts, build files, `AGENTS.md`/`CLAUDE.md`/`README.md`, and on-demand dependency manifests/lockfiles, cached in `.swainiti/repo-tech.md` with `is_greenfield = False`) or greenfield Clarifier Q&A, checks model training cutoffs via `ResearcherAgent`, builds an AST/regex repository map, generates `plan.md`, and (for `MEDIUM`+ tasks) consults `ResearcherAgent` to produce `spec.md` with a human-editable `## Implementation Tasks` sub-task complexity and dependency DAG (`[COMPLEXITY: ...] [DEPENDS: ...] [FILES: ...]`) plus a mandatory `## Automated Testing Specification` prepared/reviewed by `QAEngineerAgent` before human approval.

```mermaid
%%{init: {'c4': {'c4ShapeMargin': 65, 'c4ShapePadding': 14, 'messageFontSize': 12}}}%%
C4Component
    title Stage 1 — Planning & Spec

    Person(dev, "Developer", "Q&A & spec sign-off")

    Container_Boundary(s1, "Stage 1: Planning & Specification") {
        Component(clarify_n, "Clarifier & Discovery", "Workflow Step", "Brownfield scan,<br/>Q&A & cutoff")
        Component(researcher, "Researcher", "A2A / Registry", "24h knowledge &<br/>cutoff examples")
        Component(plan_n, "Planner", "Workflow Step", "Drafts structured<br/>plan.md")
        Component(spec_n, "Spec & Approval", "HITL Gate", "Drafts spec.md &<br/>pauses for review")
        Component(summarizer, "Repo Summarizer", "AST / Regex", "Compact symbol<br/>repo map")
        ComponentDb(artifacts, "Task Artifacts", ".swainiti/<task>/", "plan.md, spec.md,<br/>*.todo, trace")
    }

    Rel(dev, clarify_n, "Q&A")
    Rel(clarify_n, researcher, "Lookup")
    Rel(clarify_n, plan_n, "Context")
    Rel(plan_n, summarizer, "Map")
    Rel(plan_n, spec_n, "Spec")
    Rel(spec_n, researcher, "Lookup")
    Rel(spec_n, artifacts, "Save")

    UpdateRelStyle(dev, clarify_n, $offsetX="-24", $offsetY="0")
    UpdateRelStyle(clarify_n, researcher, $offsetX="0", $offsetY="-16")
    UpdateRelStyle(clarify_n, plan_n, $offsetX="-32", $offsetY="0")
    UpdateRelStyle(plan_n, summarizer, $offsetX="-24", $offsetY="0")
    UpdateRelStyle(plan_n, spec_n, $offsetX="0", $offsetY="-16")
    UpdateRelStyle(spec_n, researcher, $offsetX="30", $offsetY="0")
    UpdateRelStyle(spec_n, artifacts, $offsetX="24", $offsetY="0")
    UpdateLayoutConfig($c4ShapeInRow="2", $c4BoundaryInRow="1")
```

- **Artifacts:** `.swainiti/<task>/clarifier.todo`, `plan.md`, `planner.todo`, `spec.md`, `spec.todo`, `research_trace.json`.
- **Resume & `SIMPLE` fast-path:** Resuming reloads existing `plan.md` / `spec.md`; `SIMPLE` tasks skip specification and reuse `plan.md` directly.

---

### Stage 2: Coding, Verification, and QA Build/Test Gate (`CodingStage` & `QAStage`)

Parses per-subtask complexity and dependency tags from `spec.md` into a validated `TaskDAG` (`src/swainiti/task_dag.py`) and executes sub-tasks sequentially in topological order via `SpecCoderAgent` (writing unit tests alongside source modules as part of implementation, not as an afterthought)—routing `SIMPLE` sub-tasks locally to Gemma 4 and escalating only genuinely harder sub-tasks (`MEDIUM`+) via `ModelRouter`, passing completed upstream files forward into downstream sub-tasks, supporting sandboxed `[DELETE: path]` directives (whole-file or in-file snippet removal confined strictly to the approved workspace), and staging incrementally. Standalone `SIMPLE` tasks (skipping specification) use `SimpleCoderAgent` on `plan.md`, and legacy/untagged specs fall back cleanly to single-pass execution. `CodeCompletionVerifierAgent` runs isolated compilation, build, and unit-test verification (`src/swainiti/test_runner.py` across Python, Maven, Gradle, Go, Rust, Node) before confirming spec completion so broken builds or failing unit tests loop straight back to Coder immediately. Next, **`QAEngineerAgent` (`QAStage`)** audits test-spec scope completeness against `## Automated Testing Specification`, adds/updates missing integration or edge-case tests (or requests Coder updates via `[NEEDS_CODE_REVISION: ...]`), re-runs isolated build & tests, records `.swainiti/<task>/test_report.md` and `qa.todo`, and automatically consults `ResearcherAgent` with compiler/runtime errors on retries (`attempt >= 2` or post-rollback)—blocking Stage 3 (`ReviewerAgent`) entirely if compile, build, or any test fails.

```mermaid
%%{init: {'c4': {'c4ShapeMargin': 65, 'c4ShapePadding': 14, 'messageFontSize': 12}}}%%
C4Component
    title Stage 2 — Coding, Verification & QA Gate

    Container_Boundary(s2, "Stage 2: Coding, Verification & QA Gate") {
        Component(dag_sched, "Task DAG Scheduler", "swainiti.task_dag", "Topological order &<br/>per-task routing")
        Component(researcher_2, "Researcher", "A2A / Registry", "Official APIs &<br/>testing idioms")
        Component(coder_n, "Coder", "Workflow Step", "SpecCoder (DAG) or<br/>SimpleCoder (plan)")
        Component(verify_n, "Completion Verifier", "Workflow Step", "Compiles, runs tests<br/>& checks spec steps")
        Component(qa_n, "QA Engineer & Gate", "swainiti.agents.qa", "Audits test scope &<br/>verifies full suite")
        ComponentDb(staging, "Staging & QA Docs", ".swainiti/<task>/", "staging/*, qa.todo<br/>& test_report.md")
    }

    Rel(dag_sched, coder_n, "Next")
    Rel(coder_n, researcher_2, "Lookup")
    BiRel(coder_n, verify_n, "Nudge")
    Rel(verify_n, qa_n, "Verify")
    BiRel(qa_n, coder_n, "Fix")
    Rel(qa_n, researcher_2, "Lookup")
    Rel(qa_n, staging, "Report")

    UpdateRelStyle(dag_sched, coder_n, $offsetX="-26", $offsetY="0")
    UpdateRelStyle(coder_n, researcher_2, $offsetX="20", $offsetY="-10")
    UpdateRelStyle(coder_n, verify_n, $offsetX="0", $offsetY="-16")
    UpdateRelStyle(verify_n, qa_n, $offsetX="-24", $offsetY="0")
    UpdateRelStyle(qa_n, coder_n, $offsetX="-28", $offsetY="0")
    UpdateRelStyle(qa_n, researcher_2, $offsetX="26", $offsetY="0")
    UpdateRelStyle(qa_n, staging, $offsetX="0", $offsetY="-16")
    UpdateLayoutConfig($c4ShapeInRow="2", $c4BoundaryInRow="1")
```

---

### Stage 3: Pre-Review Staging, Audit, and Workspace Promotion (`ReviewStage`)

Engaged **only after `QAStage` confirms code compiles, builds, and all automated tests pass**. Checkpoints all staged changes while keeping the active repository clean, consults `ResearcherAgent` for official review standards, audits **both source and automated test code** alongside the passing `test_report.md` in a revision loop (routing Coder revisions back through `QAStage` to re-verify tests before re-review, max 10 iterations), and atomically promotes approved files to the workspace.

```mermaid
%%{init: {'c4': {'c4ShapeMargin': 65, 'c4ShapePadding': 14, 'messageFontSize': 12}}}%%
C4Component
    title Stage 3 — Review & Promotion

    Container_Boundary(s3, "Stage 3: Review & Atomic Promotion") {
        Component(pre_n, "Pre-Review Staging", "Workflow Step", "Checkpoints staging<br/>& progress.md")
        Component(researcher_3, "Researcher", "A2A / Registry", "Official APIs &<br/>review standards")
        Component(fix_n, "Coder Revision", "Workflow Step", "Applies fixes via<br/>nudge_coder()")
        Component(rev_n, "Reviewer", "Workflow Step", "Audits staged files<br/>& line blocks")
        Component(ws_mgr, "Workspace Mgr", "Python", "Sandbox checks &<br/>atomic promotion")
        Component(prom_n, "Workspace Promoter", "Workflow Step", "Finalizes task &<br/>triggers promotion")
        ComponentDb(repo, "Target Repo", "Filesystem", "Updated only when<br/>APPROVED")
    }

    Rel(pre_n, rev_n, "Staged")
    Rel(rev_n, researcher_3, "Lookup")
    BiRel(rev_n, fix_n, "Revise")
    Rel(rev_n, prom_n, "Done")
    Rel(prom_n, ws_mgr, "Promote")
    Rel(ws_mgr, repo, "Write")

    UpdateRelStyle(pre_n, rev_n, $offsetX="-18", $offsetY="-10")
    UpdateRelStyle(rev_n, researcher_3, $offsetX="30", $offsetY="0")
    UpdateRelStyle(rev_n, fix_n, $offsetX="0", $offsetY="-16")
    UpdateRelStyle(rev_n, prom_n, $offsetX="24", $offsetY="0")
    UpdateRelStyle(prom_n, ws_mgr, $offsetX="0", $offsetY="-16")
    UpdateRelStyle(ws_mgr, repo, $offsetX="-26", $offsetY="0")
    UpdateLayoutConfig($c4ShapeInRow="2", $c4BoundaryInRow="1")
```

---

## Components & Responsibilities

| Component | Module | Responsibility |
| :--- | :--- | :--- |
| **Orchestrator / Pipeline** | `swainiti.orchestrator`, `swainiti.pipeline` | High-level coordinator exposing `run_task()` / `resume_task()`. |
| **Workflow Graph & Runner** | `swainiti.adk_workflow`, `swainiti.adk_runner`, `swainiti.agent` | Resumable multi-stage workflow graph, HITL approval gates, and SQLite sessions (`.swainiti/adk_sessions.db`). |
| **Telemetry** | `swainiti.telemetry` | Exports local OpenTelemetry spans (including `gen_ai.request.model`, `swainiti.model_backend` (`local` / `cloud`), and `gen_ai.usage.*` / `swainiti.usage.*` token attributes) to `.swainiti/traces.db` with explicit connection shutdown (`close_local_telemetry()`). |
| **IntentClassifier / TaskStore** | `swainiti.intent`, `swainiti.task_store` | Detects `CONTINUE` (including direct conversation ID extraction via `continue <id>` / `resume <id>`) vs `NEW_TASK` and tracks per-workspace task history in `.swainiti/tasks.json` with reverse-chronological pagination (`list_tasks_page`, 10 per page) and ID lookup (`get_task_by_id`). |
| **TaskClassifierAgent** | `swainiti.agents.task_classifier` | Classifies complexity (`SIMPLE`, `MEDIUM`, `COMPLEX`, `VERY_COMPLEX`). |
| **TechDiscovery / Clarifier / CodebaseExplorer** | `swainiti.tech_discovery`, `swainiti.agents.clarifier`, `swainiti.agents.codebase_explorer`, `swainiti.clarifier` | Agentic `TechDiscoveryAgent` (stack discovery cached in `.swainiti/repo-tech.md`), read-only `CodebaseExplorerAgent` (repo-wide symbol/keyword search, bounded file inspection, caller & existing test localization, ambiguity HITL Q&A, prioritized repo maps, and brownfield `plan_approval_hitl` confirmation without prior `.swainiti/` or `spec.md`), and `ClarifierAgent` (greenfield bootstrap Q&A using `~/.swainiti/knowledge/` plus lightweight functional requirements & brownfield contract clarification: 0-turn auto-skip when unambiguous, 1–3 capped questions with repo-grounded defaults, persisted in `TaskContext.clarified_requirements` and propagated across `Planner`, `SpecWriter`, `Coder`, and `QAEngineer`). |
| **ResearcherAgent / Registry / ToolchainProbe** | `swainiti.agents.researcher`, `swainiti.agents.research_registry`, `swainiti.toolchain_probe`, `swainiti.tools.web_access` | Point-to-point authoritative web researcher (`WebAccessTool` auto-allowed for official registries/docs without prompts, plus Google Search official-docs discovery & URL following via Programmable Search JSON API or Gemini Google Search grounding with SSRF/third-party blog filtering), cached local host toolchain probing, staged/workspace manifest & plugin registry lookup (same-major aware), cutoff evaluator, and version-specific example synthesizer. |
| **TechSkills** | `swainiti.tech_skills` | Modular language/framework skill modules (`python`, `go`, `jvm`, `spring_boot`, `node_ts`, `rust`) dynamically detected from `TaskContext`, files, or prompts and injected per agent role. |
| **KnowledgeStore / ModelKnowledge** | `swainiti.knowledge_store`, `swainiti.model_knowledge` | Atomic `~/.swainiti/knowledge/` cache (24h TTL), model cutoff checks (`evaluate_model_tech_coverage`), and build-wrapper completeness rules. |
| **Planner / RepoSummarizer / Spec** | `swainiti.agents.planner`, `swainiti.repo_summarizer`, `swainiti.agents.spec` | Builds compact AST/regex repo map, generates `plan.md`, and drafts `spec.md` with per-subtask complexity & dependency DAG tags for `MEDIUM`+ tasks. |
| **TaskRefiner / Interrupt Handler** | `swainiti.agents.refiner`, `swainiti.task_refiner`, `swainiti.adk_runner` | Captures mid-task `Ctrl+C`/`SIGTERM` interrupts against live `WorkflowCheckpoint` state, computes exact `plan.md`/`spec.md` unified diffs, infers user intent via structured `TaskRefinementOutput`, double-checks ambiguous/destructive changes with the user, applies targeted deltas or replans, or stops with either saved WIP + `swainiti --resume <task_id>` hint or full WIP cleanup (`WorkspaceManager.cleanup_task` + `TaskStore.delete_task`). |
| **TaskDAG Scheduler** | `swainiti.task_dag` | Parses `[COMPLEXITY: ...]`, `[DEPENDS: ...]`, and `[FILES: ...]` from `spec.md`, runs Kahn's topological sort with cycle handling, and schedules sub-tasks sequentially as upstream dependencies complete. |
| **QAEngineer / TestRunner** | `swainiti.agents.qa`, `swainiti.stages.qa`, `swainiti.test_runner` | Prepares Stage 1 `Automated Testing Specification`, consults `ResearcherAgent` for testing best practices/commands, writes automated tests, requests Coder testability revisions, runs isolated subprocess compile/build/test execution with timeout process-tree cleanup, and triages failures before Reviewer engagement. |
| **Coder / Verifier / Reviewer** | `swainiti.agents.coder`, `code_completion_verifier`, `reviewer` | Executes spec DAG sub-tasks sequentially via `SpecCoder` (routing `SIMPLE` sub-tasks to local Gemma and `MEDIUM`+ via `ModelRouter`) or single-pass `SimpleCoder` for standalone `SIMPLE` tasks, normalizes `[FILE: ...]` paths, verifies plan coverage, and audits both source and test code before promotion (blocking approval only on `CRITICAL`/`MAJOR` findings, not `MINOR`/`SUGGESTION` nits). |
| **WorkspaceManager / DeltaContext** | `swainiti.workspace`, `swainiti.delta_context` | Enforces sandbox read/write boundaries, `.swainiti/<task>/staging/` checkpoints, atomic promotion, and delta-only nudge context. |
| **ModelRouter / Health / LocalSelector / ThinkingPolicy** | `swainiti.models.router`, `swainiti.models.local_llm`, `swainiti.health`, `swainiti.local_model_selector`, `swainiti.thinking_policy` | Complexity routing (`--model local`, `--family <family>`, `/model local`, family shortcuts `gemma`/`qwen`/`phi`/`gpt-oss`/`granite`/`llama`/`deepseek`/`mistral`, and explicit Ollama `<model>:<tag>` overrides), loopback-safe Ollama HTTP probes, hardware-aware multi-family local model selection across all 8 open-weight families (`select_local_model()`, `LOCAL_MODEL_CATALOG`, `LocalModelProfile`, `~/.swainiti/local_model.env`, `SWAINITI_LOCAL_MODEL_FAMILY`, `SWAINITI_PROBE_INSTALLED_MODELS`, `local/scripts/setup_local_llm.{sh,ps1}`, and per-family wrappers `setup_{gemma,qwen,phi,gpt_oss,granite,llama,deepseek,mistral}.{sh,ps1}`), profile-aware thinking normalization (`gpt-oss` levels-only `low`/`medium`/`high`, `deepseek-r1`/`magistral` boolean `true`/`false`, non-thinking omission on `granite`/`llama`/`mistral`), inline `<think>` & stray `</think>` stripping with `thinking_tokens` accounting, DeepSeek R1 anti-repetition guardrails (`repeat_penalty=1.1`, temperature floor `0.5`), and adaptive Ollama thinking levels (`false`/`low`/`medium`/`high`). |
| **HistoryCompactor / TokenBudgeter** | `swainiti.history_compactor`, `swainiti.token_budget` | Rolling conversation summaries (`SWAINITI_HISTORY_RECENT_TURNS=3`) and pre-flight context budgeting with head+tail truncation. |
| **Progress & Display** | `swainiti.progress`, `swainiti.display` | Tracks stage progress (`pending`/`in_progress`/`completed`/`skipped`/`blocked`/`failed`), observable decision rationale, retry/blocker/plan-change events, and structured completion summaries in `verbose` (default) or `summarized` mode (`--progress`, `--summarized`/`--verbose`, `/progress`, `SWAINITI_PROGRESS_MODE`). |

---

## Core Architectural Invariants

- **No Cross-Agent Calls (`tests/test_no_cross_agent_calls.py`)**: AST checks guarantee coding agents never directly import or call peer coding agents. Only `ResearcherAgent` may be consulted point-to-point via `BaseAgent.consult_researcher(...)`.
- **Sandboxed Read/Write, Pre-Review Staging & Staged Resume**: Reads are confined to `allowed_directory` (default `"."`); writes are confined to `repo_path`. All coder/revision outputs flush to `.swainiti/<task>/staging/` first and are promoted to the repo root only upon Reviewer `APPROVED` (or dry-run preview when `SANDBOX_READ_ONLY=true`). When resuming a task interrupted after coding (`continue`), Stage 2 reloads existing files from `.swainiti/<task>/staging/` instead of re-running the coding DAG.
- **Brownfield Discovery, Bootstrap Knowledge & Model-Cutoff Awareness**:
  - **Agentic Brownfield Exploration & Change Localization (`src/swainiti/agents/codebase_explorer.py`, `src/swainiti/adk_workflow.py`)**: For existing repositories with no prior `.swainiti/` folder or `spec.md`, `CodebaseExplorerAgent` searches across the full codebase (beyond the first 40 `os.walk()` files, pruning build directories `target/`, `build/`, `dist/`, `node_modules/`, `__pycache__/`), inspects bounded line-numbered excerpts, locates target files, read-only callers/references, and related existing test suites (`find_related_tests_and_callers`), asks HITL clarifying questions on genuine ambiguity, prioritizes localized files in `build_repo_map(..., priority_files=...)` and `CodingStage.collect_repo_files_content`, and requires HITL confirmation (`plan_approval_hitl` for brownfield `SIMPLE` tasks, `spec_approval_hitl` for `MEDIUM`+) before editing code.
  - **Agentic Brownfield Tech Discovery (`src/swainiti/tech_discovery.py`)**: Inspects workspace snapshots (file extensions & counts, top-level build/config files, and bounded `AGENTS.md`/`CLAUDE.md`/`README.md` run instructions) via `TechDiscoveryAgent`, allowing the model to request up to 4 sandbox-contained dependency/build files (`need_files`) in Turn 1 to pinpoint primary languages, primary frameworks, pinned versions, and test/run commands (falling back cleanly to static inspection when LLM discovery is unavailable). Persists results to `.swainiti/repo-tech.md` (auto-invalidated when inspected manifest/doc mtimes change), populates `TaskContext.tech_context` (`is_greenfield = False`), confirms ambiguous new-project vs. existing-project prompts with the user, delivers to every agent across Stages 1–3, and strictly preserves pinned versions without silently upgrading.
  - `~/.swainiti/knowledge/<tech>.json` (`SWAINITI_KNOWLEDGE_DIR`, `SWAINITI_KNOWLEDGE_TTL_HOURS=24`) caches live versions, release dates, official sources, and examples from allowlisted registries (`endoflife.date`, `repo1.maven.org`, `plugins.gradle.org`, `api.adoptium.net`, `services.gradle.org`, `pypi.org`, `registry.npmjs.org`, `nodejs.org`, `go.dev`, `proxy.golang.org`, `crates.io`, `rubygems.org`, `repo.packagist.org`, `api.nuget.org`, `hex.pm`, `pub.dev`, `api.github.com`), dynamic LLM-guided discovery, and Google Search official-documentation discovery & URL following (`WebAccessTool.search_and_follow_official_docs` via `GOOGLE_SEARCH_API_KEY`/`GOOGLE_SEARCH_CX` or `GEMINI_API_KEY` Google Search grounding, gated by HTTPS-only, SSRF private/loopback IP rejection, third-party blog/forum filtering, and per-hop redirect validation). During consultations, `ResearcherAgent` probes local host toolchain versions (`swainiti.toolchain_probe`), inspects active staged or workspace build manifests, searches & follows official docs for both allowlisted and newly encountered technologies, and checks declared plugins/dependencies against authoritative registries (preserving target major-version lines).
  - Both greenfield (`ResearcherAgent.validate_bootstrap_compatibility(...)`) and brownfield (`ResearcherAgent.evaluate_brownfield_coverage(...)`) flows compare target/detected versions against the active model's training cutoff (`get_knowledge_cutoff()`, `SWAINITI_MODEL_KNOWLEDGE_CUTOFF`) and inject role-targeted examples (`plan`, `spec`, `code`, `tests`, `verify`, `review`, `build`) whenever a version post-dates or cannot be verified against the cutoff.
  - Enforces complete greenfield build scaffolding via `src/swainiti/model_knowledge.py` (Gradle `gradlew`/`gradlew.bat`, Maven `mvnw`/`mvnw.cmd`, Node/TS `package.json`/`tsconfig.json`, Python `pyproject.toml`, Go `go.mod`/`Makefile`, Rust `Cargo.toml`, .NET `*.csproj`, Ruby `Gemfile`, PHP `composer.json`, Elixir `mix.exs`, Dart `pubspec.yaml`, Swift `Package.swift`).
- **Task Metadata & Compact Continuation**:
  - `.swainiti/adk_sessions.db` (sessions), `.swainiti/traces.db` (OTel spans), `.swainiti/tasks.json` (task index), `.swainiti/repo-tech.md` (cached brownfield tech stack), and `.swainiti/<task>/` (`plan.md`, `spec.md`, `<agent>.todo`, `staging/`, `test_report.md`, `progress.md`, `task.json`, `research_trace.json`). Cleanable via `swainiti --clean` or `/clean`.
  - `format_compact_todo` (`src/swainiti/todo.py`) collapses completed `- [x]` steps (when `>= 2`) into a 1-line progress header on nudges while keeping full checklists on disk.
  - `TaskContext` (`src/swainiti/context.py`) carries `task`, `task_name`, `complexity`, `repo_path`, `allowed_directory`, `plan`, `spec`, `bootstrap_config`, `tech_context`, `model_coverage`, `version_examples`, `subtask_executions`, `qa_report`, `model_calls` (with provider/estimated `input_tokens`, `output_tokens`, `thinking_tokens`, `total_tokens`, `usage_source`, and `internal_retries`), `attempt_history` (per-attempt wall/model/tool durations, tokens, and status), `stage_timings`, `execution_stats` (`agent_summary` / `tokens_by_agent`, `attempt_history`, `stage_summary`), `history_summary`, `todo_status`, and `agent_updates`; `build_agent_payload` deduplicates large `plan`/`spec` bodies via `to_compact_dict(...)`. `WorkspaceManager.record_task_progress` renders stage, per-agent, and per-attempt summaries into `.swainiti/<task>/progress.md`, and `OrchestratorDisplay.show_execution_summary` displays them in the CLI on task completion or failure.
- **Mandatory QA Compile, Build & Test Gate (`src/swainiti/agents/qa.py`, `src/swainiti/stages/qa.py`, `src/swainiti/test_runner.py`)**: `ReviewerAgent` is never engaged unless code compiles, the project builds, and automated tests pass in an isolated subprocess sandbox (separate process group with strict `SWAINITI_QA_TEST_TIMEOUT_SECONDS` cleanup and path containment). `test_runner.py` hydrates Node/TypeScript sandboxes automatically (symlinking unchanged brownfield `node_modules` or running `npm`/`pnpm`/`yarn install`, plus `tsc --noEmit` when `tsconfig.json` is present), parses single- and multi-module Maven Surefire/Failsafe and Gradle JUnit XML reports (`TEST-*.xml`), Vitest/Jest/`node --test` summaries, Go verbose `go test -v ./...` leaf test results, and Python `unittest`/`pytest` summaries for exact counts and structured failure details, ensures Maven runs `*IT`/`*ITCase` integration tests across root and module directories, blocks stripped `@Test`/`def test_`/`func Test` definitions, and surfaces concise root-cause diagnostics (including Gradle 9+ `junit-platform-launcher` hints). `delta_context.py` includes same-package sibling source files (Go package siblings, Java/Kotlin same-package source classes, Python matching modules) alongside failing tests, and includes root plus sibling multi-module build manifests (`pom.xml`, `build.gradle*`, `settings.gradle*`, `package.json`, `pnpm-workspace.yaml`, `Cargo.toml`, `pyproject.toml`, `go.mod`/`go.work`) in full whenever a build or dependency-resolution failure references a manifest or dependency error so QA diagnosis never guesses blindly. `QAEngineerAgent` prepares/reviews the Stage 1 `Automated Testing Specification`, writes tests after coding (able to request Coder revisions via `[NEEDS_CODE_REVISION: ...]` for untestable code), diagnoses failures (`CODER`, `QA`, or `BOTH`) with prior attempt history (`qa_attempt_history`) within a bounded loop (`SWAINITI_QA_MAX_ATTEMPTS`) guarded by monotonic best-snapshot regression rollback, repeated stagnant-failure QA handoff, and test-file write protection during Coder fixes, persisting `.swainiti/<task>/test_report.md` and `qa.todo`. Reviewer revisions also re-pass the QA gate before approval and atomic promotion.
- **Modular Dynamic Tech Skills (`src/swainiti/tech_skills/`)**: Language and framework guidance (`python_skill.py`, `go_skill.py`, `jvm_skill.py`, `node_ts_skill.py`, `rust_skill.py`) lives in dedicated modules rather than hardcoded polyglot prompt blocks. `BaseAgent` dynamically resolves and appends only the detected stack's role-specific instructions (`planner`, `spec`, `coder`, `verifier`, `qa_test_plan`, `qa_test_gen`, `qa_diagnose`, `reviewer`) based on `TaskContext.tech_context`, `bootstrap_config`, workspace files, or prompt keywords.
- **Adaptive Per-Call Ollama Thinking, Default Temperature & Timeouts (`src/swainiti/thinking_policy.py`, `src/swainiti/swainiti_config.py`, `src/swainiti/models/local_llm.py`)**: Uses a deterministic default sampling temperature of `0.1` (`SWAINITI_LLM_TEMPERATURE`, clamped to `[0.0, 1.0]` for Claude and `[0.0, 2.0]` for Gemini; DeepSeek R1 applies a `0.5` default temperature floor and `repeat_penalty=1.1` when no per-call override is passed to prevent reasoning repetition loops). Tunes local Ollama `think` levels and per-level HTTP timeouts dynamically per call by agent role, phase, sub-task complexity, and retry attempt (`false` / `180s` for classification, clarification, research, completion verification, `SIMPLE`/`MEDIUM` spec coding, and initial QA test plan/authoring; `low` / `300s`; `medium` / `600s` for planning, spec writing, review, and QA test fixes; `high` / `1200s` for `COMPLEX` coding, QA failure diagnosis, and fix nudges), exploring both up (`+1`) and down (`-1`) the thinking ladder on retries. `LocalOllamaClient` normalizes `think` per `LocalModelProfile.think_mode`: levels-only models (`gpt-oss`) map `false` → `"low"` and `true` → `"medium"` and downgrade to `"low"` on timeout; boolean-only models (`deepseek-r1`, `magistral`) map string levels → `true` to avoid HTTP 400 round-trips and strip inline `<think>...</think>` / stray `</think>` blocks into `ModelUsage.thinking_tokens`; non-thinking models (`granite4`, `llama*`, `devstral*`, `ministral*`, `mistral*`, `deepseek-coder-v2`, `phi4`, `qwen2.5`) omit `think` cleanly. `/api/generate` streams NDJSON chunks under a wall-clock deadline so timed-out thinking calls close the socket and cancel Ollama server-side before retrying at the lightest supported thinking level, handles HTTP 400 downgrades cleanly, logs a clear error when Ollama is not running/unreachable (without falling back to `ollama run` CLI), supports `OLLAMA_THINK` / `OLLAMA_TIMEOUT_*` overrides (with explicit `OLLAMA_TIMEOUT_SECONDS` and auto-recovery timeout bumps honored across all thinking levels unless overridden per-level via `OLLAMA_TIMEOUT_NO_THINK`, etc.), and persists `model_calls` (including `temperature`) + `execution_stats` traceability in `.swainiti/<task>/task.json`. `LocalOllamaClient` also sends `repeat_penalty` (`OLLAMA_REPEAT_PENALTY`, default `1.1`) and optional `num_predict` (`OLLAMA_NUM_PREDICT`) and runs an inline streaming repetition-loop detector (`_detect_repetition_loop`) that cancels runaway loops immediately and retries once with bumped `repeat_penalty` and warmer temperature.
- **Per-Subtask Complexity DAG & Local-First Routing (`src/swainiti/task_dag.py`)**: `SpecAgent` decomposes `MEDIUM`+ specs into discrete sub-tasks (`T1`, `T2`, …) tagged with `[COMPLEXITY: SIMPLE|MEDIUM|COMPLEX|VERY_COMPLEX]`, `[DEPENDS: ...]`, and `[FILES: ...]` that users can inspect or edit during HITL spec approval. Before approval, `SpecAgent.simplify_complex_subtasks` runs a targeted agentic refinement pass whenever any `COMPLEX`/`VERY_COMPLEX` sub-task or non-`SIMPLE` test sub-task is present—decomposing reducible `COMPLEX` items into smaller `SIMPLE` sub-tasks and keeping test generation `SIMPLE` while validating acyclicity—and `coalesce_same_file_subtasks` deterministically merges adjacent topological sub-tasks targeting the same single file to avoid redundant Coder calls. `CodingStage.execute_subtask_dag` executes sub-tasks one after another in topological dependency order using `SpecCoderAgent` (preserving full `spec.md` contracts even for `SIMPLE` sub-tasks), keeping `SIMPLE` sub-tasks local on Gemma 4, escalating harder sub-tasks via `ModelRouter` (respecting `--model` overrides), propagating upstream generated files forward, and falling back cleanly to single-pass coding (`SimpleCoderAgent` for standalone `SIMPLE` tasks without a spec) when no complexity tags are present. `verify_completion_node` exits early to `QAEngineer` after 3 identical consecutive verification failures so stagnant test-assertion errors go straight to QA triage.
- **Structured Control/Triage I/O (`src/swainiti/schemas.py`, `src/swainiti/models/adk_bridge.py`)**: Control, classification, DAG simplification, verification, QA failure triage, and code-review verdict agents validate inputs and outputs through ADK `Agent(input_schema=..., output_schema=...)` backed by Pydantic v2 models (`SwainitiAdkLlm` bridge). `output_schema` forwards natively to Ollama `/api/generate` (`format`), Gemini (`generationConfig.responseMimeType` + `responseSchema`), and Claude (`output_config.format.json_schema`) with automatic HTTP 400 and resilient JSON/JSONL fallback parsing. Code-bearing triage prompts use hybrid input rendering (validating Pydantic `input_schema` while keeping multi-file source/log blocks unescaped to avoid JSON-escaping token bloat), and full-file code/test generation stays in raw unescaped `[FILE: path]` blocks.
- **Paginated Session Continuation, Direct Stage Resume & Termination Resume Hints (`src/swainiti/main.py`, `src/swainiti/task_store.py`, `src/swainiti/intent.py`, `src/swainiti/adk_runner.py`, `src/swainiti/adk_workflow.py`)**: `swainiti continue` (and REPL `/resume` / `/continue`) displays all previous conversations for the workspace in reverse chronological order paginated 10 at a time (`n`/`p` navigation, no 5-minute expiration) and supports direct resume by conversation ID (`swainiti --resume <task_id>`, `swainiti continue <task_id>`, `swainiti resume <task_id>`, or pasting the printed resume command into the REPL). Resuming from a `qa_passed`, `staged`, or `reviewed` checkpoint reloads staged files and jumps directly into `reviewer_node` without re-running `verify_completion` or QA Attempt 1 coverage audits. On any task termination/kill (`SIGTERM`/`SIGHUP` via `TaskTerminatedInterrupt`, force `Ctrl+C`, non-interactive interrupt, spec `/cancel`, unhandled error, or QA/review failure), Swainiti saves the checkpoint/staged WIP and prints the exact `swainiti --resume <task_id>` command.
- **Transient LLM Timeout Auto-Recovery (`src/swainiti/adk_runner.py`, `src/swainiti/swainiti_config.py`, `src/swainiti/context.py`)**: `SwainitiAdkRunner.run_async` distinguishes transient LLM timeouts/transport errors (`TimeoutError`, connection reset, Ollama read timeout, HTTP 408/429/5xx) via `is_transient_llm_error` from permanent auth/config/4xx errors (which fail fast). On transient failures, Swainiti automatically resumes from the live `WorkflowCheckpoint` up to `SWAINITI_AUTO_RESUME_MAX_RETRIES` (default `2`) with progressive backoff (`SWAINITI_AUTO_RESUME_BACKOFF_SECONDS`, default `3.0s`) and a scoped Ollama timeout bump (`SWAINITI_AUTO_RESUME_TIMEOUT_STEP_SECONDS`, default `60.0s`, restored unconditionally in `finally:`), recording recovery telemetry in `WorkflowRunResult.auto_recoveries`, `TaskContext.auto_recoveries`, `progress.md`, and `task.json`.
- **Mid-Task Interrupt, Delta-Intent Refinement & WIP Cleanup (`src/swainiti/agents/refiner.py`, `src/swainiti/task_refiner.py`, `src/swainiti/adk_runner.py`)**: Every workflow node and DAG sub-task continuously syncs a live `WorkflowCheckpoint`. Pressing `Ctrl+C` (or `SIGTERM`) pauses execution cleanly (including terminating any active isolated test-runner subprocess tree) and prompts the user to `refine`, `continue`, or `stop`. On `refine`, Swainiti computes unified diffs of `plan.md`/`spec.md` against the pre-pause baseline alongside any natural-language instructions, infers intent and minimal restart stage (`plan`/`spec`/`coder`/`qa`/`review`) via structured `TaskRefinerAgent` (`TaskRefinementOutput` with deterministic fallback), double-checks ambiguous or destructive changes with the user, synchronizes artifacts, removes obsolete staged files, and resumes execution. On `stop`, Swainiti confirms whether the work will be needed later — saving staged WIP and printing the resume command (`swainiti --resume <task_id>`) when kept, or cleaning up `.swainiti/<task>/` and the `TaskStore` entry when discarded.
- **Collaborative Review Rebuttal & Researcher Tie-Breaker (`src/swainiti/review_rebuttal.py`, `src/swainiti/adk_workflow.py`)**: During Stage 3 revision, Coder applies all valid Reviewer findings and can dispute a factually wrong finding via a structured `[REBUTTAL: <topic>] ... [/REBUTTAL]` block backed by official documentation (fetched via `ResearcherAgent`) and/or passing QA build/test proof (unsupported memory-only rebuttals are rejected). Coder and Reviewer hold up to `SWAINITI_REVIEW_REBUTTAL_MAX_ROUNDS` (default `5`) collaborative rounds per topic, converging early if either concedes. If unresolved after max rounds, `ResearcherAgent.arbitrate_review_dispute` issues a binding official-docs ruling (`WITHDRAW_FINDING` or `UPHOLD_FINDING`); if even official sources are inconclusive, `review_dispute_hitl_node` pauses to ask the user in interactive mode (or records `UNRESOLVED_NON_INTERACTIVE` when non-interactive). All rounds, URLs, and rulings persist in `TaskContext.review_disputes`, `progress.md`, `task.json`, and `research_trace.json`, and binding withdrawn rulings are injected into subsequent Reviewer passes.
- **Pre-Flight Token Budgeting (`src/swainiti/token_budget.py`)**: Queries Ollama `/api/show` (cached, 3s timeout, capped by `OLLAMA_NUM_CTX`) for local models and uses configurable defaults for cloud models (`SWAINITI_GEMINI_CONTEXT_WINDOW=50000`, `SWAINITI_CLAUDE_CONTEXT_WINDOW=50000`, `SWAINITI_CONTEXT_TOKEN_BUDGET`, `SWAINITI_CONTEXT_OUTPUT_RESERVE_RATIO=0.30`, `SWAINITI_CONTEXT_BUDGET_ENABLED=true`), applying head+tail truncation with explicit markers when needed.
- **OWASP Top 10 for LLM Applications (2026) Guardrails (`src/swainiti/security/`, `docs/security.md`)**: Implements defense-in-depth controls for `LLM01:2026`–`LLM10:2026` — instruction-hierarchy `UNTRUSTED_DATA_POLICY` and indirect prompt-injection/invisible-Unicode sanitization on fetched web markdown (`web_access.py`, `security/injection.py`), secret-file deny list (`is_sensitive_secret_path`) across `WorkspaceManager` & `CodebaseExplorerAgent` plus outbound cloud prompt / `task.json` / `progress.md` / OTel `traces.db` secret redaction (`security/redaction.py`), poisoned knowledge-cache rejection (`knowledge_store.py`, `security/guardrails.py`), configurable per-task consumption caps (`SWAINITI_MAX_TASK_TOKENS`, `SWAINITI_MAX_TASK_DURATION_SECONDS`), tautological test & hidden-context leakage detection, strict `[FILE:]`/`[DELETE:]` output-path blocking (`.git/`, `.swainiti/`, secret files), and OSC/ANSI terminal escape sanitization in `test_runner.py`, verified by `tests/test_owasp_llm_security.py`.

---

## Verification & Quality Gates

Dependencies and tasks are managed with `uv` + `poethepoet` (`pyproject.toml` + `uv.lock`; run `uv sync --locked`). GitHub Actions runs identical static analysis, unit tests, output quality evals, and live Ollama E2E tests via `reusable-test.yml` across **Linux** (`ci-linux.yml`), **Windows** (`ci-windows.yml`), and Intel **macOS** (`ci-macos.yml`, `macos-15-intel`) using Gemma 4 E4B Q4_0 4-bit (`gemma4:e4b-it-qat`). The workflows cancel superseded PR runs; cache the pinned Ollama binary per OS and share one cross-OS model cache; and fall back to downloading Ollama and pulling the model on cache misses. CI syntax-checks the local LLM setup scripts (`local/scripts/setup_*.{sh,ps1}`) on their respective platforms. Runner overrides (`SWAINITI_CI_OLLAMA_RUNNER*`) support warm workers: CI skips installation when the pinned Ollama version is already present, and the E2E readiness gate skips model pulls when the configured model is already installed. The single CI pin lives in `.github/ollama-version`; reusable CI and `setup_local_llm` scripts read it. Local setup reports the CI pin and detected local version, reuses a working installation without updating it, and installs the pin only when no usable local installation or running service exists. Local Ollama upgrades are manual via the official downloads page. `update-ollama-version.yml` checks the latest stable Ollama release weekly, opens a version-bump PR, dispatches all three OS workflows against that PR, and squash-merges only after each succeeds; it also supports manual dispatch. The E2E validator prints phase timings for server readiness, model check/pull, warmup, and generation. Each E2E job has a 35-minute timeout and a 25-minute Swainiti generation timeout; caching is optional for correctness. Beyond per-PR smoke E2E, `.github/workflows/nightly-e2e.yml` runs the **Nightly Regression Test Suite** (`local/scripts/run_nightly_e2e.py`) nightly (`0 2 * * *` UTC) on **Ubuntu (`ubuntu-24.04-arm`, overridable via `SWAINITI_NIGHTLY_RUNNER`, auto-detecting `arm64`/`amd64` Ollama binaries)** as a parallel `(family × scenario)` matrix on **Gemma only** (`gemma4:e4b-it-q4_K_M`) by default, while supporting all 8 open-weight model families (**Gemma**, **Qwen**, **Phi**, **gpt-oss**, **Granite**, **Llama**, **DeepSeek**, and **Mistral / Devstral**) via manual `workflow_dispatch` (`family`/`model` inputs) or local runs, executing the checked-in simple-scoped scenarios in `eval/nightly/scenarios.json` and `eval/nightly/fixtures/brownfield_commerce/` (`new_project`, `modify_brownfield`, `continue_resume`, `interrupt_refine_resume`, 45-minute per-scenario cap / 55-minute job cap) in isolated workspaces, publishing a combined `$GITHUB_STEP_SUMMARY` matrix table, uploading `.swainiti/` diagnostics and `scenario.log` on pass, fail, and timeout (using a `12288` default `OLLAMA_NUM_CTX` / `OLLAMA_CONTEXT_LENGTH`), and updating a rolling failure tracking issue when scheduled runs fail.

| Scope | Command (Linux / macOS / Windows) | Notes |
| :--- | :--- | :--- |
| **Full CI-parity build** | `uv run poe build` | Static checks + tests + evals + live Ollama E2E (`build.sh` / `build.ps1` delegate here) |
| **Fast check (no E2E)** | `uv run poe check` | `lock-check`, `workflow-check`, `lint`, `format-check`, `typecheck`, `audit`, `test` |
| **Individual gates** | `uv run poe <task>` | `lock-check`, `workflow-check`, `lint`, `format`, `format-check`, `typecheck`, `audit`, `test`, `eval`, `e2e`, `nightly-e2e`, `ui`, `clean` |
