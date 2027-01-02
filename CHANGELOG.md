# Changelog

All notable changes to **Swainiti (Multi-Agent Coding Assistant)** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- **Renamed MACA → Swainiti (`#175`):**
  - Clean-break Alpha rename of package `maca-ai` → `swainiti`, source package `src/maca/` → `src/swainiti/`, CLI command `maca` → `swainiti` (`swainiti-eval`), config module `swainiti_config.py`, workspace/global metadata `.swainiti/` and `~/.swainiti/`, env vars `SWAINITI_*`, ADK/OTel identifiers `swainiti.*`, evalset `eval/swainiti_quality.evalset.json`, CI workflows, scripts, tests, and documentation (linking to https://gsswain.com/swainiti-docs/).

### Added

- **Real-task benchmark:** `uv run poe bench` runs coding tasks from `eval/bench/tasks/` and grades them with hidden tests. Models and the code they write run in Docker or Podman containers.
- **Web lookup tests:** unit tests check that only allowlisted websites are contacted, and `uv run poe web-test` checks lookups against the real websites, and also runs nightly.
- **Multi-Agent Google ADK Workflow & Complexity-Based Hybrid Routing**:
  - 9-agent autonomous coding pipeline (`TaskClassifier`, `Clarifier`, `TechDiscovery`, `CodebaseExplorer`, `Researcher`, `Planner`, `Spec`, `SimpleCoder`/`SpecCoder`, `CodeCompletionVerifier`, `QAEngineer`, and `Reviewer`) with complexity-tiered routing across local Ollama, Google Gemini, and Anthropic Claude.
  - Per-subtask topological `TaskDAG` execution keeping routine `SIMPLE` sub-tasks local while escalating harder sub-tasks.
  - Native Pydantic v2 `input_schema`/`output_schema` structured control and triage contracts across Ollama, Gemini, and Claude.
  - Collaborative Coder-Reviewer rebuttal loop with `Researcher` tie-breaker and human-in-the-loop (HITL) fallback, plus mandatory isolated QA compile/build/test gate (`.swainiti/<task>/test_report.md`) before review.
- **Local LLM Auto-Selector (`--model local`)**:
  - Memory-aware local open-weight model selection (`LocalModelSelector`) supporting **Gemma 4**, **Qwen 4 / Qwen 3**, and **Microsoft Phi-4 / Phi-4-reasoning / Phi-4-mini** via Ollama.
  - Unified cross-OS `setup_local_llm` scripts with family wrappers (`setup_gemma`, `setup_qwen`, `setup_phi`), inline think-block stripping, `OLLAMA_TIMEOUT_SECONDS` enforcement across all thinking levels, and default `0.1` LLM temperature.
- **Brownfield Multi-Module Discovery & Delta Context**:
  - `TechDiscoveryAgent` (`.swainiti/repo-tech.md`) and read-only `CodebaseExplorerAgent` for repo-wide symbol/keyword search, bounded file inspection, caller/test localization, and HITL plan/spec confirmation before modifying existing code.
  - Multi-module manifest inclusion on build errors, delta context compaction, modular stack-aware `tech_skills` (Python, Go, Java/Kotlin/Spring Boot, Node/TS, Rust), and model training-cutoff awareness backed by `ResearcherAgent` official-documentation lookups.
- **Resumable Paginated Sessions & Interrupt-and-Refine**:
  - SQLite session checkpointing (`.swainiti/adk_sessions.db`), paginated conversation browsing (`10` per page), direct resume by task ID, and printed resume commands on termination.
  - Mid-task `Ctrl+C` pause/refine/stop support via `TaskRefinerAgent` using `plan.md`/`spec.md` unified-diff delta and intent analysis, transient LLM timeout auto-recovery, and `qa_passed` resume skipping directly to review.
- **Structured Telemetry & Token/Timing Observability**:
  - Local OpenTelemetry SQLite tracing (`.swainiti/traces.db`) capturing separate `model_backend` and concrete `model` fields across traces, alongside per-agent token counts, per-attempt timing, and stage summaries.
- **Dev Web UI**:
  - Built-in local web interface (`swainiti --ui` / `uv run poe ui`) for inspecting sessions, task artifacts, and execution traces.
- **Cross-Platform CI, Nightly Regression Suite & Live Ollama E2E**:
  - GitHub Actions CI parity across Linux, macOS, and Windows (`ci-linux.yml`, `ci-macos.yml`, `ci-windows.yml`) running Ruff, Mypy, Bandit, `unittest`, live output quality evals, pinned Ollama readiness gate, and live Ollama E2E tests.
  - Ubuntu Nightly Regression Test Suite (`nightly-e2e.yml`) exercising end-to-end scenarios across Gemma, Qwen, and Phi models.
- **Draft GitHub Releases Workflow**:
  - Automated `.github/workflows/release.yml` (manual `workflow_dispatch` and `v*` tag push) that runs `uv run --no-sync poe check`, builds `.whl` and `.tar.gz` distributions with `uv build`, smoke-tests wheel installation in a clean isolated virtualenv outside the repo, generates `SHA256SUMS.txt`, and creates an editable/deletable draft GitHub Release without publishing to external package registries.

### Security

- **OWASP Top 10 for LLM Applications (2026) Guardrails**:
  - Implemented defense-in-depth LLM security guardrails and adversarial tests covering prompt injection resistance, sandboxed workspace read/write boundaries, pre-review staging (`.swainiti/<task>/staging/`) with atomic workspace promotion, and SSRF/third-party URL filtering in `ResearcherAgent` web access.

[Unreleased]: https://github.com/GSSwain/swainiti/commits/main
