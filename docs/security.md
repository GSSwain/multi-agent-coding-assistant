# Swainiti Security Architecture & OWASP Top 10 for LLM Applications (2026)

Swainiti aligns its agent runtime, tool execution, research fetching, and workspace persistence controls with the **[OWASP Top 10 for Large Language Model Applications (2026)](https://genai.owasp.org/llm-top-10/)** (`LLM01:2026`–`LLM10:2026`). For vulnerability reporting and disclosure guidance, see [SECURITY.md](../SECURITY.md).

---

## Control Matrix (`LLM01:2026` – `LLM10:2026`)

| OWASP 2026 ID | Risk | Swainiti Controls & Implementation | Verification |
| :--- | :--- | :--- | :--- |
| **LLM01:2026** | **Prompt Injection** | `apply_grounding_policy()` injects `UNTRUSTED_DATA_POLICY` instruction hierarchy into agent system prompts (`src/swainiti/agents/base.py`); `wrap_untrusted_data()` escapes data boundaries; `sanitize_untrusted_text()` strips invisible Unicode/bidi smuggling chars, removes malicious hidden HTML comments, and neutralizes override/extraction phrases in fetched web markdown (`src/swainiti/tools/web_access.py`, `src/swainiti/security/injection.py`). | `tests/test_owasp_llm_security.py` |
| **LLM02:2026** | **Sensitive Information Disclosure** | `is_sensitive_secret_path()` blocks enumerating, reading, searching, or overwriting `.env*` (allowing `.env.example`/`.env.sample`), `*.pem`, `*.key`, `*.p12`, `id_rsa*`, `.ssh/`, `.aws/`, `.gnupg/`, `credentials.json`, `service-account*.json`, `.npmrc`, etc. across `WorkspaceManager` and `CodebaseExplorerAgent`. `redact_secrets()` / `redact_structure()` scrub API keys, JWTs, Bearer tokens, private keys, and inline secret assignments before sending prompts to remote cloud LLMs (Gemini/Claude) and before persisting `task.json`, `progress.md`, and OpenTelemetry spans in `.swainiti/traces.db` (`src/swainiti/security/redaction.py`, `src/swainiti/agents/base.py`, `src/swainiti/workspace.py`, `src/swainiti/telemetry.py`). | `tests/test_owasp_llm_security.py` |
| **LLM03:2026** | **Excessive Agency** | Least-privilege agent separation (`tests/test_no_cross_agent_calls.py` AST check; read-only `CodebaseExplorerAgent` & `ReviewerAgent`); HITL approval gates before brownfield edits, `MEDIUM`+ spec execution, and destructive refinements; pre-review `.swainiti/<task>/staging/` isolation; Dev Container isolation (`--cap-drop=ALL`, `no-new-privileges`, no `/var/run/docker.sock`) recommended for containerized runs. | `tests/test_no_cross_agent_calls.py`, `tests/test_owasp_llm_security.py` |
| **LLM04:2026** | **Supply Chain** | `uv.lock` pinned dependencies; `pip-audit` (`uv run poe dep-audit`), Bandit, CodeQL, and Dependabot (`.github/dependabot.yml` with coverage-gated `workflow_run` auto-approval) CI gates; `ResearcherAgent` official registry lookups (`pypi.org`, `registry.npmjs.org`, `repo1.maven.org`, `crates.io`, `proxy.golang.org`, etc.); curated official-repository allowlists for container base images and isolated `npm --ignore-scripts` / cache directories. | `uv run poe audit`, `uv run poe dep-audit`, CodeQL, `tests/test_web_access_tool.py`, `tests/test_dependabot_security.py` |
| **LLM05:2026** | **Data and Model Poisoning** | `validate_knowledge_entry_data()` validates `~/.swainiti/knowledge/*.json` on both `load_knowledge()` and `save_knowledge()` (`src/swainiti/knowledge_store.py`) — rejecting malformed schemas, non-HTTPS/private/SSRF URLs, embedded prompt-injection payloads, or leaked secrets. `detect_untrusted_workspace_swainiti_artifacts()` scans pre-existing brownfield `.swainiti/{plan,spec,repo-tech}.md` for injected instructions (`src/swainiti/security/guardrails.py`). | `tests/test_owasp_llm_security.py` |
| **LLM06:2026** | **Unbounded Consumption** | Pre-flight context budgeting (`src/swainiti/token_budget.py`), bounded retry caps across all workflow stages, strict subprocess timeouts with process-group tree-kill (`SWAINITI_QA_TEST_TIMEOUT_SECONDS`), and configurable per-task consumption caps (`SWAINITI_MAX_TASK_TOKENS`, `SWAINITI_MAX_TASK_DURATION_SECONDS`) enforced in `BaseAgent._run_generation_call` via `ConsumptionBudget` / `TaskBudgetExceededError`. | `tests/test_token_budget.py`, `tests/test_owasp_llm_security.py` |
| **LLM07:2026** | **Misinformation** | `ANTI_HALLUCINATION_DIRECTIVE` in every agent; `ResearcherAgent` live official-docs grounding + model knowledge cutoff checks; mandatory `test_runner.py` compile/build/test QA gate before review; stripped-test detection; evidence-backed `review_rebuttal.py`; and `detect_trivial_tests()` flagging tautological fake tests (`assert True`, `assertEquals(1, 1)`) without real project imports. | `tests/test_owasp_llm_security.py`, `tests/test_review_rebuttal.py` |
| **LLM08:2026** | **Hidden Context Exposure** | Secrets/API keys are never injected into system prompts; `detect_hidden_context_leakage()` detects echoed system-prompt sentinels or internal guardrail headers in generated artifacts; `sanitize_untrusted_text()` neutralizes hidden-context extraction attempts embedded in untrusted inputs. | `tests/test_owasp_llm_security.py` |
| **LLM09:2026** | **Vector and Embedding Weaknesses** | Strict separation between global public technology knowledge (`~/.swainiti/knowledge/` — public official docs/versions only, validated against secret leakage and untrusted URLs) and per-workspace artifacts (`.swainiti/`). Any future RAG/embedding or MCP memory extension (#21) must enforce repository-scoped isolation and source provenance tags. | `tests/test_owasp_llm_security.py` |
| **LLM10:2026** | **Improper Output Handling** | `validate_safe_output_path()` enforces strict containment on `[FILE:]`/`[DELETE:]` directives in `WorkspaceManager` (blocking traversal `..`, NUL/newline bytes, cross-OS drive/UNC paths, symlink escapes, `.git/` & `.swainiti/` writes, and sensitive secret files). `test_runner.py` enforces safe binary allowlists with `shell=False` and runs `sanitize_terminal_output()` to strip dangerous OSC/DCS/APC terminal escape sequences (e.g., `\x1b]52;...` clipboard hijacking) from build/test logs. | `tests/test_owasp_llm_security.py`, `tests/test_workspace_sandbox.py` |

---

## Configuration Knobs

| Environment Variable | Default | Purpose |
| :--- | :--- | :--- |
| `SWAINITI_MAX_TASK_TOKENS` | `0` (disabled) | Hard per-task token cap (`LLM06:2026`); raises `TaskBudgetExceededError` cleanly when reached. |
| `SWAINITI_MAX_TASK_DURATION_SECONDS` | `0` (disabled) | Hard per-task wall-clock cap in seconds (`LLM06:2026`). |
| `SWAINITI_CONTEXT_TOKEN_BUDGET` | Model-derived | Pre-flight per-call context token budget cap. |
| `SWAINITI_QA_TEST_TIMEOUT_SECONDS` | `60` | Subprocess timeout for isolated QA compile/build/test runs with process-group cleanup. |
| `SANDBOX_READ_ONLY` | `false` | Dry-run mode preventing writes to the target repository root. |

---

## Running Security Verification Locally

```sh
uv run poe audit                                    # Bandit static security scan on src/
uv run poe dep-audit                                # pip-audit third-party dependency CVE scan
uv run python -m unittest tests/test_owasp_llm_security.py -v
uv run poe check                                    # Full Ruff, Mypy, Bandit, pip-audit, and coverage-gated (> 80%) unit test suite
```
