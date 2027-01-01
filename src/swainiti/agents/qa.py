"""Dedicated Automated QA Engineer Agent (`QAEngineerAgent`).

Responsibilities:
1. Prepare/review the mandatory ``## Automated Testing Specification`` in Stage 1
   (consulting ``ResearcherAgent`` for latest language/framework testing trends,
   idioms, and test runner commands).
2. Generate idiomatic automated tests in Stage 2 after coding completes, and
   request source-code revisions from the Coder if the generated code is not
   test-friendly (``[NEEDS_CODE_REVISION: ...]``).
3. Execute compile, build, and automated tests in an isolated subprocess sandbox
   via ``swainiti.test_runner.run_build_and_tests``.
4. Diagnose compile/build/test failures and route targeted fixes to either the
   Coder (``CODER``), QA tests (``QA``), or both (``BOTH``) until everything
   passes before Stage 3 (Reviewer) is engaged.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from swainiti.agents.base import BaseAgent
from swainiti.delta_context import build_delta_file_context
from swainiti.repo_summarizer import summarize_file_source
from swainiti.research_trace import format_research_context
from swainiti.schemas import QADiagnosisInput, QADiagnosisOutput, parse_json_model
from swainiti.test_runner import (
    BuildTestResult,
    extract_concise_failure_output,
    get_installed_python_test_tools,
    is_test_file_path,
    run_build_and_tests,
    truncate_head_tail,
)
from swainiti.todo import write_todo_file

_HTTP_500_MISMATCH_RE = re.compile(
    r"(?:\b500\s*!=\s*(?:2\d\d|3\d\d|4\d\d)\b"
    r"|\b(?:2\d\d|3\d\d|4\d\d)\s*!=\s*500\b"
    r"|HTTP\s+Error\s+500\b"
    r"|status(?:\s+code)?\s*(?:==|is|:)?\s*500\b)",
    re.IGNORECASE,
)


def build_repeated_500_diagnostic_hint(
    output: str,
    test_result: BuildTestResult,
    prior_attempts: Optional[Sequence[Dict[str, Any]]] = None,
) -> str:
    """Return a targeted diagnostic hint on HTTP 500 mismatches or identical failure counts."""
    has_500_mismatch = bool(_HTTP_500_MISMATCH_RE.search(output or ""))
    cur_failures = int(getattr(test_result, "failures", 0) or 0)
    cur_errors = int(getattr(test_result, "errors", 0) or 0)
    has_identical_counts = False
    if (cur_failures > 0 or cur_errors > 0) and prior_attempts:
        for entry in prior_attempts:
            if not isinstance(entry, dict):
                continue
            prev_f = int(entry.get("failures", -1) or 0)
            prev_e = int(entry.get("errors", -1) or 0)
            if prev_f == cur_failures and prev_e == cur_errors:
                has_identical_counts = True
                break

    if not has_500_mismatch and not has_identical_counts:
        return ""

    reasons: List[str] = []
    if has_500_mismatch:
        reasons.append("Tests observed unexpected HTTP 500 responses (e.g. 500 != 200/201/400/404)")
    if has_identical_counts:
        reasons.append(
            f"Identical failure/error counts ({cur_failures} failures, {cur_errors} errors) "
            "persisted across multiple attempts"
        )
    return (
        "HTTP 500 / REPEATED FAILURE DIAGNOSTIC HINT: "
        + "; ".join(reasons)
        + ". Inspect the underlying server exception and HTTP 500 response body rather than "
        "guessing from status-code assertions alone. Check common root causes across ALL "
        "related modules (DB, models, handlers, server): e.g. `sqlite3.connect(..., "
        "check_same_thread=False)` in threaded `http.server` handlers, shared mutable state "
        "across threads, and broad `except Exception` blocks returning HTTP 500 without "
        "logging the real traceback."
    )


_CODE_REVISION_RE = re.compile(
    r"\[NEEDS_CODE_REVISION\s*:\s*(.*?)\]",
    re.IGNORECASE | re.DOTALL,
)


class QAEngineerAgent(BaseAgent):
    """Automated QA Engineer Agent owning test plans, test authoring, isolated runs, and triage."""

    def __init__(
        self,
        model_client: Any,
        repo_path: str = ".",
        allowed_directory: Optional[str] = None,
    ):
        super().__init__(
            "QAEngineer",
            model_client,
            repo_path=repo_path,
            allowed_directory=allowed_directory,
        )

    def _build_system_instruction(self, *args: Any, **kwargs: Any) -> str:
        return self._build_test_gen_system_instruction()

    def _build_prompt(self, *args: Any, **kwargs: Any) -> str:
        return str(kwargs.get("task_description") or (args[0] if args else ""))

    def _build_test_plan_system_instruction(
        self, *, task_description: str = "", files: Optional[Sequence[str]] = None
    ) -> str:
        base = (
            "You are a Senior QA Engineer Agent reviewing a technical specification before implementation.\n"
            "Your job is to produce a concise, concrete `## Automated Testing Specification` markdown section "
            "that ensures the generated code will be testable, compile cleanly, and pass automated tests.\n\n"
            "REQUIREMENTS:\n"
            "1. Specify the exact test framework and runnable command using the format:\n"
            "   `Test command: `<exact command>``.\n"
            "2. List a focused unit & integration test matrix covering happy paths, error handling, and edge cases.\n"
            "3. Call out concrete **Testability Requirements** for the Coder so the code is easy to test deterministically "
            "(e.g., dependency injection for storage/clocks/clients, no hard-coded global singletons, clean public interfaces).\n"
            "4. Respect the target language, framework, and pinned versions from [Technology & Build Context].\n"
            "5. Do NOT write source code or full test implementations yet—output ONLY the `## Automated Testing Specification` section."
        )
        return self._append_tech_skills(
            base, "qa_test_plan", task_description=task_description, files=files
        )

    def _build_test_gen_system_instruction(
        self, *, task_description: str = "", files: Optional[Sequence[str]] = None
    ) -> str:
        base = (
            "You are a Senior QA Engineer Agent writing runnable automated tests for staged implementation code.\n\n"
            "RULES:\n"
            "1. Inspect the exact class/type names, method signatures, constructors, return types, and imports in the "
            "provided source files. NEVER invent methods or constructor arguments that do not exist in the source files.\n"
            "2. Write meaningful, deterministic, self-contained tests covering happy paths, error paths, and edge cases "
            "from the specification. Never write empty/no-op assertions (`assert True`) or skip core behavior.\n"
            "3. For time-sensitive logic (rate limiters, timestamps, TTLs), use deterministic time injection, mocks, "
            "or reasonable floating-point tolerances so tests never flake on microsecond jitter.\n"
            "4. Keep tests isolated (temporary directories, clean database/state teardown).\n"
            "5. TESTABILITY GATE: If the source code has a genuine bug or is NOT test-friendly (e.g., broken imports, "
            "missing required methods from spec, un-injectable hard-coded globals), "
            "include a single tag explaining exactly what the Coder must fix:\n"
            "   `[NEEDS_CODE_REVISION: <concise, actionable bug or testability fix for the Coder>]`\n"
            "   You may ALSO output the test files you expect to pass once the Coder applies that fix.\n"
            "6. CRITICAL FILE FORMAT: Output ONLY test files (do NOT overwrite production source files) using the exact header:\n"
            "[FILE: path/to/test_file.ext]\n"
            "```language\n"
            "complete runnable test file contents\n"
            "```\n"
            "Do NOT use markdown headers like '## FILE:' or ellipsis placeholders."
        )
        return self._append_tech_skills(
            base, "qa_test_gen", task_description=task_description, files=files
        )

    def _build_diagnosis_system_instruction(
        self, *, task_description: str = "", files: Optional[Sequence[str]] = None
    ) -> str:
        base = (
            "You are a Senior QA Engineer Agent diagnosing a build, compilation, or automated test failure.\n"
            "Inspect EVERY failing test in the failure output alongside BOTH the staged source and test files, and decide who must fix it:\n"
            "- `CODER`: syntax/compile error in source code, missing import in source, logic bug in source, or contract mismatch vs spec.\n"
            "- `QA`: bug in test code ONLY (wrong test setup/router invocation/fixtures, wrong mock/assertion expectations, flaky tolerance, invalid test import path).\n"
            "- `BOTH`: genuine bugs exist in BOTH source code AND test code.\n"
            "- If [Previous QA Attempts] shows a previous fix for the same target left the identical error unchanged, "
            "re-examine the actual source and test files carefully before blaming the same side again.\n\n"
            "Respond ONLY with valid JSON:\n"
            "{\n"
            '  "target": "CODER" | "QA" | "BOTH",\n'
            '  "root_cause": "<1-2 sentence exact root cause covering all failing test groups>",\n'
            '  "fix_instructions": "<concrete file-by-file instructions referencing exact filenames, functions, and fixes>"\n'
            "}"
        )
        return self._append_tech_skills(
            base, "qa_diagnose", task_description=task_description, files=files
        )

    @staticmethod
    def _filter_code_files(files: Dict[str, str]) -> Dict[str, str]:
        """Keep source and test code files while omitting docs/config noise to stay within context budget."""
        skip_suffixes = (".md", ".txt", ".rst", ".lock", ".json", ".yaml", ".yml")
        skip_names = {".gitignore", "license", "pyproject.toml"}
        filtered = {
            fp: content
            for fp, content in files.items()
            if not fp.lower().endswith(skip_suffixes)
            and fp.split("/")[-1].lower() not in skip_names
        }
        return filtered or files

    @staticmethod
    def _extract_compact_spec(spec: str, max_chars: int = 2200) -> str:
        """Keep the Automated Testing Specification section plus a compact spec header."""
        if not spec or len(spec) <= max_chars:
            return spec
        marker = "## automated testing specification"
        idx = spec.lower().find(marker)
        if idx != -1:
            header = spec[: min(800, idx)].strip()
            test_sec = spec[idx : idx + max_chars].strip()
            return f"{header}\n\n...\n\n{test_sec}"
        return spec[:max_chars]

    def _format_files(self, files: Dict[str, str], *, heading: str) -> str:
        if not files:
            return ""
        chunks = [f"\n\n{heading}:"]
        for fp, content in sorted(files.items()):
            chunks.append(f"--- FILE: {fp} ---\n{content}")
        return "\n\n".join(chunks)

    def prepare_test_plan(
        self,
        task_description: str,
        plan: str,
        spec: str,
        *,
        task_name: Optional[str] = None,
    ) -> str:
        """Prepare/review the ``## Automated Testing Specification`` section for ``spec.md``."""
        research_trace = self.consult_researcher(
            query=(
                f"Latest automated testing frameworks, best practices, and test runner commands for: "
                f"{task_description}"
            ),
            stage="qa_test_plan",
            context_summary=spec[:1200] if spec else plan[:1200],
            task_name=task_name,
        )
        research_block = (
            f"\n\n{format_research_context(research_trace)}" if research_trace is not None else ""
        )
        env_block = (
            f"[Available Local Test Environment]:\n{get_installed_python_test_tools()}\n\n"
            if self._is_detected_skill("python", task_description=task_description)
            else ""
        )
        prompt = (
            f"User Task: {task_description}\n\n"
            f"{env_block}"
            f"Implementation Plan:\n{plan}\n\n"
            f"Draft Technical Specification:\n{spec}"
            f"{research_block}\n\n"
            "Please produce the `## Automated Testing Specification` markdown section for this spec."
        )
        test_plan = self._generate(
            prompt,
            self._build_test_plan_system_instruction(task_description=task_description),
            phase="qa_test_plan",
        ).strip()
        if test_plan and not test_plan.lstrip().startswith("#"):
            test_plan = f"## Automated Testing Specification\n\n{test_plan}"

        self.record_research_outcome(
            research_trace,
            test_plan,
            task_name=task_name,
            output_artifacts=["spec.md#automated-testing"],
        )
        if task_name:
            todo_text = (
                f"# Todo Progress for task: {task_name} (qa)\n"
                "- [x] Review spec and prepare Automated Testing Specification\n"
                "- [ ] Write automated tests for staged implementation\n"
                "- [ ] Run isolated compile, build, and test verification\n"
            )
            write_todo_file(self.repo_path, task_name, "qa", todo_text)
        return test_plan

    @staticmethod
    def _select_testable_modules(source_files: Dict[str, str]) -> List[str]:
        """Return substantive production modules worth dedicated per-module test files."""
        code_files = QAEngineerAgent._filter_code_files(source_files)
        code_exts = (".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".kt", ".go", ".rs")
        selected: List[str] = []
        for fp in sorted(code_files.keys()):
            lower = fp.lower()
            if not lower.endswith(code_exts):
                continue
            basename = lower.rsplit("/", 1)[-1]
            body = code_files[fp] or ""
            line_count = len(body.splitlines())
            if basename == "__init__.py" and line_count < 30:
                continue
            if basename in {"exceptions.py", "errors.py", "constants.py"} and line_count < 25:
                continue
            if lower.endswith((".java", ".kt")):
                # Skip thin Java/Kotlin DTOs, repository interfaces, exceptions, enums, and main apps
                if (
                    any(
                        seg in lower
                        for seg in ("/dto/", "/model/", "/entity/", "/repository/", "/exception/")
                    )
                    and line_count < 60
                ):
                    continue
                if basename.endswith("application.java") and line_count < 30:
                    continue
                if (
                    "public enum " in body
                    or "public record " in body
                    or "public interface " in body
                ) and line_count < 45:
                    continue
            selected.append(fp)
        return selected

    @staticmethod
    def _suggested_test_path(source_path: str) -> str:
        """Suggest an idiomatic test filename for a source module path."""
        norm = source_path.replace("\\", "/")
        stem = norm.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        lower = norm.lower()
        if lower.endswith(".py"):
            return f"tests/test_{stem}.py"
        if lower.endswith(".java"):
            if "src/main/java/" in norm:
                rel = norm.split("src/main/java/", 1)[1]
                pkg_dir = rel.rsplit("/", 1)[0] if "/" in rel else ""
                return (
                    f"src/test/java/{pkg_dir}/{stem}Test.java"
                    if pkg_dir
                    else f"src/test/java/{stem}Test.java"
                )
            return f"src/test/java/{stem}Test.java"
        if lower.endswith(".go"):
            return f"{norm[:-3]}_test.go"
        return f"tests/test_{stem}"

    def audit_test_coverage(
        self,
        task_description: str,
        spec: str,
        source_files: Dict[str, str],
        existing_tests: Dict[str, str],
        *,
        task_name: Optional[str] = None,
        attempt: int = 1,
    ) -> Tuple[Dict[str, str], Optional[str], str]:
        """Audit existing Coder-written tests for scope completeness against the test spec.

        Returns ``(added_or_updated_tests, code_revision_request, raw_response)``.
        If existing tests already cover all scenarios in ``## Automated Testing Specification``,
        returns ``({}, None, "SCOPE_COMPLETE")``.
        """
        compact_spec = self._extract_compact_spec(spec, max_chars=2200)
        code_sources = self._filter_code_files(source_files)
        source_summaries: Dict[str, str] = {}
        for fp, content in sorted(code_sources.items()):
            summary = summarize_file_source(fp, content, max_lines=25)
            source_summaries[fp] = summary if summary else content[:600]
        test_summaries: Dict[str, str] = {}
        for fp, content in sorted(existing_tests.items()):
            summary = summarize_file_source(fp, content, max_lines=35)
            test_summaries[fp] = summary if summary else content[:1000]

        system_instruction = (
            "You are a QA Engineer Agent reviewing automated test scope completeness against "
            "`## Automated Testing Specification`.\n"
            "The Coder has already implemented source modules and unit tests that compile and pass.\n"
            "Your job is NOT to rewrite passing unit tests from scratch — instead:\n"
            "1. Check whether all critical scenarios (happy paths, edge cases, error handling, "
            "integration/API/concurrency tests) from the Automated Testing Specification are covered.\n"
            "2. If test scope is already complete and solid, respond with ONLY: `SCOPE_COMPLETE`.\n"
            "3. If important test scenarios are missing or weak, EITHER:\n"
            "   - Emit ONLY the additional/updated test file(s) using `[FILE: path]` format (never overwrite production source files), OR\n"
            "   - Emit `[NEEDS_CODE_REVISION: <concise instructions>]` to ask the Coder to add/update tests or improve testability."
        )
        prompt = (
            f"User Task: {task_description}\n\n"
            f"Automated Testing Specification:\n{compact_spec}"
            f"{self._format_files(source_summaries, heading='Production Source Modules (Summaries)')}"
            f"{self._format_files(test_summaries, heading='Existing Automated Tests (Summaries)')}\n\n"
            "Evaluate test scope completeness. Respond with `SCOPE_COMPLETE` if covered, or emit "
            "only the missing test file(s) (`[FILE: ...]`) and/or `[NEEDS_CODE_REVISION: ...]`."
        )
        response = self._generate(
            prompt,
            system_instruction,
            phase="qa_test_plan",
            attempt=attempt,
        ).strip()
        if response.upper().startswith("SCOPE_COMPLETE"):
            return {}, None, response

        parsed = self.parse_files(response)
        added_tests = {
            fp: content
            for fp, content in parsed.items()
            if is_test_file_path(fp) or fp not in source_files
        }
        rev_match = _CODE_REVISION_RE.search(response)
        code_revision = rev_match.group(1).strip() if rev_match else None
        if code_revision and code_revision.lower() in {"none", "n/a", "no"}:
            code_revision = None
        return added_tests, code_revision, response

    @staticmethod
    def _format_python_import_hints(source_files: Dict[str, str]) -> str:
        """Build exact import-path guidance for staged Python modules so tests never invent `src.`."""
        hints: List[str] = []
        for fp in sorted(source_files.keys()):
            norm = fp.replace("\\", "/").lstrip("/")
            if not norm.endswith(".py") or os.path.basename(norm) == "__init__.py":
                continue
            mod_path = norm[:-3]
            if mod_path.startswith("src/"):
                import_name = mod_path[4:].replace("/", ".")
            else:
                import_name = mod_path.replace("/", ".")
            if import_name:
                hints.append(
                    f"- `{norm}` -> `from {import_name} import ...` (or `import {import_name}`)"
                )
        if not hints:
            return ""
        return (
            "\n\n[Exact Python Import Paths — MUST match actual file locations; do NOT prefix "
            "with `src.` unless the file is inside `src/`]:\n" + "\n".join(hints[:12])
        )

    def generate_tests(
        self,
        task_description: str,
        spec: str,
        source_files: Dict[str, str],
        *,
        existing_tests: Optional[Dict[str, str]] = None,
        failure_feedback: str = "",
        task_name: Optional[str] = None,
        attempt: int = 1,
    ) -> Tuple[Dict[str, str], Optional[str], str]:
        """Author or revise automated tests and optionally request a source-code revision."""
        if failure_feedback and attempt >= 2:
            # Option 1: Automatic error-driven Researcher lookup on retries (attempt >= 2)
            err_excerpt = " ".join(failure_feedback.strip().splitlines())[:400]
            research_trace = self.consult_researcher(
                query=f"Fix test failure for {task_description[:160]}: {err_excerpt}",
                stage="qa_fix_retry",
                context_summary=failure_feedback[:1500],
                task_name=task_name,
            )
        elif not failure_feedback:
            research_trace = self.consult_researcher(
                query=(
                    f"Idiomatic automated testing patterns and assertions for: {task_description}"
                ),
                stage="qa_test_gen",
                context_summary=", ".join(sorted(source_files.keys())),
                task_name=task_name,
            )
        else:
            research_trace = None
        research_block = (
            f"\n\n{format_research_context(research_trace)}" if research_trace is not None else ""
        )
        code_sources = self._filter_code_files(source_files)
        total_source_chars = sum(len(c) for c in code_sources.values())
        testable_modules = self._select_testable_modules(source_files)

        # Modular per-file test generation for multi-module projects prevents monolithic
        # test-authoring prompts from timing out on local models.
        if (
            not failure_feedback
            and not existing_tests
            and len(testable_modules) >= 2
            and total_source_chars > 3000
        ):
            combined_tests: Dict[str, str] = {}
            revision_notes: List[str] = []
            responses: List[str] = []
            compact_spec = self._extract_compact_spec(spec, max_chars=1600)
            all_files = list(source_files.keys())
            is_py = self._is_detected_skill(
                "python", task_description=task_description, files=all_files
            )
            env_block = (
                f"[Available Local Test Environment]:\n{get_installed_python_test_tools()}\n\n"
                if is_py
                else ""
            )

            for target_fp in testable_modules:
                suggested_test = self._suggested_test_path(target_fp)
                supporting_summaries: Dict[str, str] = {}
                for other_fp, other_content in sorted(code_sources.items()):
                    if other_fp == target_fp:
                        continue
                    summary = summarize_file_source(other_fp, other_content, max_lines=30)
                    supporting_summaries[other_fp] = summary if summary else other_content[:800]
                support_block = self._format_files(
                    supporting_summaries, heading="Supporting Module Interfaces"
                )
                mod_prompt = (
                    f"User Task: {task_description}\n\n"
                    f"{env_block}"
                    f"Technical Specification & Test Plan:\n{compact_spec}"
                    f"{research_block}"
                    f"\n\nTarget Source Module to Test:\n--- FILE: {target_fp} ---\n{code_sources[target_fp]}"
                    f"{support_block}\n\n"
                    f"Write ONE focused, complete, runnable automated test file for `{target_fp}` "
                    f"using `[FILE: {suggested_test}]` format. Cover happy paths, error paths, and edge cases "
                    "matching the exact classes, constructors, and methods shown above. "
                    "If `{target_fp}` has a genuine bug or testability flaw, include `[NEEDS_CODE_REVISION: ...]`."
                )
                mod_resp = self._generate(
                    mod_prompt,
                    self._build_test_gen_system_instruction(
                        task_description=task_description, files=all_files
                    ),
                    phase="qa_test_gen",
                    attempt=attempt,
                )
                responses.append(mod_resp)
                parsed = self.parse_files(mod_resp)
                for fp, content in parsed.items():
                    if is_test_file_path(fp) or fp not in source_files:
                        combined_tests[fp] = content
                rev_m = _CODE_REVISION_RE.search(mod_resp)
                if rev_m:
                    note = rev_m.group(1).strip()
                    if note and note.lower() not in {"none", "n/a", "no"}:
                        revision_notes.append(f"[{target_fp}] {note}")

            combined_response = "\n\n".join(responses)
            combined_revision = "\n".join(revision_notes) if revision_notes else None
            self.record_research_outcome(
                research_trace,
                combined_response,
                task_name=task_name,
                output_artifacts=sorted(combined_tests.keys()),
            )
            return combined_tests, combined_revision, combined_response
        feedback_block = (
            f"\n\nPrevious Test Failure / Review Feedback to Fix:\n{failure_feedback}"
            if failure_feedback
            else ""
        )
        if failure_feedback:
            delta_ctx = build_delta_file_context(
                {},
                self._filter_code_files({**source_files, **(existing_tests or {})}),
                failure_feedback,
            )
            focused_sources = {fp: c for fp, c in delta_ctx.items() if not is_test_file_path(fp)}
            focused_tests = {
                fp: c
                for fp, c in (existing_tests or {}).items()
                if fp in delta_ctx or not any(is_test_file_path(k) for k in delta_ctx)
            }
            source_block = self._format_files(
                focused_sources or self._filter_code_files(source_files),
                heading="Relevant Production Source Files",
            )
            existing_paths_block = ""
            if existing_tests:
                paths_list = "\n".join(f"- {fp}" for fp in sorted(existing_tests.keys()))
                existing_paths_block = (
                    "\n\nExisting Test File Paths (MUST reuse these exact `[FILE: ...]` paths — "
                    f"do NOT invent new duplicate test filenames):\n{paths_list}"
                )
            existing_block = existing_paths_block + self._format_files(
                focused_tests or (existing_tests or {}),
                heading="Failing Automated Test Files to Fix",
            )
            compact_spec = self._extract_compact_spec(spec, max_chars=1400)
        else:
            source_block = self._format_files(
                self._filter_code_files(source_files), heading="Staged Production Source Files"
            )
            existing_block = self._format_files(
                existing_tests or {}, heading="Existing Automated Test Files"
            )
            compact_spec = self._extract_compact_spec(spec, max_chars=2000)

        all_file_keys = list(source_files.keys()) + list((existing_tests or {}).keys())
        is_py = self._is_detected_skill(
            "python", task_description=task_description, files=all_file_keys
        )
        env_block = (
            f"[Available Local Test Environment]:\n{get_installed_python_test_tools()}\n\n"
            if is_py
            else ""
        )
        py_import_hints = self._format_python_import_hints(source_files)
        prompt = (
            f"User Task: {task_description}\n\n"
            f"{env_block}"
            f"Technical Specification & Test Plan:\n{compact_spec}"
            f"{research_block}"
            f"{py_import_hints}"
            f"{source_block}"
            f"{existing_block}"
            f"{feedback_block}\n\n"
            "Write complete, runnable automated test file(s) using `[FILE: path]` format. "
            "If the production source code has a testability flaw or bug preventing clean testing, "
            "include `[NEEDS_CODE_REVISION: ...]` with exact instructions for the Coder."
        )
        response = self._generate(
            prompt,
            self._build_test_gen_system_instruction(
                task_description=task_description, files=all_file_keys
            ),
            phase="qa_test_fix" if failure_feedback else "qa_test_gen",
            attempt=attempt,
        )
        parsed_files = self.parse_files(response)
        # Safety: QA owns test files only; never silently overwrite production source files
        test_files = {
            fp: content
            for fp, content in parsed_files.items()
            if is_test_file_path(fp) or fp not in source_files
        }
        # On fix turns when tests already exist, prefer updating existing test paths in-place
        # so QA does not pile up duplicate test files with conflicting expectations.
        if failure_feedback and existing_tests and test_files:
            in_place = {fp: content for fp, content in test_files.items() if fp in existing_tests}
            if in_place:
                test_files = in_place
        rev_match = _CODE_REVISION_RE.search(response)
        code_revision = rev_match.group(1).strip() if rev_match else None
        if code_revision and code_revision.lower() in {"none", "n/a", "no"}:
            code_revision = None

        self.record_research_outcome(
            research_trace,
            response,
            task_name=task_name,
            output_artifacts=sorted(test_files.keys()),
        )
        return test_files, code_revision, response

    def run_tests(
        self,
        repo_path: str,
        generated_files: Dict[str, str],
        *,
        spec_text: str = "",
        tech_context: Optional[Dict[str, Any]] = None,
        timeout_seconds: float = 60.0,
        require_tests_run: bool = True,
        deleted_files: Optional[Sequence[str]] = None,
    ) -> BuildTestResult:
        """Execute compile, build, and automated tests in an isolated subprocess sandbox."""
        return run_build_and_tests(
            repo_path=repo_path,
            generated_files=generated_files,
            spec_text=spec_text,
            tech_context=tech_context,
            timeout_seconds=timeout_seconds,
            require_tests_run=require_tests_run,
            deleted_files=deleted_files,
        )

    @staticmethod
    def _format_prior_attempts(prior_attempts: Optional[Sequence[Dict[str, Any]]]) -> str:
        """Format concise summaries of earlier failed QA attempts to avoid repeating dead ends."""
        if not prior_attempts:
            return ""
        lines = [
            "Previous QA Attempts (DO NOT repeat a diagnosis/target that left the same failure unchanged):"
        ]
        for item in prior_attempts[-4:]:
            if not isinstance(item, dict):
                continue
            att = item.get("attempt", "?")
            tgt = item.get("target", "?")
            rc = str(item.get("root_cause") or "").strip()
            summ = str(item.get("summary") or "").strip()
            excerpt = str(item.get("failure_excerpt") or "").strip().splitlines()
            first_err = excerpt[0][:180] if excerpt else ""
            entry = f"- Attempt {att} -> routed to {tgt}: {rc or summ}"
            if first_err:
                entry += f" | failure: {first_err}"
            lines.append(entry)
        return "\n".join(lines) if len(lines) > 1 else ""

    def diagnose_failure(
        self,
        task_description: str,
        spec: str,
        generated_files: Dict[str, str],
        test_result: BuildTestResult,
        *,
        task_name: Optional[str] = None,
        attempt: int = 1,
        prior_attempts: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Dict[str, str]:
        """Diagnose a compile/build/test failure and route the fix to CODER, QA, or BOTH."""
        combined_err = extract_concise_failure_output(
            test_result.stdout, test_result.stderr, max_chars=4000
        )

        # Deterministic fast-path for compile/build failures
        if not test_result.compiled or not test_result.built:
            test_paths = [fp for fp in generated_files if is_test_file_path(fp)]
            src_paths = [fp for fp in generated_files if not is_test_file_path(fp)]
            mentions_test = any(fp in combined_err for fp in test_paths)
            mentions_src = any(fp in combined_err for fp in src_paths)
            target = "QA" if (mentions_test and not mentions_src) else "CODER"
            return {
                "target": target,
                "root_cause": test_result.summary or "Compilation or build failed.",
                "fix_instructions": (
                    f"Fix compilation/build failure ({test_result.compile_command or test_result.build_command}):\n"
                    f"{truncate_head_tail(combined_err, 2000)}"
                ),
            }

        # Deterministic fast-path when zero tests were discovered
        if (
            test_result.tests_run == 0
            and test_result.exit_code != 0
            and "0 tests" in test_result.summary
        ):
            return {
                "target": "QA",
                "root_cause": "No runnable tests were discovered by the test runner.",
                "fix_instructions": (
                    "Create discoverable automated tests (e.g., `test_*.py` with `unittest.TestCase` "
                    "subclasses and `test_*` methods) matching the test runner command."
                ),
            }

        # Deterministic fast-path when a test file fails with a Python import-path error
        # (e.g. `from src.greet import greet` -> `ModuleNotFoundError: No module named 'src'`
        # when `greet.py` lives at the workspace root).
        if (
            "modulenotfounderror:" in combined_err.lower()
            or "importerror: failed to import test module" in combined_err.lower()
        ):
            test_paths = [fp for fp in generated_files if is_test_file_path(fp)]
            src_files_only = {
                fp: c for fp, c in generated_files.items() if not is_test_file_path(fp)
            }
            mentions_test_file = any(
                os.path.basename(fp) in combined_err or fp in combined_err for fp in test_paths
            )
            py_hints = self._format_python_import_hints(src_files_only)
            if mentions_test_file and py_hints:
                return {
                    "target": "QA",
                    "root_cause": "Test file failed to import a staged Python module using an invalid import path.",
                    "fix_instructions": (
                        "Update the import statement(s) in the failing test file to match the exact "
                        f"staged module locations.{py_hints}\n\nError:\n{truncate_head_tail(combined_err, 1200)}"
                    ),
                }

        code_files = self._filter_code_files(generated_files)
        delta_files = build_delta_file_context({}, code_files, combined_err)
        relevant_files = delta_files if delta_files else code_files
        research_block = ""
        if attempt >= 2:
            # Option 1: Automatic error-driven Researcher lookup on repeated failures
            err_excerpt = " ".join(combined_err.splitlines()[:12])[:400]
            diag_trace = self.consult_researcher(
                query=f"Diagnose build/test error in {task_description[:160]}: {err_excerpt}",
                stage="qa_diagnose_retry",
                context_summary=truncate_head_tail(combined_err, 1500),
                task_name=task_name,
            )
            if diag_trace is not None:
                research_block = f"\n\n{format_research_context(diag_trace)}"
        compact_spec = self._extract_compact_spec(spec, max_chars=900)
        prior_attempts_text = self._format_prior_attempts(prior_attempts)
        raw_stream_output = f"{test_result.stdout}\n{test_result.stderr}".strip()
        diag_hint = build_repeated_500_diagnostic_hint(
            raw_stream_output or combined_err, test_result, prior_attempts
        )
        prior_with_hint = "\n\n".join(part for part in (prior_attempts_text, diag_hint) if part)
        prior_attempts_block = f"\n\n{prior_with_hint}" if prior_with_hint else ""
        failure_snippet = truncate_head_tail(combined_err, 4000)
        diag_in = QADiagnosisInput(
            task_description=task_description,
            spec_excerpt=compact_spec,
            summary=test_result.summary,
            command=test_result.test_command,
            exit_code=test_result.exit_code,
            failure_output=failure_snippet,
            relevant_files=relevant_files,
            research_context=research_block.strip(),
            prior_attempts=prior_with_hint,
        )
        prompt = (
            f"User Task: {task_description}\n\n"
            f"Specification Excerpt:\n{compact_spec}\n\n"
            f"Build/Test Result Summary: {test_result.summary}\n"
            f"Command: {test_result.test_command}\n"
            f"Exit Code: {test_result.exit_code}\n\n"
            f"Failure Output:\n{failure_snippet}"
            f"{prior_attempts_block}"
            f"{research_block}"
            f"{self._format_files(relevant_files, heading='Relevant Staged Code & Test Files')}\n\n"
            "Return ONLY raw valid JSON (no prose outside JSON; escape newlines as \\n inside strings) "
            "with keys `target` (`CODER` | `QA` | `BOTH`), `root_cause`, and `fix_instructions`."
        )
        parsed_model, raw = self._generate_structured(
            input_schema=QADiagnosisInput,
            output_schema=QADiagnosisOutput,
            input_data=diag_in,
            system_instruction=self._build_diagnosis_system_instruction(
                task_description=task_description,
                files=list(generated_files.keys()),
            ),
            rendered_prompt=prompt,
            phase="qa_diagnose",
            attempt=attempt,
        )
        if parsed_model is not None:
            return {
                "target": parsed_model.target,
                "root_cause": parsed_model.root_cause or test_result.summary,
                "fix_instructions": parsed_model.fix_instructions
                or parsed_model.root_cause
                or "Fix the failing build/test error.",
            }
        parsed = self._parse_diagnosis_json(raw)
        if parsed:
            return parsed

        # Heuristic fallback when model output is not valid JSON
        src_files = [fp for fp in generated_files if not is_test_file_path(fp)]
        in_source = any(
            f'File "{fp}"' in combined_err or f"/{fp}" in combined_err or f"\\{fp}" in combined_err
            for fp in src_files
        )
        target = "CODER" if in_source else "QA"
        return {
            "target": target,
            "root_cause": test_result.summary,
            "fix_instructions": f"{test_result.summary}\n\nTraceback:\n{truncate_head_tail(combined_err, 2500)}",
        }

    @staticmethod
    def _parse_diagnosis_json(raw_text: str) -> Optional[Dict[str, str]]:
        parsed = parse_json_model(raw_text, QADiagnosisOutput)
        if parsed is None:
            return None
        return {
            "target": parsed.target,
            "root_cause": parsed.root_cause or "Automated test failure",
            "fix_instructions": parsed.fix_instructions
            or parsed.root_cause
            or "Fix the failing build/test error.",
        }
