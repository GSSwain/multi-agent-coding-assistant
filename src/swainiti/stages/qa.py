"""QA Stage coordinating test-plan preparation, automated test generation,
isolated compile/build/test execution, and failure triage before Reviewer engagement.
"""

from __future__ import annotations

import os
import re
from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple, cast

from swainiti import swainiti_config as config
from swainiti.agents.qa import QAEngineerAgent, build_repeated_500_diagnostic_hint
from swainiti.context import TaskContext
from swainiti.models.router import ModelRouter
from swainiti.rich_compat import Console
from swainiti.stages.common import (
    _get_orch_attr,
    _is_mock,
    format_bootstrap_task_description,
    record_step_progress,
)
from swainiti.test_runner import BuildTestResult, find_unannotated_test_files, is_test_file_path
from swainiti.todo import write_todo_file

console = Console()

_SOURCE_EXCEPTION_RE = re.compile(
    r"\b(NameError|ImportError|ModuleNotFoundError|SyntaxError|IndentationError)\b"
)
_PY_TRACEBACK_FILE_RE = re.compile(r'File\s+"([^"]+)"\s*,\s*line\s+(\d+)')
_SHORT_FILE_LINE_RE = re.compile(r'(?m)^\s*([^\s:"]+\.py):(\d+):')
_STDLIB_OR_SITE_MARKERS = (
    "/site-packages/",
    "/dist-packages/",
    "/lib/python",
    "/library/frameworks/python.framework/",
    "\\site-packages\\",
    "\\lib\\",
)


def _normalize_qa_failure_sig_line(line: str) -> str:
    """Strip ephemeral sandbox paths and timing suffixes for stable failure signatures."""
    normalized = re.sub(r"swainiti-qa-sandbox-[A-Za-z0-9_-]+", "swainiti-qa-sandbox", line)
    normalized = re.sub(r"\.tmp[A-Za-z0-9_-]+", ".tmp", normalized)
    normalized = re.sub(r"\(\d+\.\d+s\)", "", normalized)
    normalized = re.sub(r"\bin \d+\.\d+s\b", "in <T>s", normalized)
    return normalized.strip()


def build_qa_failure_signature(output: str) -> str:
    """Build a normalized signature of failing lines to detect stagnant identical retries."""
    if not output:
        return ""
    sig_lines: List[str] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        low = line.lower()
        if any(
            tok in low
            for tok in (
                "fail:",
                "expected",
                "assertionerror",
                "error:",
                "_test.go:",
                "test.java:",
                "test_",
            )
        ):
            sig_lines.append(_normalize_qa_failure_sig_line(line))
            if len(sig_lines) >= 20:
                break
    if sig_lines:
        return "\n".join(sig_lines)
    return "\n".join(
        _normalize_qa_failure_sig_line(line.strip())
        for line in output.splitlines()[-12:]
        if line.strip()
    )


def _resolve_project_frame_path(
    raw_path: str,
    generated_files: Dict[str, str],
) -> Optional[str]:
    """Map a traceback file path to a project-relative path, skipping stdlib/site-packages."""
    cleaned = raw_path.strip().replace("\\", "/")
    if not cleaned or cleaned.startswith("<"):
        return None
    norm_keys = [k.replace("\\", "/").lstrip("./") for k in generated_files]
    # Prefer longest matching generated file path (e.g. src/cli.py before cli.py)
    for rel in sorted(norm_keys, key=len, reverse=True):
        if cleaned == rel or cleaned.endswith(f"/{rel}"):
            return rel
    low = cleaned.lower()
    if any(marker in low for marker in _STDLIB_OR_SITE_MARKERS):
        return None
    # Strip ephemeral sandbox directory prefix if present
    sandbox_match = re.search(r"swainiti-qa-sandbox-[^/]+/(.+)$", cleaned)
    if sandbox_match:
        return sandbox_match.group(1)
    if not cleaned.startswith("/") and not re.match(r"^[a-zA-Z]:/", cleaned):
        return cleaned.lstrip("./")
    return os.path.basename(cleaned)


def _detect_source_file_exception_frame(
    output: str,
    generated_files: Dict[str, str],
) -> Optional[Tuple[str, str]]:
    """Return ``(exception_name, source_file)`` if a source-level exception originates outside tests."""
    if not output or not _SOURCE_EXCEPTION_RE.search(output):
        return None

    last_project_frame: Optional[str] = None
    for raw_line in output.splitlines():
        tb_match = _PY_TRACEBACK_FILE_RE.search(raw_line)
        if tb_match:
            resolved = _resolve_project_frame_path(tb_match.group(1), generated_files)
            if resolved is not None:
                last_project_frame = resolved
            continue

        short_match = _SHORT_FILE_LINE_RE.match(raw_line)
        if short_match:
            resolved = _resolve_project_frame_path(short_match.group(1), generated_files)
            if resolved is not None:
                last_project_frame = resolved

        exc_match = _SOURCE_EXCEPTION_RE.search(raw_line)
        if exc_match and last_project_frame is not None:
            if not is_test_file_path(last_project_frame):
                return exc_match.group(1), last_project_frame
            last_project_frame = None

    return None


def _has_repeated_fix_tests_signature(
    current_output: str,
    summary: str,
    prior_attempts: Optional[List[Dict[str, Any]]],
) -> bool:
    """Return True when a prior ``fix_tests`` (``QA``) attempt had the exact same failure signature."""
    if not prior_attempts:
        return False
    cur_sig = build_qa_failure_signature(current_output)[:500]
    norm_summary = _normalize_qa_failure_sig_line(summary or "")[:200]
    for entry in prior_attempts:
        if not isinstance(entry, dict):
            continue
        prev_target = str(entry.get("target") or "").strip().upper()
        prev_verdict = str(entry.get("verdict") or "").strip().lower()
        if prev_target != "QA" and prev_verdict != "fix_tests":
            continue
        prev_excerpt = str(entry.get("failure_excerpt") or "").strip()
        if cur_sig and prev_excerpt:
            if prev_excerpt == cur_sig or build_qa_failure_signature(prev_excerpt)[:500] == cur_sig:
                return True
        elif not prev_excerpt and norm_summary:
            prev_summary = _normalize_qa_failure_sig_line(str(entry.get("summary") or ""))[:200]
            if prev_summary and prev_summary == norm_summary:
                return True
    return False


class QAStage:
    """Manages Stage 1 QA test-plan enrichment and the Stage 2c mandatory build/test gate."""

    def __init__(self, orchestrator: Any):
        self.orch = orchestrator

    def _resolve_qa_client(
        self,
        default_client: Any,
        model_override: Optional[str] = None,
    ) -> Tuple[str, Any]:
        """Keep QA test-plan & test authoring local on Gemma 4 unless overridden."""
        if _is_mock(default_client) or type(default_client).__name__ not in {
            "GeminiClient",
            "ClaudeClient",
        }:
            return getattr(default_client, "model", "LOCAL"), default_client
        router_cls = _get_orch_attr("ModelRouter", ModelRouter)
        return cast(
            Tuple[str, Any],
            router_cls.select_model(
                complexity="SIMPLE",
                model_override=model_override,
                is_gemini_online_fn=self.orch._is_gemini_online,
                is_claude_online_fn=self.orch._is_claude_online,
            ),
        )

    def _make_qa_agent(self, client: Any) -> QAEngineerAgent:
        qa_cls = _get_orch_attr("QAEngineerAgent", QAEngineerAgent)
        return cast(
            QAEngineerAgent,
            qa_cls(
                client,
                repo_path=self.orch.repo_path,
                allowed_directory=self.orch.allowed_directory,
            ),
        )

    def enrich_spec_with_test_plan(
        self,
        *,
        task_description: str,
        plan: str,
        spec: str,
        client: Any,
        task_context: TaskContext,
        model_override: Optional[str] = None,
    ) -> str:
        """Have QAEngineerAgent prepare/review ``## Automated Testing Specification`` in ``spec.md``."""
        if not spec or "automated testing specification" in spec.lower():
            return spec

        effective_task = format_bootstrap_task_description(
            task_description,
            task_context.bootstrap_config,
            task_context=task_context,
            role="tests",
        )
        _, qa_client = self._resolve_qa_client(client, model_override=model_override)
        qa_agent = self._make_qa_agent(qa_client)
        task_context.record_agent_run(getattr(qa_agent, "name", "QAEngineer"))
        with console.status(
            "[bold cyan]QA Engineer is preparing the Automated Testing Specification...",
            spinner="dots",
        ):
            test_plan = qa_agent.prepare_test_plan(
                task_description=effective_task,
                plan=plan,
                spec=spec,
                task_name=task_context.task_name,
            )

        if not test_plan:
            return spec

        enriched_spec = f"{spec.rstrip()}\n\n{test_plan.strip()}\n"
        task_context.spec = enriched_spec
        record_step_progress(
            self.orch,
            task_context,
            "qa",
            "qa_test_plan",
            "COMPLETED",
            "Prepared Automated Testing Specification",
            details={"has_test_plan": True},
        )
        return enriched_spec

    def run_qa_gate_step(
        self,
        *,
        task_description: str,
        spec: str,
        generated_files: Dict[str, str],
        client: Any,
        task_context: TaskContext,
        model_override: Optional[str] = None,
        attempt: int = 1,
        qa_feedback: str = "",
        force_generate_tests: bool = False,
        allow_code_revision_before_run: bool = True,
        deleted_files: Optional[List[str]] = None,
        prior_attempts: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[str, Optional[BuildTestResult], Optional[Dict[str, str]], Dict[str, str]]:
        """Generate/update tests if needed, run isolated compile/build/tests, and diagnose failures.

        Returns ``(verdict, build_test_result, diagnosis, updated_files)`` where ``verdict`` is:
        - ``"passed"``: compilation, build, and all automated tests succeeded.
        - ``"fix_code"``: Coder must revise production source code (testability or compile/test bug).
        - ``"fix_tests"``: QA Engineer must revise automated test code.
        """
        effective_task = format_bootstrap_task_description(
            task_description,
            task_context.bootstrap_config,
            task_context=task_context,
            role="tests",
        )
        _, qa_client = self._resolve_qa_client(client, model_override=model_override)
        qa_agent = self._make_qa_agent(qa_client)
        task_context.record_agent_run(getattr(qa_agent, "name", "QAEngineer"))

        source_files = {fp: c for fp, c in generated_files.items() if not is_test_file_path(fp)}
        existing_tests = {fp: c for fp, c in generated_files.items() if is_test_file_path(fp)}
        updated_files: Dict[str, str] = {}

        # Step 1: Author/revise tests BEFORE execution only when no tests exist yet,
        # test generation is explicitly forced, or QA is applying failure feedback.
        # When existing test files are already present on Attempt 1, run them FIRST so
        # QA never injects brand-new test files on top of broken code or failing tests.
        should_audit_existing = (
            attempt == 1
            and not qa_feedback
            and not force_generate_tests
            and bool(existing_tests)
            and not _is_mock(qa_client)
            and not _is_mock(qa_agent)
        )
        should_generate_before_run = force_generate_tests or not existing_tests or bool(qa_feedback)
        if should_generate_before_run:
            pre_run_diagnosis = self._prepare_qa_tests(
                qa_agent=qa_agent,
                qa_client=qa_client,
                effective_task=effective_task,
                spec=spec,
                source_files=source_files,
                existing_tests=existing_tests,
                generated_files=generated_files,
                updated_files=updated_files,
                task_name=task_context.task_name,
                attempt=attempt,
                qa_feedback=qa_feedback,
                force_generate_tests=force_generate_tests,
                allow_code_revision_before_run=allow_code_revision_before_run,
                audit_only=False,
            )
            if pre_run_diagnosis is not None:
                return "fix_code", None, pre_run_diagnosis, updated_files

        # Step 2: Run isolated compile, build, and automated tests in a separate process
        result = self._execute_qa_tests(
            qa_agent=qa_agent,
            generated_files=generated_files,
            spec=spec,
            task_context=task_context,
            attempt=attempt,
            deleted_files=deleted_files,
        )

        # Step 2b: Only invoke coverage expansion / test-scope audit on existing test
        # files when existing tests pass (or compile/build passed with tests_run == 0).
        if should_audit_existing and (
            result.passed or (result.compiled and result.built and int(result.tests_run or 0) == 0)
        ):
            audit_diagnosis = self._prepare_qa_tests(
                qa_agent=qa_agent,
                qa_client=qa_client,
                effective_task=effective_task,
                spec=spec,
                source_files=source_files,
                existing_tests=existing_tests,
                generated_files=generated_files,
                updated_files=updated_files,
                task_name=task_context.task_name,
                attempt=attempt,
                qa_feedback="",
                force_generate_tests=False,
                allow_code_revision_before_run=allow_code_revision_before_run,
                audit_only=True,
            )
            if audit_diagnosis is not None:
                return "fix_code", None, audit_diagnosis, updated_files
            if updated_files:
                result = self._execute_qa_tests(
                    qa_agent=qa_agent,
                    generated_files=generated_files,
                    spec=spec,
                    task_context=task_context,
                    attempt=attempt,
                    deleted_files=deleted_files,
                )

        # Persist report, todo, and TaskContext
        report_rel_path = os.path.join(".swainiti", task_context.task_name, "test_report.md")
        if not config.SANDBOX_READ_ONLY:
            self.orch.workspace.write_file(report_rel_path, result.to_markdown(attempt=attempt))
        task_context.qa_report = result.to_dict()
        self._write_qa_todo(
            task_context.task_name,
            tests_written=any(is_test_file_path(fp) for fp in generated_files),
            tests_passed=result.passed,
            note=result.summary,
        )
        if hasattr(self.orch.display, "show_qa_report"):
            self.orch.display.show_qa_report(result, attempt=attempt)

        if result.passed:
            record_step_progress(
                self.orch,
                task_context,
                "qa",
                "qa_verification",
                "PASSED",
                result.summary,
                details={"qa_report": result.to_dict(), "test_report_file": report_rel_path},
                file_path=report_rel_path,
            )
            return "passed", result, None, updated_files

        # Step 3: Diagnose compile/build/test failure and route fix to CODER, QA, or BOTH
        with console.status(
            "[bold yellow]QA Engineer is diagnosing build/test failure...",
            spinner="dots",
        ):
            diagnosis = qa_agent.diagnose_failure(
                task_description=effective_task,
                spec=spec,
                generated_files=generated_files,
                test_result=result,
                task_name=task_context.task_name,
                attempt=attempt,
                prior_attempts=prior_attempts,
            )

        target = str(diagnosis.get("target") or "CODER").upper()
        verdict = "fix_tests" if target == "QA" else "fix_code"
        stream_output = f"{result.stdout}\n{result.stderr}".strip()
        if verdict == "fix_tests":
            combined_output = "\n".join(
                part for part in (result.stdout, result.stderr, result.summary) if part
            )
            source_exc = _detect_source_file_exception_frame(combined_output, generated_files)
            override_note = ""
            if source_exc is not None:
                exc_name, src_file = source_exc
                override_note = (
                    f"SOURCE-TRACEBACK GUARDRAIL: Failure ({exc_name}) originated in production "
                    f"source file '{src_file}', not in test code. Fix the production source bug "
                    f"in '{src_file}' directly."
                )
            elif _has_repeated_fix_tests_signature(stream_output, result.summary, prior_attempts):
                override_note = (
                    "STAGNANT FIX_TESTS GUARDRAIL: A previous QA fix_tests attempt left the "
                    "exact same failure signature unchanged. Routing to Coder to inspect and "
                    "fix the production source code directly."
                )
            if override_note:
                diagnosis = dict(diagnosis)
                prev_instr = str(diagnosis.get("fix_instructions") or "").strip()
                diagnosis["target"] = "CODER"
                diagnosis["fix_instructions"] = (
                    f"{override_note}\n\n{prev_instr}" if prev_instr else override_note
                )
                target = "CODER"
                verdict = "fix_code"

        diag_hint = build_repeated_500_diagnostic_hint(stream_output, result, prior_attempts)
        if diag_hint and "HTTP 500 / REPEATED FAILURE DIAGNOSTIC HINT:" not in str(
            diagnosis.get("fix_instructions") or ""
        ):
            diagnosis = dict(diagnosis)
            prev_instr = str(diagnosis.get("fix_instructions") or "").strip()
            diagnosis["fix_instructions"] = (
                f"{prev_instr}\n\n{diag_hint}" if prev_instr else diag_hint
            )

        record_step_progress(
            self.orch,
            task_context,
            "qa",
            "qa_verification",
            "FAILED",
            f"{result.summary} -> routing fix to {target}",
            details={
                "qa_report": result.to_dict(),
                "diagnosis": diagnosis,
                "test_report_file": report_rel_path,
            },
            file_path=report_rel_path,
        )
        return verdict, result, diagnosis, updated_files

    def _execute_qa_tests(
        self,
        *,
        qa_agent: Any,
        generated_files: Dict[str, str],
        spec: str,
        task_context: TaskContext,
        attempt: int,
        deleted_files: Optional[List[str]] = None,
    ) -> BuildTestResult:
        """Run isolated compile, build, and automated tests, rejecting stripped test annotations."""
        with console.status(
            f"[bold cyan]QA Engineer is running isolated build & test verification (Attempt {attempt})...",
            spinner="dots",
        ):
            result = cast(
                BuildTestResult,
                qa_agent.run_tests(
                    repo_path=self.orch.repo_path,
                    generated_files=generated_files,
                    spec_text=spec,
                    tech_context=task_context.tech_context,
                    timeout_seconds=config.QA_TEST_TIMEOUT_SECONDS,
                    require_tests_run=True,
                    deleted_files=deleted_files,
                ),
            )

        if result.passed:
            stripped_tests = find_unannotated_test_files(generated_files)
            if stripped_tests:
                result = replace(
                    result,
                    tests_passed=False,
                    summary=(
                        "Test file(s) missing executable test annotations (@Test / def test_): "
                        + ", ".join(stripped_tests)
                    ),
                )
        return result

    def _prepare_qa_tests(
        self,
        *,
        qa_agent: Any,
        qa_client: Any,
        effective_task: str,
        spec: str,
        source_files: Dict[str, str],
        existing_tests: Dict[str, str],
        generated_files: Dict[str, str],
        updated_files: Dict[str, str],
        task_name: str,
        attempt: int,
        qa_feedback: str,
        force_generate_tests: bool,
        allow_code_revision_before_run: bool,
        audit_only: bool = False,
    ) -> Optional[Dict[str, str]]:
        """Audit or generate tests; returns a CODER diagnosis if a pre-run revision is needed."""
        should_audit = (
            audit_only
            and attempt == 1
            and not qa_feedback
            and not force_generate_tests
            and bool(existing_tests)
            and not _is_mock(qa_client)
            and not _is_mock(qa_agent)
        )
        should_generate = not audit_only and (
            force_generate_tests or not existing_tests or bool(qa_feedback)
        )
        if not should_audit and not should_generate:
            return None

        if should_audit:
            status_msg = "[bold cyan]QA Engineer is auditing test scope completeness against specification..."
            root_cause = "QA Engineer identified test scope or testability gaps."
            note_prefix = "Requested Coder test/scope updates"
            with console.status(status_msg, spinner="dots"):
                authored_tests, code_revision, _ = qa_agent.audit_test_coverage(
                    task_description=effective_task,
                    spec=spec,
                    source_files=source_files,
                    existing_tests=existing_tests,
                    task_name=task_name,
                    attempt=attempt,
                )
        else:
            status_msg = f"[bold cyan]QA Engineer is writing automated tests (Attempt {attempt})..."
            root_cause = "QA Engineer flagged source code as not test-friendly."
            note_prefix = "Requested Coder testability revision"
            with console.status(status_msg, spinner="dots"):
                authored_tests, code_revision, _ = qa_agent.generate_tests(
                    task_description=effective_task,
                    spec=spec,
                    source_files=source_files,
                    existing_tests=existing_tests,
                    failure_feedback=qa_feedback,
                    task_name=task_name,
                    attempt=attempt,
                )

        if authored_tests:
            updated_files.update(authored_tests)
            generated_files.update(authored_tests)
            self.orch.workspace.flush_to_staging(task_name, authored_tests)

        if not (code_revision and allow_code_revision_before_run):
            return None

        self._write_qa_todo(
            task_name,
            tests_written=True if should_audit else bool(existing_tests or authored_tests),
            tests_passed=False,
            note=f"{note_prefix}: {code_revision[:120]}",
        )
        return {
            "target": "CODER",
            "root_cause": root_cause,
            "fix_instructions": code_revision,
        }

    def _write_qa_todo(
        self,
        task_name: str,
        *,
        tests_written: bool,
        tests_passed: bool,
        note: str = "",
    ) -> None:
        if not task_name or config.SANDBOX_READ_ONLY:
            return
        w_box = "x" if tests_written else " "
        p_box = "x" if tests_passed else " "
        lines = [
            f"# Todo Progress for task: {task_name} (qa)",
            "- [x] Review spec and test strategy",
            f"- [{w_box}] Author/update automated tests",
            f"- [{p_box}] Compile, build, and pass automated tests in isolated sandbox",
        ]
        if note:
            lines.append(f"- [{p_box}] Latest QA result: {note}")
        try:
            write_todo_file(self.orch.repo_path, task_name, "qa", "\n".join(lines) + "\n")
        except OSError:
            pass
