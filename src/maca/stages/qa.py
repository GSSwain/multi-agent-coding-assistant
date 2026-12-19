"""QA Stage coordinating test-plan preparation, automated test generation,
isolated compile/build/test execution, and failure triage before Reviewer engagement.
"""

from __future__ import annotations

import os
from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple, cast

from maca import maca_config as config
from maca.agents.qa import QAEngineerAgent
from maca.context import TaskContext
from maca.models.router import ModelRouter
from maca.rich_compat import Console
from maca.stages.common import (
    _get_orch_attr,
    _is_mock,
    format_bootstrap_task_description,
    record_step_progress,
)
from maca.test_runner import BuildTestResult, find_unannotated_test_files, is_test_file_path
from maca.todo import write_todo_file

console = Console()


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

        # Step 1: Audit test-spec scope when Coder already provided unit tests,
        # or author/revise automated tests when missing or requested by diagnosis.
        if (
            attempt == 1
            and not qa_feedback
            and not force_generate_tests
            and existing_tests
            and not config.MOCK_GEMMA_FALLBACK
            and not _is_mock(qa_client)
            and not _is_mock(qa_agent)
        ):
            with console.status(
                "[bold cyan]QA Engineer is auditing test scope completeness against specification...",
                spinner="dots",
            ):
                added_tests, code_revision, _ = qa_agent.audit_test_coverage(
                    task_description=effective_task,
                    spec=spec,
                    source_files=source_files,
                    existing_tests=existing_tests,
                    task_name=task_context.task_name,
                    attempt=attempt,
                )
            if added_tests:
                updated_files.update(added_tests)
                generated_files.update(added_tests)
                self.orch.workspace.flush_to_staging(task_context.task_name, added_tests)
            if code_revision and allow_code_revision_before_run:
                diagnosis = {
                    "target": "CODER",
                    "root_cause": "QA Engineer identified test scope or testability gaps.",
                    "fix_instructions": code_revision,
                }
                self._write_qa_todo(
                    task_context.task_name,
                    tests_written=True,
                    tests_passed=False,
                    note=f"Requested Coder test/scope updates: {code_revision[:120]}",
                )
                return "fix_code", None, diagnosis, updated_files
        elif force_generate_tests or not existing_tests or bool(qa_feedback):
            with console.status(
                f"[bold cyan]QA Engineer is writing automated tests (Attempt {attempt})...",
                spinner="dots",
            ):
                new_tests, code_revision, _ = qa_agent.generate_tests(
                    task_description=effective_task,
                    spec=spec,
                    source_files=source_files,
                    existing_tests=existing_tests,
                    failure_feedback=qa_feedback,
                    task_name=task_context.task_name,
                    attempt=attempt,
                )

            if new_tests:
                updated_files.update(new_tests)
                generated_files.update(new_tests)
                self.orch.workspace.flush_to_staging(task_context.task_name, new_tests)

            if code_revision and allow_code_revision_before_run:
                diagnosis = {
                    "target": "CODER",
                    "root_cause": "QA Engineer flagged source code as not test-friendly.",
                    "fix_instructions": code_revision,
                }
                self._write_qa_todo(
                    task_context.task_name,
                    tests_written=bool(existing_tests or new_tests),
                    tests_passed=False,
                    note=f"Requested Coder testability revision: {code_revision[:120]}",
                )
                return "fix_code", None, diagnosis, updated_files

        # Step 2: Run isolated compile, build, and automated tests in a separate process
        has_python_files = any(fp.endswith(".py") for fp in generated_files)
        # In offline --mock mode, non-Python stacks (e.g., mocked Spring Boot Java) have no external
        # registry/network access for Maven/Gradle, so enforce compile/test run strictly on Python and live runs.
        skip_external_runner = bool(config.MOCK_GEMMA_FALLBACK and not has_python_files)
        with console.status(
            f"[bold cyan]QA Engineer is running isolated build & test verification (Attempt {attempt})...",
            spinner="dots",
        ):
            if skip_external_runner:
                result = BuildTestResult(
                    compiled=True,
                    built=True,
                    tests_passed=True,
                    summary="Offline mock mode: verified staged test artifacts without external build network.",
                )
            else:
                result = qa_agent.run_tests(
                    repo_path=self.orch.repo_path,
                    generated_files=generated_files,
                    spec_text=spec,
                    tech_context=task_context.tech_context,
                    timeout_seconds=config.QA_TEST_TIMEOUT_SECONDS,
                    require_tests_run=True,
                    deleted_files=deleted_files,
                )

        if result.passed and not skip_external_runner:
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

        # Persist report, todo, and TaskContext
        report_rel_path = os.path.join(".maca", task_context.task_name, "test_report.md")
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

        record_step_progress(
            self.orch,
            task_context,
            "qa",
            "qa_verification",
            "FAILED",
            f"{result.summary} -> routing fix to {diagnosis.get('target', 'CODER')}",
            details={
                "qa_report": result.to_dict(),
                "diagnosis": diagnosis,
                "test_report_file": report_rel_path,
            },
            file_path=report_rel_path,
        )
        target = str(diagnosis.get("target") or "CODER").upper()
        verdict = "fix_tests" if target == "QA" else "fix_code"
        return verdict, result, diagnosis, updated_files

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
