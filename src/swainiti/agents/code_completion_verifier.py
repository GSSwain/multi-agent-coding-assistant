from typing import Any, Dict, List, Optional, Sequence, Tuple

from swainiti import swainiti_config as config
from swainiti.agents.base import BaseAgent
from swainiti.repo_summarizer import summarize_file_source
from swainiti.schemas import VerificationInput, VerificationOutput
from swainiti.test_runner import (
    BuildTestResult,
    extract_concise_failure_output,
    find_unannotated_test_files,
    has_test_files,
    run_build_and_tests,
)
from swainiti.todo import write_todo_file

_MAX_RAW_FILES_CHARS = 12_000
_SUMMARY_MAX_LINES = 35


class CodeCompletionVerifierAgent(BaseAgent):
    """Code completion verifier agent that verifies whether all steps in the plan/spec
    are implemented, compile cleanly, and pass automated unit tests.
    """

    def __init__(
        self,
        model_client: Any,
        repo_path: str = ".",
        allowed_directory: Optional[str] = None,
    ):
        super().__init__(
            "CodeCompletionVerifier",
            model_client,
            repo_path=repo_path,
            allowed_directory=allowed_directory,
        )

    def _build_system_instruction(self, *args: Any, **kwargs: Any) -> str:
        base = (
            "You are a Code Completion Verifier Agent. Compare the technical specification "
            "and any [Technology & Build Context] with the generated files to see if all planned tasks/steps are fully completed. "
            "Verify that all required files in the requested programming language, framework, and build system "
            "(including build config, entrypoints, and planned unit test files) "
            "are present and properly implemented, adhering to any [Version-Specific Reference Examples]. "
            "Always consult the Generated Files Manifest first — NEVER claim a file listed in the manifest is missing. "
            "Treat leading `/` or `./` path prefixes (e.g. `/src/app.py` vs `src/app.py`) as the same workspace-relative file. "
            "When files are shown as Structural Summaries, method bodies, annotations, and record fields are intentionally omitted for compactness — NEVER claim a summarized file is empty or stubbed (check its line count in the manifest and the automated build/test status instead). "
            'Return ONLY valid JSON matching {"done": true|false, "missing": ["..."]}. '
            'Use `"done": true` and `"missing": []` if everything is completely implemented; '
            'otherwise use `"done": false` and list only what is actually missing.'
        )
        gen_files = kwargs.get("generated_files")
        file_keys = gen_files.keys() if isinstance(gen_files, dict) else None
        return self._append_tech_skills(
            base,
            "verifier",
            task_description=str(kwargs.get("task_description") or ""),
            files=file_keys,
        )

    @staticmethod
    def _format_generated_files(generated_files: Dict[str, str]) -> str:
        """Render an explicit file manifest plus raw or summarized file bodies.

        When the total generated codebase exceeds ``_MAX_RAW_FILES_CHARS``, each
        file is rendered via :func:`summarize_file_source` so every file stays
        visible inside smaller local-model context windows instead of being
        silently middle-truncated by pre-flight budget enforcement.
        """
        if not generated_files:
            return "Generated Files Manifest (0 files):\n(none)\n"

        sorted_items = sorted(generated_files.items())
        manifest_lines: List[str] = [f"Generated Files Manifest ({len(sorted_items)} files):"]
        total_chars = 0
        for filepath, content in sorted_items:
            line_count = len(content.splitlines()) if content else 0
            manifest_lines.append(f"- {filepath} ({line_count} lines)")
            total_chars += len(content)

        use_summaries = total_chars > _MAX_RAW_FILES_CHARS
        header = (
            "Generated File Structural Summaries (compact view — method bodies, annotations, and "
            "record fields are intentionally omitted here; full implementations exist on disk):"
            if use_summaries
            else "Generated Files:"
        )

        body_chunks: List[str] = []
        for filepath, content in sorted_items:
            if use_summaries:
                summary = summarize_file_source(filepath, content, max_lines=_SUMMARY_MAX_LINES)
                rendered = summary if summary else content[:800]
            else:
                rendered = content
            body_chunks.append(f"--- FILE: {filepath} ---\n{rendered}")

        return "\n".join(manifest_lines) + "\n\n" + header + "\n" + "\n\n".join(body_chunks)

    def _build_prompt(
        self,
        task_description: str,
        spec: str,
        generated_files: Dict[str, str],
        *args: Any,
        build_summary: str = "",
        **kwargs: Any,
    ) -> str:
        files_section = self._format_generated_files(generated_files)
        build_section = (
            f"\nAutomated Compile/Build/Test Gate Result: PASSED ({build_summary})\n"
            if build_summary
            else ""
        )

        return (
            f"Task: {task_description}\n\n"
            f"Specification:\n{spec}\n"
            f"{build_section}\n"
            f"{files_section}\n\n"
            'Are all steps in the specification completely implemented? Return JSON `{"done": true|false, "missing": [...]}`.'
        )

    def verify_build_and_tests(
        self,
        spec: str,
        generated_files: Dict[str, str],
        *,
        tech_context: Optional[Dict[str, Any]] = None,
        deleted_files: Optional[Sequence[str]] = None,
    ) -> Optional[BuildTestResult]:
        """Compile and execute any existing automated tests in an isolated sandbox."""
        if not generated_files:
            return None
        has_tests = has_test_files(generated_files, self.repo_path)
        return run_build_and_tests(
            self.repo_path,
            generated_files,
            spec_text=spec,
            tech_context=tech_context,
            timeout_seconds=config.QA_TEST_TIMEOUT_SECONDS,
            require_tests_run=has_tests,
            deleted_files=deleted_files,
        )

    def _run_llm_verification(
        self,
        task_description: str,
        spec: str,
        generated_files: Dict[str, str],
        build_summary: str,
    ) -> Tuple[bool, str]:
        try:
            ver_in = VerificationInput(
                task_description=task_description,
                spec=spec,
                generated_files=generated_files,
                build_summary=build_summary,
            )
            rendered_prompt = self._build_prompt(
                task_description,
                spec,
                generated_files,
                build_summary=build_summary,
            )
            parsed_out, raw_resp = self._generate_structured(
                input_schema=VerificationInput,
                output_schema=VerificationOutput,
                input_data=ver_in,
                system_instruction=self._build_system_instruction(
                    task_description=task_description,
                    generated_files=generated_files,
                ),
                rendered_prompt=rendered_prompt,
                phase="verify",
            )
            if parsed_out is None:
                text = raw_resp.strip()
                return text.upper().startswith("YES"), text
            if parsed_out.done:
                return True, "YES - All specification steps implemented."
            if parsed_out.missing:
                bullets = "\n".join(f"- {item}" for item in parsed_out.missing)
                return False, f"NO\n{bullets}"
            return False, "NO - Incomplete implementation."
        except Exception as e:
            return True, f"Error validating completion: {e}"

    def _write_verifier_todo(
        self,
        task_name: str,
        is_done: bool,
        response: str,
        build_result: Optional[BuildTestResult],
    ) -> None:
        box = "x" if is_done else " "
        build_line = ""
        if build_result is not None:
            build_box = "x" if build_result.passed else " "
            build_line = (
                f"- [{build_box}] Compile, build, and unit tests verified "
                f"({build_result.summary})\n"
            )
        todo_text = (
            f"# Todo Progress for task: {task_name} (code_completion_verifier)\n"
            f"{build_line}"
            f"- [{box}] All specification steps implemented\n"
            f"Validation Feedback: {response[:200]}\n"
        )
        write_todo_file(self.repo_path, task_name, "code_completion_verifier", todo_text)

    def validate(
        self,
        task_description: str,
        spec: str,
        generated_files: Dict[str, str],
        task_name: Optional[str] = None,
        *,
        tech_context: Optional[Dict[str, Any]] = None,
        deleted_files: Optional[Sequence[str]] = None,
        run_build_check: bool = True,
    ) -> Tuple[bool, str]:
        """Validate that generated files compile, pass existing tests, and satisfy the spec."""
        self._record_agent_run()
        build_result: Optional[BuildTestResult] = None
        if run_build_check and generated_files:
            build_result = self.verify_build_and_tests(
                spec,
                generated_files,
                tech_context=tech_context,
                deleted_files=deleted_files,
            )

        if build_result is not None and not build_result.passed:
            err_output = extract_concise_failure_output(
                build_result.stdout, build_result.stderr, max_chars=2500
            )
            failure_kind = (
                "Compilation/Build FAILED"
                if (not build_result.compiled or not build_result.built)
                else "Automated unit tests FAILED"
            )
            is_done = False
            response = (
                f"NO - {failure_kind} ({build_result.summary}). "
                f"Fix all compiler/build/test errors before proceeding:\n{err_output}"
            )
        elif run_build_check and (stripped := find_unannotated_test_files(generated_files)):
            is_done = False
            response = (
                "NO - Test file(s) are missing executable test annotations (@Test / def test_): "
                + ", ".join(stripped)
                + ". Restore executable test annotations and fix the underlying bug instead of disabling tests."
            )
        else:
            passed_summary = build_result.summary if build_result is not None else ""
            is_done, response = self._run_llm_verification(
                task_description, spec, generated_files, passed_summary
            )

        if task_name:
            self._write_verifier_todo(task_name, is_done, response, build_result)

        return is_done, response
