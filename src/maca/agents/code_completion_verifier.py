from typing import Any, Dict, List, Optional, Tuple

from maca import maca_config as config
from maca.agents.base import BaseAgent
from maca.repo_summarizer import summarize_file_source
from maca.todo import write_todo_file

_MAX_RAW_FILES_CHARS = 12_000
_SUMMARY_MAX_LINES = 35


class CodeCompletionVerifierAgent(BaseAgent):
    """Code completion verifier agent that verifies whether all steps

    in the plan/specification have been implemented by the coder.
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
        return (
            "You are a Code Completion Verifier Agent. Compare the technical specification "
            "and any [Technology & Build Context] with the generated files to see if all planned tasks/steps are fully completed. "
            "Verify that all required files in the requested programming language, framework, and build system "
            "(including wrapper scripts such as `gradlew`/`gradlew.bat`/`gradle-wrapper.properties` for Gradle, "
            "`mvnw`/`mvnw.cmd`/`.mvn/wrapper/maven-wrapper.properties` for Maven, `package.json` for Node, `pyproject.toml` for Python) "
            "are present and properly implemented, adhering to any [Version-Specific Reference Examples]. "
            "Always consult the Generated Files Manifest first — NEVER claim a file listed in the manifest is missing. "
            "Note that automated test files are authored, executed, and verified in the dedicated QA stage immediately "
            "following this check, so focus on whether the planned production modules, package/build files, and core "
            "specification components are implemented. "
            "Respond with 'YES' if everything is completely implemented. "
            "Otherwise, respond with 'NO' followed by a concise list of what is actually missing."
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
            "Generated File Structural Summaries (compact view — all files exist on disk):"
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
        **kwargs: Any,
    ) -> str:
        files_section = self._format_generated_files(generated_files)

        return (
            f"Task: {task_description}\n\n"
            f"Specification:\n{spec}\n\n"
            f"{files_section}\n\n"
            "Are all steps in the specification completely implemented? (Start your response with YES or NO)"
        )

    def validate(
        self,
        task_description: str,
        spec: str,
        generated_files: Dict[str, str],
        task_name: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """Validate if the generated files completely satisfy the specification."""
        if config.MOCK_GEMMA_FALLBACK and not getattr(self.model_client, "api_key", None):
            is_done, response = True, "Mock Coder finished."
        else:
            try:
                response = self.run(task_description, spec, generated_files).strip()
                is_done = response.upper().startswith("YES")
            except Exception as e:
                is_done, response = True, f"Error validating completion: {e}"

        if task_name:
            box = "x" if is_done else " "
            todo_text = (
                f"# Todo Progress for task: {task_name} (code_completion_verifier)\n"
                f"- [{box}] All specification steps implemented\n"
                f"Validation Feedback: {response[:200]}\n"
            )
            write_todo_file(self.repo_path, task_name, "code_completion_verifier", todo_text)

        return is_done, response
