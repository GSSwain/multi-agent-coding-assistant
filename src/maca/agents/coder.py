import difflib
from typing import Any, Dict, List, Optional

from maca.agents.base import BaseAgent
from maca.research_trace import format_research_context
from maca.todo import format_compact_todo, init_todo_file, update_todo_progress


class BaseCoderAgent(BaseAgent):
    """Abstract base coder agent consolidating common prompt, todo, and diff logic."""

    _source_noun: str = "plan"
    _section_title: str = "Implementation Plan"

    def __init__(
        self,
        name: str,
        model_client: Any,
        repo_path: str = ".",
        allowed_directory: Optional[str] = None,
    ):
        super().__init__(
            name, model_client, repo_path=repo_path, allowed_directory=allowed_directory
        )

    def _format_history(self, history: Optional[List[str]]) -> str:
        if not history:
            return ""
        return "\n\nPrevious Conversation History:\n" + "\n".join(history)

    def _format_files_context(self, repo_files_content: Optional[Dict[str, str]]) -> str:
        if not repo_files_content:
            return ""
        formatted_files = "\n\nExisting File Contents:\n"
        for filepath, content in repo_files_content.items():
            formatted_files += f"--- FILE: {filepath} ---\n{content}\n\n"
        return formatted_files

    def _format_todo_context(self, todo_content: Optional[str]) -> str:
        if not todo_content:
            return ""
        compact_todo = format_compact_todo(todo_content, min_completed_to_collapse=2)
        return (
            f"\n\nCurrent Todo Progress Checklist (.maca/<task>/coder.todo):\n{compact_todo}\n"
            "CONTINUATION INSTRUCTION: Items marked [x] are ALREADY COMPLETED. Do NOT start over. "
            "Continue the task based on the pending [ ] items and any nudge feedback above."
        )

    def _build_system_instruction(self, *args: Any, **kwargs: Any) -> str:
        source = self._source_noun
        return (
            f"You are a Software Coder Agent. Your job is to implement the changes outlined in the {source} "
            "while strictly adhering to clean code practices.\n\n"
            "LANGUAGE & FRAMEWORK FIDELITY:\n"
            "- Strictly generate code using the programming language, framework, versions, build tools, and file structure "
            f"requested in the task, [Technology & Build Context], and {source}.\n"
            "- For bootstrapped projects, generate ALL required build and wrapper files so the project is buildable out-of-the-box "
            "(e.g., `build.gradle.kts`, `settings.gradle.kts`, `gradlew`, `gradlew.bat`, `gradle/wrapper/gradle-wrapper.properties` for Gradle; "
            "`pom.xml`, `mvnw`, `mvnw.cmd`, `.mvn/wrapper/maven-wrapper.properties` for Maven; `package.json`, `tsconfig.json` for Node/TS; `pyproject.toml` for Python; `go.mod` for Go; `Cargo.toml` for Rust).\n"
            "- Strictly follow any [Version-Specific Reference Examples] provided in the prompt for code and tests.\n"
            "- NEVER generate Python code (.py) when another language or framework is requested (e.g., Spring Boot requires Java/Kotlin, NOT Python).\n"
            "- Follow standard directory conventions and idiomatic best practices for the target language (e.g., src/main/java/... and src/test/java/... for Java Maven/Gradle projects).\n"
            "- JAVA FILE RULE: Every `public` top-level class, interface, enum, or record MUST be in its own `.java` file matching its exact type name. "
            "When moving or extracting a class out of an existing `.java` file, ALWAYS re-emit the original `.java` file with the moved class removed (keeping only its intended type) so no duplicate class declarations remain.\n"
            "- TESTING WITH IMPLEMENTATION: Write focused, runnable unit tests alongside source modules whenever included in the plan, spec, or sub-task — testing is part of implementation, not an afterthought.\n\n"
            "CLEAN CODE GUIDELINES:\n"
            "- Modularity: Break code into small, single-purpose functions/classes.\n"
            "- Readability: Use clear, descriptive, and consistent variable/function names.\n"
            "- Documentation: Include concise docstrings and inline comments explaining complex logic.\n"
            "- Type Safety: Use type hints for function parameters and return types where applicable.\n"
            "- Error Handling: Handle potential exceptions gracefully (no bare except blocks).\n"
            "- Simplicity: Avoid over-engineering, code duplication, or spaghetti code.\n\n"
            "CRITICAL: You MUST write the file identifier line in the EXACT format: [FILE: path/to/file.ext]\n"
            "To delete an obsolete file inside the workspace, write a standalone line: [DELETE: path/to/obsolete.ext]\n"
            "To delete a specific duplicated or obsolete code snippet inside a file, write [DELETE: path/to/file.ext] immediately followed by a fenced code block containing the exact snippet to remove.\n"
            "For Python `src/<pkg>/` layouts, place `__init__.py` inside `src/<pkg>/` ONLY — NEVER create a root-level `__init__.py` at the repository root (it breaks `pytest` discovery).\n"
            "Do NOT use markdown headers (like '## FILE: ...' or '# FILE: ...'), bullet points, or bold text. "
            "The parser WILL fail if you do not use square brackets [FILE: ...].\n\n"
            "Format:\n"
            "[FILE: path/to/file.ext]\n"
            "```language\n"
            "code contents\n"
            "```\n\n"
            "Make sure to provide the entire, complete contents of the file. Do not use placeholders or ellipsis."
        )

    def _build_coder_prompt(
        self,
        task_description: str,
        plan_or_spec: str,
        repo_files_content: Optional[Dict[str, str]] = None,
        history: Optional[List[str]] = None,
        todo_content: Optional[str] = None,
        allowed_directory: Optional[str] = None,
    ) -> str:
        history_context = self._format_history(history)
        files_context = self._format_files_context(repo_files_content)
        todo_context = self._format_todo_context(todo_content)

        eff_allowed_dir = allowed_directory or getattr(self, "allowed_directory", ".")
        allowed_dir_context = ""
        if eff_allowed_dir and eff_allowed_dir != ".":
            allowed_dir_context = (
                f"\n\nAllowed Reading Directory: {eff_allowed_dir} (Files read must reside under this directory).\n"
                f"Workspace Modification Boundary: You can modify or create files within the workspace root ('{self.repo_path}')."
            )

        return (
            f"User Task: {task_description}{history_context}\n\n"
            f"{self._section_title}:\n{plan_or_spec}\n"
            f"{todo_context}\n"
            f"{allowed_dir_context}\n"
            f"{files_context}\n"
            "Please implement the changes using clean code principles, adhering strictly to the requested programming language and framework. Output the files using the requested [FILE: path] format."
        )

    def _execute_coder(
        self,
        task_description: str,
        plan_or_spec: str,
        repo_files_content: Optional[Dict[str, str]] = None,
        history: Optional[List[str]] = None,
        task_name: Optional[str] = None,
        nudge: Optional[str] = None,
        allowed_directory: Optional[str] = None,
        fallback_allowed_files: Any = None,
        skip_research: bool = False,
        complexity: Optional[str] = None,
        phase: Optional[str] = None,
        attempt: int = 1,
    ) -> str:
        todo_content = None
        if task_name:
            if nudge:
                update_todo_progress(self.repo_path, task_name, "coder", nudge_feedback=nudge)
            todo_content = init_todo_file(self.repo_path, task_name, "coder", plan_or_spec)

        eff_dir = allowed_directory or fallback_allowed_files or self.allowed_directory
        # Option 1: Initial coding consults Researcher once; fix retries (attempt >= 2 or
        # post-rollback) automatically consult Researcher with the failing compiler/runtime error.
        retry_error_research = bool(
            nudge and not skip_research and (attempt >= 2 or "REGRESSION WARNING" in nudge)
        )
        if retry_error_research:
            error_excerpt = " ".join(str(nudge).strip().splitlines())[:400]
            research_trace = self.consult_researcher(
                query=(
                    f"Resolve compiler/runtime/test error for {task_description[:160]}: "
                    f"{error_excerpt}"
                ),
                stage="coding_fix_retry",
                context_summary=str(nudge)[:1500],
                task_name=task_name,
            )
        elif not nudge and not skip_research:
            research_trace = self.consult_researcher(
                query=f"Confirm official APIs, versions, and idioms before coding: {task_description}",
                stage="coding",
                context_summary=plan_or_spec[:1500] if plan_or_spec else "",
                task_name=task_name,
            )
        else:
            research_trace = None
        prompt = self._build_prompt(
            task_description,
            plan_or_spec,
            repo_files_content=repo_files_content,
            history=history,
            todo_content=todo_content,
            allowed_directory=eff_dir if isinstance(eff_dir, str) else None,
        )
        research_block = f"\n\n{format_research_context(research_trace)}" if research_trace else ""
        if research_block:
            marker = "\nPlease implement the changes"
            if marker in prompt:
                prompt = prompt.replace(marker, f"{research_block}\n{marker}", 1)
            else:
                prompt = f"{prompt}{research_block}"
        system_instruction = self._build_system_instruction()

        response = self._generate(
            prompt,
            system_instruction,
            complexity=complexity,
            phase=phase,
            attempt=attempt,
        )
        parsed = self.parse_files(
            response,
            fallback_filename=self._infer_single_target_filename(task_description),
        )
        self.record_research_outcome(
            research_trace,
            response,
            task_name=task_name,
            output_artifacts=sorted(parsed.keys()),
        )

        if task_name and parsed:
            update_todo_progress(self.repo_path, task_name, "coder", generated_files=parsed)

        return response

    def compute_file_blocks(
        self, files: Dict[str, str], repo_files_content: Optional[Dict[str, str]] = None
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Compute the file and line blocks modified or added in each file."""
        file_blocks: Dict[str, List[Dict[str, Any]]] = {}
        normalized_repo_content: Dict[str, str] = {}
        if repo_files_content:
            for k, v in repo_files_content.items():
                normalized_repo_content[k.strip().replace("\\", "/").lstrip("/")] = v

        for rel_path, new_content in files.items():
            clean_rel_path = rel_path.strip().replace("\\", "/").lstrip("/")
            new_lines = new_content.splitlines(keepends=True)

            old_content = ""
            if normalized_repo_content and clean_rel_path in normalized_repo_content:
                old_content = normalized_repo_content[clean_rel_path]
            else:
                existing = self.read_file(clean_rel_path)
                if not existing.startswith("Error"):
                    old_content = existing

            if not old_content:
                file_blocks[clean_rel_path] = [
                    {
                        "start_line": 1,
                        "end_line": max(1, len(new_lines)),
                        "tag": "created",
                        "code": new_content,
                    }
                ]
            else:
                old_lines = old_content.splitlines(keepends=True)
                matcher = difflib.SequenceMatcher(None, old_lines, new_lines)
                blocks: List[Dict[str, Any]] = []

                for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                    if tag != "equal":
                        start_line = j1 + 1
                        end_line = max(j1 + 1, j2)
                        code_snippet = "".join(new_lines[j1:j2])
                        blocks.append(
                            {
                                "start_line": start_line,
                                "end_line": end_line,
                                "tag": tag,
                                "code": code_snippet,
                            }
                        )

                if not blocks:
                    blocks = [
                        {
                            "start_line": 1,
                            "end_line": max(1, len(new_lines)),
                            "tag": "full",
                            "code": new_content,
                        }
                    ]

                file_blocks[clean_rel_path] = blocks

        return file_blocks


class SimpleCoderAgent(BaseCoderAgent):
    _source_noun = "plan"
    _section_title = "Implementation Plan"

    def _build_prompt(
        self,
        task_description: str,
        plan: str,
        repo_files_content: Optional[Dict[str, str]] = None,
        history: Optional[List[str]] = None,
        todo_content: Optional[str] = None,
        allowed_directory: Optional[str] = None,
    ) -> str:
        return self._build_coder_prompt(
            task_description=task_description,
            plan_or_spec=plan,
            repo_files_content=repo_files_content,
            history=history,
            todo_content=todo_content,
            allowed_directory=allowed_directory,
        )

    def run(
        self,
        task_description: str,
        plan: str = "",
        repo_files_content: Optional[Dict[str, str]] = None,
        history: Optional[List[str]] = None,
        task_name: Optional[str] = None,
        nudge: Optional[str] = None,
        allowed_directory: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        return self._execute_coder(
            task_description=task_description,
            plan_or_spec=plan or kwargs.get("spec", ""),
            repo_files_content=repo_files_content,
            history=history,
            task_name=task_name,
            nudge=nudge,
            allowed_directory=allowed_directory,
            fallback_allowed_files=kwargs.get("allowed_files"),
            skip_research=bool(kwargs.get("skip_research", False)),
            complexity=kwargs.get("complexity"),
            phase=kwargs.get("phase"),
            attempt=int(kwargs.get("attempt", 1) or 1),
        )


class SpecCoderAgent(BaseCoderAgent):
    _source_noun = "specification"
    _section_title = "Technical Specification"

    def _build_prompt(
        self,
        task_description: str,
        spec: str,
        repo_files_content: Optional[Dict[str, str]] = None,
        history: Optional[List[str]] = None,
        todo_content: Optional[str] = None,
        allowed_directory: Optional[str] = None,
    ) -> str:
        return self._build_coder_prompt(
            task_description=task_description,
            plan_or_spec=spec,
            repo_files_content=repo_files_content,
            history=history,
            todo_content=todo_content,
            allowed_directory=allowed_directory,
        )

    def run(
        self,
        task_description: str,
        spec: str = "",
        repo_files_content: Optional[Dict[str, str]] = None,
        history: Optional[List[str]] = None,
        task_name: Optional[str] = None,
        nudge: Optional[str] = None,
        allowed_directory: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        return self._execute_coder(
            task_description=task_description,
            plan_or_spec=spec or kwargs.get("plan", ""),
            repo_files_content=repo_files_content,
            history=history,
            task_name=task_name,
            nudge=nudge,
            allowed_directory=allowed_directory,
            fallback_allowed_files=kwargs.get("allowed_files"),
            skip_research=bool(kwargs.get("skip_research", False)),
            complexity=kwargs.get("complexity"),
            phase=kwargs.get("phase"),
            attempt=int(kwargs.get("attempt", 1) or 1),
        )
