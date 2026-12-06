from typing import Any, List, Optional

from maca.agents.base import BaseAgent
from maca.research_trace import format_research_context
from maca.todo import write_todo_file


class SpecAgent(BaseAgent):
    def __init__(
        self,
        model_client: Any,
        repo_path: str = ".",
        allowed_directory: Optional[str] = None,
    ):
        super().__init__(
            "SpecWriter", model_client, repo_path=repo_path, allowed_directory=allowed_directory
        )

    def _build_system_instruction(self, *args: Any, **kwargs: Any) -> str:
        return (
            "You are a Technical Specification Agent. Your job is to analyze the user request "
            "and the provided implementation plan, and generate a detailed technical specification. "
            "The specification should outline exactly what needs to be implemented, the expected "
            "behavior, and the specific file changes required. "
            "Do NOT write the actual code. Focus on the requirements, constraints, and architecture.\n\n"
            "LANGUAGE & FRAMEWORK FIDELITY:\n"
            "- Strictly preserve the programming language, framework, versions, build tools, and directory structure "
            "specified in the plan, task, and any [Technology & Build Context].\n"
            "- Specify exact file paths, package declarations, dependencies, build wrapper files "
            "(e.g., `gradlew`, `gradlew.bat`, `gradle/wrapper/gradle-wrapper.properties` for Gradle; "
            "`mvnw`, `mvnw.cmd`, `.mvn/wrapper/maven-wrapper.properties` for Maven; `package.json` scripts/`tsconfig.json` for Node; `pyproject.toml` for Python), "
            "and test configuration appropriate for the target ecosystem.\n"
            "- Strictly adhere to any [Version-Specific Reference Examples] provided when the model predates the target version.\n"
            "- NEVER substitute or default to Python when another language or framework is requested.\n\n"
            "SUB-TASK COMPLEXITY & DEPENDENCY DAG BREAKDOWN (REQUIRED):\n"
            "Include a `## Implementation Tasks` section breaking the work into discrete, cohesive sub-tasks "
            "(typically 2–6 tasks: T1, T2, ..., grouped cleanly by module/layer rather than splitting one file into many tiny edits) "
            "forming an acyclic dependency graph (DAG). Keep routine sub-tasks SIMPLE so MACA "
            "executes most work locally on Gemma 4, escalating only genuinely harder sub-tasks to cloud tiers:\n"
            "- `SIMPLE`: scaffolding, DTOs/models, configs, boilerplate, straightforward edits, basic unit tests (local model)\n"
            "- `MEDIUM`: moderate service wiring, CRUD handlers, API/UI components\n"
            "- `COMPLEX` / `VERY_COMPLEX`: hard algorithms, concurrency/state machines, security-critical logic, deep refactors\n\n"
            "Use this exact human-editable format for each sub-task (so the user can review/edit tags during approval):\n"
            "- **T1**: <short title> [COMPLEXITY: SIMPLE] [DEPENDS: none] [FILES: path/to/file1, path/to/file2]\n"
            "  <1-2 concise sentences describing exact implementation requirements>\n"
            "- **T2**: <short title> [COMPLEXITY: COMPLEX] [DEPENDS: T1] [FILES: path/to/file3]\n"
            "  <1-2 concise sentences describing exact implementation requirements>\n"
            "Dependencies MUST be acyclic (reference only valid upstream task IDs)."
        )

    def _build_prompt(
        self,
        task_description: str,
        plan: str,
        history: Optional[List[str]] = None,
        research_context: str = "",
    ) -> str:
        history_str = ""
        if history:
            history_str = "\n\nPrevious Conversation History:\n" + "\n".join(history)
        research_str = f"\n\n{research_context.strip()}" if research_context.strip() else ""

        return (
            f"User Task: {task_description}{history_str}\n\n"
            f"Implementation Plan:\n{plan}{research_str}\n\n"
            "Please output a detailed technical specification in markdown format based on this plan. "
            "Ensure all technical specifications, file paths, and dependencies reflect the requested language and framework."
        )

    def run(
        self,
        task_description: str,
        plan: str,
        history: Optional[List[str]] = None,
        task_name: Optional[str] = None,
    ) -> str:
        research_trace = self.consult_researcher(
            query=f"Spec verification & latest official versions/best practices for: {task_description}",
            stage="spec",
            context_summary=plan[:1500] if plan else "",
            task_name=task_name,
        )
        research_context = format_research_context(research_trace) if research_trace else ""

        system_instruction = self._build_system_instruction()
        prompt = self._build_prompt(
            task_description,
            plan,
            history=history,
            research_context=research_context,
        )
        spec = self._generate(prompt, system_instruction)
        self.record_research_outcome(
            research_trace,
            spec,
            task_name=task_name,
            output_artifacts=["spec.md"],
        )

        if task_name:
            todo_text = (
                f"# Todo Progress for task: {task_name} (spec)\n"
                f"- [x] Analyze implementation plan\n"
                f"- [x] Generate detailed technical specification\n"
            )
            write_todo_file(self.repo_path, task_name, "spec", todo_text)

        return spec
