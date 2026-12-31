from typing import Any, List, Optional

from swainiti.agents.base import BaseAgent
from swainiti.todo import write_todo_file


class PlannerAgent(BaseAgent):
    def __init__(
        self,
        model_client: Any,
        repo_path: str = ".",
        allowed_directory: Optional[str] = None,
    ):
        super().__init__(
            "Planner", model_client, repo_path=repo_path, allowed_directory=allowed_directory
        )

    def _build_system_instruction(self, *args: Any, **kwargs: Any) -> str:
        base = (
            "You are a technical Planner Agent. Your job is to analyze the user request "
            "and create a structured markdown implementation plan. "
            "Do NOT write any code implementation or scripts. Only write the steps and "
            "identify which files need to be created or modified.\n\n"
            "LANGUAGE & FRAMEWORK FIDELITY:\n"
            "- Identify the target programming language, framework, versions, and build tools from the task and any [Technology & Build Context].\n"
            "- Plan COMPLETE, buildable project scaffolding including build configurations, wrapper scripts (when applicable), entrypoints, and tests.\n"
            "- Strictly follow any [Version-Specific Reference Examples] supplied in the prompt.\n"
            "- NEVER default to Python (.py) unless Python is explicitly requested or the task is completely language-agnostic.\n\n"
            "BROWNFIELD CONTRACT & REQUIREMENT FIDELITY:\n"
            "- Strictly honor all [Clarified Functional Requirements & Contracts] supplied in the prompt.\n"
            "- When modifying an existing repository, preserve existing public function/method signatures, "
            "return types, rounding/precision behavior, exports, and conventions unless explicitly asked to change them."
        )
        return self._append_tech_skills(
            base,
            "planner",
            task_description=str(kwargs.get("task_description") or ""),
            files=kwargs.get("repo_files"),
        )

    def _build_prompt(
        self,
        task_description: str,
        repo_files: Optional[List[str]] = None,
        history: Optional[List[str]] = None,
        repo_map: str = "",
    ) -> str:
        files_str = "\n".join(repo_files) if repo_files else "Empty repository"
        history_str = ""
        if history:
            history_str = "\n\nPrevious Conversation History:\n" + "\n".join(history)
        repo_map_str = ""
        if repo_map and repo_map.strip():
            repo_map_str = f"\n\n## Repository Structure Summary\n{repo_map.strip()}"

        return (
            f"User Task: {task_description}{history_str}\n\n"
            f"Current Files in Repository:\n{files_str}{repo_map_str}\n\n"
            "Please output a detailed implementation plan in markdown format. "
            "Clearly indicate the files to be created or modified using [NEW] and [MODIFY] tags. "
            "Ensure all planned files match the target programming language and framework conventions requested."
        )

    def run(
        self,
        task_description: str,
        repo_files: Optional[List[str]] = None,
        history: Optional[List[str]] = None,
        task_name: Optional[str] = None,
        repo_map: str = "",
    ) -> str:
        self._record_agent_run()
        system_instruction = self._build_system_instruction(
            task_description=task_description,
            repo_files=repo_files,
        )
        prompt = self._build_prompt(
            task_description,
            repo_files=repo_files,
            history=history,
            repo_map=repo_map,
        )
        plan = self._generate(prompt, system_instruction)

        if task_name:
            todo_text = (
                f"# Todo Progress for task: {task_name} (planner)\n"
                f"- [x] Inspect repository files\n"
                f"- [x] Generate structured markdown plan\n"
            )
            write_todo_file(self.repo_path, task_name, "planner", todo_text)

        return plan
