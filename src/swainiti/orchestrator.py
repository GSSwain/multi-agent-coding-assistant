import os
from typing import Any, Dict, List, Optional

from swainiti.adk_runner import HitlHandler, InterruptHandler, WorkflowRunResult
from swainiti.agents.clarifier import ClarifierAgent
from swainiti.agents.code_completion_verifier import CodeCompletionVerifierAgent
from swainiti.agents.coder import SimpleCoderAgent, SpecCoderAgent
from swainiti.agents.planner import PlannerAgent
from swainiti.agents.qa import QAEngineerAgent
from swainiti.agents.reviewer import ReviewerAgent
from swainiti.agents.spec import SpecAgent
from swainiti.agents.task_classifier import TaskClassifierAgent
from swainiti.display import OrchestratorDisplay
from swainiti.health import BackendHealthService
from swainiti.models.router import ModelRouter
from swainiti.pipeline import WorkflowPipeline
from swainiti.rich_compat import Console, Prompt
from swainiti.task_store import TaskStore
from swainiti.workspace import WorkspaceManager

__all__ = [
    "ClarifierAgent",
    "CodeCompletionVerifierAgent",
    "ModelRouter",
    "Orchestrator",
    "PlannerAgent",
    "Prompt",
    "QAEngineerAgent",
    "ReviewerAgent",
    "SimpleCoderAgent",
    "SpecAgent",
    "SpecCoderAgent",
    "TaskClassifierAgent",
    "TaskStore",
    "WorkflowPipeline",
    "WorkflowRunResult",
    "WorkspaceManager",
]

console = Console()


class Orchestrator:
    """Central facade coordinating Swainiti's ADK 2 workflow, workspace, and model health."""

    def __init__(
        self,
        repo_path: str = ".",
        allowed_directory: Optional[str] = None,
        progress_mode: Optional[str] = None,
    ):
        self.repo_path = os.path.abspath(repo_path)
        self.allowed_directory = allowed_directory or "."
        self.workspace = WorkspaceManager(self.repo_path, allowed_directory=self.allowed_directory)
        self.task_store = TaskStore(self.repo_path)
        self.classifier = TaskClassifierAgent()
        self.evaluator = self.classifier  # Backward compatibility alias
        self.conversation_history: List[str] = []
        self.display = OrchestratorDisplay(console, progress_mode=progress_mode)
        self.pipeline = WorkflowPipeline(self)

    def _is_coder_done(
        self,
        client: Any,
        task_description: str,
        spec: str,
        generated_files: Dict[str, str],
        task_name: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
        deleted_files: Optional[List[str]] = None,
    ):
        """Validate if the coder has completed all planned steps via CodeCompletionVerifierAgent."""
        verifier = CodeCompletionVerifierAgent(
            client, repo_path=self.repo_path, allowed_directory=self.allowed_directory
        )
        tech_context = context.get("tech_context") if isinstance(context, dict) else None
        return verifier.validate(
            task_description,
            spec,
            generated_files,
            task_name=task_name,
            tech_context=tech_context,
            deleted_files=deleted_files,
        )

    def _is_gemini_online(self) -> bool:
        return BackendHealthService.is_gemini_online()

    def _is_claude_online(self) -> bool:
        return BackendHealthService.is_claude_online()

    def check_backends_status(self, run_handshakes: bool = False) -> Dict[str, str]:
        return BackendHealthService.check_backends_status(run_handshakes=run_handshakes)

    def run_task(
        self,
        task_description: str,
        model_override: Optional[str] = None,
        *,
        skip_permission_gate: bool = True,
        interactive: bool = True,
        auto_approve_spec: bool = False,
        hitl_handler: Optional[HitlHandler] = None,
        interrupt_handler: Optional[InterruptHandler] = None,
    ) -> WorkflowRunResult:
        """Coordinates the ADK 2 multi-agent workflow for the given coding task."""
        return self.pipeline.execute(
            task_description,
            model_override=model_override,
            skip_permission_gate=skip_permission_gate,
            interactive=interactive,
            auto_approve_spec=auto_approve_spec,
            hitl_handler=hitl_handler,
            interrupt_handler=interrupt_handler,
        )

    def resume_task(
        self,
        task_record: Dict[str, Any],
        model_override: Optional[str] = None,
        *,
        skip_permission_gate: bool = True,
        interactive: bool = True,
        auto_approve_spec: bool = False,
        hitl_handler: Optional[HitlHandler] = None,
        interrupt_handler: Optional[InterruptHandler] = None,
    ) -> WorkflowRunResult:
        """Resume a previously recorded task without classifying the 'continue' prompt."""
        return self.pipeline.resume(
            task_record,
            model_override=model_override,
            skip_permission_gate=skip_permission_gate,
            interactive=interactive,
            auto_approve_spec=auto_approve_spec,
            hitl_handler=hitl_handler,
            interrupt_handler=interrupt_handler,
        )
