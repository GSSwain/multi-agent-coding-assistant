"""ADK 2-backed WorkflowPipeline delegating execution to SwainitiAdkRunner & ADK Workflow."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from swainiti.adk_runner import HitlHandler, InterruptHandler, SwainitiAdkRunner, WorkflowRunResult
from swainiti.context import TaskContext
from swainiti.stages.coding import CodingStage
from swainiti.stages.common import build_agent_payload
from swainiti.stages.planning import PlanningStage
from swainiti.stages.qa import QAStage
from swainiti.stages.review import ReviewStage


class WorkflowPipeline:
    """Coordinates Swainiti's multi-agent coding stages via Google ADK 2 Workflow & Runner."""

    def __init__(self, orchestrator: Any):
        self.orch = orchestrator
        self.planning_stage = PlanningStage(orchestrator)
        self.coding_stage = CodingStage(orchestrator)
        self.qa_stage = QAStage(orchestrator)
        self.review_stage = ReviewStage(orchestrator)
        self.adk_runner = SwainitiAdkRunner(
            orchestrator,
            planning_stage=self.planning_stage,
            coding_stage=self.coding_stage,
            qa_stage=self.qa_stage,
            review_stage=self.review_stage,
        )

    def _build_agent_payload(
        self, task_context: TaskContext, model_name: str, **kwargs: Any
    ) -> Dict[str, Any]:
        return build_agent_payload(self.orch, task_context, model_name, **kwargs)

    def _spec_task(
        self,
        task_description: str,
        plan: str,
        complexity: str,
        client: Any,
        model_name: str,
        task_context: TaskContext,
    ) -> Optional[str]:
        return self.planning_stage.spec_task(
            task_description, plan, complexity, client, model_name, task_context
        )

    def _collect_repo_files_content(
        self,
        repo_files: List[str],
        plan: str,
        spec: str,
        summarize_references: bool = False,
    ) -> Dict[str, str]:
        return self.coding_stage.collect_repo_files_content(
            repo_files, plan, spec, summarize_references=summarize_references
        )

    def execute(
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
        """Execute a coding task through the ADK 2 graph workflow."""
        return self.adk_runner.run(
            task_description,
            model_override=model_override,
            is_resume=False,
            skip_permission_gate=skip_permission_gate,
            interactive=interactive,
            auto_approve_spec=auto_approve_spec,
            hitl_handler=hitl_handler,
            interrupt_handler=interrupt_handler,
        )

    def resume(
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
        """Resume a previously recorded task via the ADK 2 workflow without re-classifying."""
        task_description = str(task_record["task_description"])
        effective_model_override = (
            model_override if model_override is not None else task_record.get("model_override")
        )
        return self.adk_runner.run(
            task_description,
            model_override=effective_model_override,
            is_resume=True,
            task_record=task_record,
            skip_permission_gate=skip_permission_gate,
            interactive=interactive,
            auto_approve_spec=auto_approve_spec,
            hitl_handler=hitl_handler,
            interrupt_handler=interrupt_handler,
        )
