"""Console & programmatic ADK 2 Runner wrapper with SQLite sessions and HITL loop."""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from google.adk.apps import App, ResumabilityConfig
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.sessions.base_session_service import BaseSessionService
from google.adk.sessions.sqlite_session_service import SqliteSessionService
from google.genai import types

from maca import maca_config as config
from maca.adk_workflow import (
    create_maca_workflow,
    register_workflow_runtime,
    release_workflow_runtime,
)
from maca.rich_compat import Console, Prompt
from maca.telemetry import close_local_telemetry, configure_local_telemetry

console = Console()

HitlHandler = Callable[[str, str, Dict[str, Any]], str]


@dataclass
class WorkflowRunResult:
    """Structured outcome returned by MacaAdkRunner."""

    status: str
    task_name: str = ""
    complexity: str = ""
    model_name: str = ""
    generated_files: Dict[str, str] = field(default_factory=dict)
    is_approved: bool = False
    cancelled: bool = False
    permission_denied: bool = False
    final_response: str = ""
    session_id: str = ""
    invocation_id: str = ""
    events_count: int = 0
    hitl_interrupts: List[Dict[str, Any]] = field(default_factory=list)
    state: Dict[str, Any] = field(default_factory=dict)


def default_console_hitl_handler(kind: str, message: str, payload: Dict[str, Any]) -> str:
    """Render an ADK 2 RequestInput prompt in the console using Rich Prompt."""
    from maca.stages.common import _get_orch_attr

    prompt_cls = _get_orch_attr("Prompt", Prompt)
    choices = payload.get("choices")
    default = payload.get("default")
    try:
        if choices:
            return str(
                prompt_cls.ask(
                    f"[bold yellow]{message}[/bold yellow]",
                    choices=list(choices),
                    default=default,
                )
            )
        return str(prompt_cls.ask(f"\n[bold yellow]{message}[/bold yellow]"))
    except (KeyboardInterrupt, EOFError):
        return "/cancel" if kind == "spec_approval" else "n"


def build_maca_app(name: str = "maca") -> App:
    """Construct the canonical resumable ADK 2 App wrapping MACA's graph workflow."""
    return App(
        name=name,
        root_agent=create_maca_workflow(),
        resumability_config=ResumabilityConfig(is_resumable=True),
    )


def create_session_service(
    repo_path: str,
    use_in_memory: bool = False,
) -> BaseSessionService:
    """Create a local SQLite session store under .maca/ (or InMemory in read-only/test mode)."""
    if use_in_memory or config.SANDBOX_READ_ONLY:
        return InMemorySessionService()
    db_path = os.path.join(os.path.abspath(repo_path), ".maca", "adk_sessions.db")
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    return SqliteSessionService(db_path=db_path)


def _extract_event_text(event: Any) -> Optional[str]:
    """Return text output carried by an ADK runner event, or None if absent."""
    if event.output is not None and isinstance(event.output, str):
        return str(event.output)
    if event.content and event.content.parts:
        text_parts = [str(p.text) for p in event.content.parts if getattr(p, "text", None)]
        if text_parts:
            return "\n".join(text_parts)
    return None


def _find_pending_hitl_call(event: Any) -> Optional[types.FunctionCall]:
    """Return the first pending long-running HITL function call in an event, if any."""
    if not event.long_running_tool_ids:
        return None
    for fc in event.get_function_calls():
        if fc.id in event.long_running_tool_ids and isinstance(fc, types.FunctionCall):
            return fc
    return None


class MacaAdkRunner:
    """Executes MACA's ADK 2 Workflow via Runner with console/programmatic HITL resumption."""

    def __init__(
        self,
        orchestrator: Any,
        *,
        app: Optional[App] = None,
        use_in_memory_sessions: bool = False,
        enable_telemetry: bool = True,
        planning_stage: Any = None,
        coding_stage: Any = None,
        qa_stage: Any = None,
        review_stage: Any = None,
    ):
        self.orch = orchestrator
        self.app = app or build_maca_app()
        self.use_in_memory_sessions = use_in_memory_sessions
        self.enable_telemetry = enable_telemetry
        self.planning_stage = planning_stage
        self.coding_stage = coding_stage
        self.qa_stage = qa_stage
        self.review_stage = review_stage

    async def run_async(
        self,
        task_description: str,
        *,
        model_override: Optional[str] = None,
        is_resume: bool = False,
        task_record: Optional[Dict[str, Any]] = None,
        skip_permission_gate: bool = True,
        interactive: bool = True,
        auto_approve_spec: bool = False,
        hitl_handler: Optional[HitlHandler] = None,
        user_id: str = "maca_cli",
        extra_state: Optional[Dict[str, Any]] = None,
    ) -> WorkflowRunResult:
        if self.enable_telemetry:
            configure_local_telemetry(self.orch.repo_path)

        run_id = register_workflow_runtime(
            self.orch,
            planning_stage=self.planning_stage,
            coding_stage=self.coding_stage,
            qa_stage=self.qa_stage,
            review_stage=self.review_stage,
        )
        session_service = create_session_service(
            self.orch.repo_path, use_in_memory=self.use_in_memory_sessions
        )
        runner = Runner(app=self.app, session_service=session_service)
        handler = hitl_handler or default_console_hitl_handler

        initial_state: Dict[str, Any] = {
            "maca_run_id": run_id,
            "repo_path": self.orch.repo_path,
            "allowed_directory": self.orch.allowed_directory,
            "task_description": task_description,
            "model_override": model_override,
            "is_resume": is_resume,
            "task_record": task_record,
            "skip_permission_gate": skip_permission_gate,
            "interactive": interactive,
            "auto_approve_spec": auto_approve_spec,
        }
        if extra_state:
            initial_state.update(extra_state)

        events_count = 0
        hitl_interrupts: List[Dict[str, Any]] = []
        final_response = ""
        invocation_id = ""

        try:
            session = await session_service.create_session(
                app_name=self.app.name,
                user_id=user_id,
                state=initial_state,
            )
            current_message = types.Content(role="user", parts=[types.Part(text=task_description)])
            resume_invocation_id: Optional[str] = None

            while True:
                pending_fc: Optional[types.FunctionCall] = None
                pending_inv_id: Optional[str] = None

                async for event in runner.run_async(
                    user_id=user_id,
                    session_id=session.id,
                    invocation_id=resume_invocation_id,
                    new_message=current_message,
                ):
                    events_count += 1
                    if event.invocation_id:
                        invocation_id = event.invocation_id
                    event_text = _extract_event_text(event)
                    if event_text is not None:
                        final_response = event_text

                    hitl_call = _find_pending_hitl_call(event)
                    if hitl_call is not None:
                        pending_fc = hitl_call
                        pending_inv_id = event.invocation_id

                if pending_fc is None:
                    break

                fc_args = dict(pending_fc.args or {})
                payload = dict(fc_args.get("payload") or {})
                kind = str(payload.get("kind") or pending_fc.name or "input")
                message = str(fc_args.get("message") or f"Input required ({kind}):")
                hitl_interrupts.append({"id": pending_fc.id, "kind": kind, "message": message})

                user_reply = handler(kind, message, payload)
                current_message = types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            function_response=types.FunctionResponse(
                                id=pending_fc.id,
                                name=pending_fc.name,
                                response={"response": user_reply},
                            )
                        )
                    ],
                )
                resume_invocation_id = pending_inv_id

            final_session = await session_service.get_session(
                app_name=self.app.name,
                user_id=user_id,
                session_id=session.id,
            )
            final_state = dict(final_session.state) if final_session else {}
            if not final_response and final_state.get("final_summary"):
                final_response = str(final_state["final_summary"])

            return WorkflowRunResult(
                status=str(final_state.get("status") or "completed"),
                task_name=str(final_state.get("task_name") or ""),
                complexity=str(final_state.get("complexity") or ""),
                model_name=str(final_state.get("model_name") or ""),
                generated_files=dict(final_state.get("generated_files") or {}),
                is_approved=bool(final_state.get("is_approved", False)),
                cancelled=bool(final_state.get("cancelled", False)),
                permission_denied=bool(final_state.get("permission_denied", False)),
                final_response=final_response,
                session_id=session.id,
                invocation_id=invocation_id,
                events_count=events_count,
                hitl_interrupts=hitl_interrupts,
                state=final_state,
            )
        finally:
            await runner.close()
            if self.enable_telemetry:
                close_local_telemetry()
            release_workflow_runtime(run_id)

    def run(
        self,
        task_description: str,
        **kwargs: Any,
    ) -> WorkflowRunResult:
        """Synchronous convenience entry point for CLI and unittest callers."""
        return asyncio.run(self.run_async(task_description, **kwargs))
