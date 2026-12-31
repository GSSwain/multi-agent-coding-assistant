"""Console & programmatic ADK 2 Runner wrapper with SQLite sessions and HITL loop."""

from __future__ import annotations

import asyncio
import http.client
import os
import socket
import urllib.error
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from google.adk.apps import App, ResumabilityConfig
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.sessions.base_session_service import BaseSessionService
from google.adk.sessions.sqlite_session_service import SqliteSessionService
from google.genai import types

from swainiti import swainiti_config as config
from swainiti.adk_workflow import (
    create_swainiti_workflow,
    get_workflow_checkpoint,
    get_workflow_runtime,
    register_workflow_runtime,
    release_workflow_runtime,
)
from swainiti.agents.refiner import TaskRefinerAgent
from swainiti.rich_compat import Console, Prompt
from swainiti.schemas import TaskRefinementOutput
from swainiti.task_refiner import (
    InterruptDecision,
    TaskTerminatedInterrupt,
    WorkflowCheckpoint,
    build_refinement_coder_nudge,
    build_refinement_planning_context,
    compute_unified_diff,
    format_resume_command,
    should_double_check_with_user,
    summarize_diff_stats,
)
from swainiti.telemetry import close_local_telemetry, configure_local_telemetry

console = Console()

HitlHandler = Callable[[str, str, Dict[str, Any]], str]
InterruptHandler = Callable[[str, Dict[str, Any]], Any]


@dataclass
class WorkflowRunResult:
    """Structured outcome returned by SwainitiAdkRunner."""

    status: str
    task_id: str = ""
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
    refinements: List[Dict[str, Any]] = field(default_factory=list)
    auto_recoveries: List[Dict[str, Any]] = field(default_factory=list)
    state: Dict[str, Any] = field(default_factory=dict)


def default_console_hitl_handler(kind: str, message: str, payload: Dict[str, Any]) -> str:
    """Render an ADK 2 RequestInput prompt in the console using Rich Prompt."""
    from swainiti.stages.common import _get_orch_attr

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
    except KeyboardInterrupt:
        raise
    except EOFError:
        return "/cancel" if kind in ("spec_approval", "plan_approval") else "n"


def _coerce_interrupt_decision(raw: Any) -> InterruptDecision:
    """Normalize a string, dict, or ``InterruptDecision`` returned by an interrupt handler."""
    if isinstance(raw, InterruptDecision):
        return raw
    if isinstance(raw, dict):
        action_raw = str(raw.get("action") or "continue").strip().lower()
        action: Literal["refine", "continue", "stop"] = (
            "refine"
            if action_raw in ("refine", "r", "update", "edit")
            else ("stop" if action_raw in ("stop", "s", "cancel", "abort", "quit") else "continue")
        )
        return InterruptDecision(
            action=action,
            user_instructions=str(raw.get("user_instructions") or ""),
            keep_work=bool(raw.get("keep_work", True)),
            clarification_answers=str(raw.get("clarification_answers") or ""),
            confirmed=bool(raw.get("confirmed", True)),
            edited_plan=raw.get("edited_plan"),
            edited_spec=raw.get("edited_spec"),
        )
    text = str(raw or "continue").strip().lower()
    if text in ("refine", "r", "update", "edit"):
        return InterruptDecision(action="refine")
    if text in ("stop", "s", "cancel", "abort", "quit"):
        return InterruptDecision(action="stop", keep_work=True)
    return InterruptDecision(action="continue")


def default_console_interrupt_handler(event: str, payload: Dict[str, Any]) -> Any:
    """Interactive Rich console handler for task interrupt pause, refinement, and stop prompts."""
    from swainiti.stages.common import _get_orch_attr

    prompt_cls = _get_orch_attr("Prompt", Prompt)
    display = payload.get("display")

    if event == "menu":
        cp: WorkflowCheckpoint = payload["checkpoint"]
        plan_path = payload.get("plan_path")
        spec_path = payload.get("spec_path")
        if display is not None and hasattr(display, "show_task_interrupted"):
            display.show_task_interrupted(
                task_id=cp.task_id,
                task_name=cp.task_name,
                task_description=cp.task_description,
                stage=cp.stage,
                plan_path=plan_path,
                spec_path=spec_path,
                staged_count=len(cp.generated_files),
            )
        choice = (
            str(
                prompt_cls.ask(
                    "\n[bold yellow]Execution paused. Choose action[/bold yellow]",
                    choices=["refine", "continue", "stop"],
                    default="refine",
                )
            )
            .strip()
            .lower()
        )

        if choice == "continue":
            return InterruptDecision(action="continue")

        if choice == "stop":
            keep_ans = (
                str(
                    prompt_cls.ask(
                        "[bold yellow]Will this work be required in the future? (y/n)[/bold yellow]",
                        choices=["y", "n"],
                        default="y",
                    )
                )
                .strip()
                .lower()
            )
            return InterruptDecision(action="stop", keep_work=(keep_ans == "y"))

        # choice == "refine"
        editable_paths = [p for p in (plan_path, spec_path) if p]
        if editable_paths:
            console.print(
                "[bold cyan]You can edit the artifact file(s) now:[/bold cyan]\n"
                + "\n".join(f" - [green]{p}[/green]" for p in editable_paths)
            )
        instructions = str(
            prompt_cls.ask(
                "[bold yellow]Edit plan/spec on disk if needed and/or enter refinement instructions "
                "(press Enter when ready)[/bold yellow]",
                default="",
            )
        ).strip()
        return InterruptDecision(action="refine", user_instructions=instructions)

    if event == "confirm_refinement":
        analysis: TaskRefinementOutput = payload["analysis"]
        plan_diff = str(payload.get("plan_diff") or "")
        spec_diff = str(payload.get("spec_diff") or "")
        needs_double_check = bool(payload.get("needs_double_check", True))

        if display is not None and hasattr(display, "show_refinement_analysis"):
            display.show_refinement_analysis(
                analysis,
                plan_diff_stats=summarize_diff_stats(plan_diff),
                spec_diff_stats=summarize_diff_stats(spec_diff),
            )
        if not needs_double_check:
            return "y"

        return str(
            prompt_cls.ask(
                "[bold yellow]Confirm applying this refinement? "
                "(y = proceed, n = back to menu, or type clarification/correction)[/bold yellow]",
                default="y",
            )
        ).strip()

    return "y"


def _read_disk_artifact(orch: Any, rel_path: Optional[str], fallback: str = "") -> str:
    if not rel_path:
        return fallback
    abs_path = os.path.join(orch.repo_path, rel_path)
    if not os.path.exists(abs_path):
        return fallback
    content = orch.workspace.read_file(rel_path)
    if isinstance(content, str) and not content.startswith("Error"):
        return content
    return fallback


def _ensure_checkpoint_identity(
    orch: Any, cp: WorkflowCheckpoint, task_description: str, model_override: Optional[str]
) -> None:
    if not cp.task_description:
        cp.task_description = task_description
    if not cp.task_name:
        cp.task_name = orch.workspace.generate_task_slug(cp.task_description or task_description)
    if cp.model_override is None and model_override is not None:
        cp.model_override = model_override


def _persist_paused_checkpoint(
    orch: Any,
    cp: WorkflowCheckpoint,
    *,
    reason: str = "Task paused",
) -> Optional[str]:
    """Flush staged WIP, persist paused status to TaskStore, and display resume command."""
    if cp.generated_files and cp.task_name and not config.SANDBOX_READ_ONLY:
        orch.workspace.flush_to_staging(cp.task_name, cp.generated_files)

    task_store = getattr(orch, "task_store", None)
    task_id = cp.task_id
    if task_store is not None:
        if task_id:
            task_store.update_task(
                task_id,
                status="paused",
                stage=cp.stage or "paused",
                task_name=cp.task_name,
                task_description=cp.task_description,
                complexity=cp.complexity or None,
                model_override=cp.model_override,
                plan_file=cp.plan_file,
                spec_file=cp.spec_file,
                generated_files=list(cp.generated_files.keys()),
            )
        else:
            created = task_store.create_task(
                task_description=cp.task_description,
                task_name=cp.task_name,
                complexity=cp.complexity or None,
                model_override=cp.model_override,
            )
            task_id = str(created.get("task_id") or "")
            cp.task_id = task_id
            task_store.update_task(
                task_id,
                status="paused",
                stage=cp.stage or "paused",
                plan_file=cp.plan_file,
                spec_file=cp.spec_file,
                generated_files=list(cp.generated_files.keys()),
            )

    if cp.task_name and not config.SANDBOX_READ_ONLY:
        try:
            orch.workspace.record_task_progress(
                cp.task_name,
                "paused",
                {
                    "status": "PAUSED",
                    "interrupted_stage": cp.stage,
                    "files": list(cp.generated_files.keys()),
                    "task_id": task_id,
                },
                task_description=cp.task_description,
            )
        except OSError:
            pass

    resume_cmd = format_resume_command(str(task_id or ""), orch.repo_path)
    if hasattr(orch.display, "show_resume_hint"):
        orch.display.show_resume_hint(resume_cmd, task_id=task_id, reason=reason)
    else:
        console.print(f"[bold yellow]{reason}. Resume with:[/bold yellow] {resume_cmd}")
    return task_id


def _cleanup_stopped_checkpoint(orch: Any, cp: WorkflowCheckpoint) -> Optional[str]:
    """Delete all WIP artifacts under .swainiti/<task> and remove the TaskStore entry."""
    removed_path: Optional[str] = None
    if cp.task_name and not config.SANDBOX_READ_ONLY:
        _, removed_path = orch.workspace.cleanup_task(cp.task_name, staging_only=False)
    task_store = getattr(orch, "task_store", None)
    if task_store is not None and cp.task_id:
        task_store.delete_task(cp.task_id)
    if hasattr(orch.display, "show_wip_cleaned"):
        orch.display.show_wip_cleaned(cp.task_name or "task", removed_path=removed_path)
    return removed_path


def _build_resume_state_from_checkpoint(cp: WorkflowCheckpoint) -> Dict[str, Any]:
    """Construct workflow initial state to resume cleanly from a paused checkpoint."""
    record: Dict[str, Any] = dict(cp.task_record or {})
    record.update(
        {
            "task_id": cp.task_id,
            "task_name": cp.task_name,
            "task_description": cp.task_description,
            "complexity": cp.complexity or record.get("complexity"),
            "model_override": cp.model_override,
            "stage": cp.stage,
            "status": "in_progress",
            "plan_file": cp.plan_file or record.get("plan_file"),
            "spec_file": cp.spec_file or record.get("spec_file"),
            "generated_files": list(cp.generated_files.keys()),
        }
    )
    extra: Dict[str, Any] = {
        "task_id": cp.task_id,
        "task_name": cp.task_name,
        "task_description": cp.task_description,
        "task_record": record,
        "is_resume": bool(cp.complexity or cp.plan or cp.spec or cp.generated_files),
        "plan": cp.plan,
        "plan_file": cp.plan_file,
        "spec": cp.spec,
        "spec_file": cp.spec_file,
        "repo_files": list(cp.repo_files),
        "repo_files_content": dict(cp.repo_files_content),
        "generated_files": dict(cp.generated_files),
        "deleted_files": list(cp.deleted_files),
        "file_blocks": dict(cp.file_blocks),
        "subtask_executions": list(cp.subtask_executions),
    }
    if cp.complexity:
        extra["complexity"] = cp.complexity
    if cp.task_context_dict:
        extra["task_context"] = dict(cp.task_context_dict)
    if cp.generated_files:
        if cp.stage in ("qa_verification", "qa_failed"):
            extra["skip_to_stage"] = "qa"
        elif cp.stage in ("qa_passed", "staged", "reviewed"):
            extra["skip_to_stage"] = "review"
    return extra


def _apply_refinement_and_build_state(
    orch: Any,
    refiner: TaskRefinerAgent,
    cp: WorkflowCheckpoint,
    analysis: TaskRefinementOutput,
    *,
    baseline_plan: str,
    updated_plan: str,
    plan_diff: str,
    baseline_spec: str,
    updated_spec: str,
    spec_diff: str,
    user_instructions: str,
    plan_rel: Optional[str],
    spec_rel: Optional[str],
) -> Tuple[str, Dict[str, Any]]:
    """Apply understood refinement delta to artifacts/staging and build next workflow state."""
    updated_task = (analysis.updated_task_description or cp.task_description).strip()
    cp.task_description = updated_task

    restart_from = analysis.restart_from
    if analysis.change_scope == "MAJOR_REWRITE":
        restart_from = "plan"
    if restart_from == "spec" and cp.complexity == "SIMPLE":
        restart_from = "coder"

    effective_plan = updated_plan or baseline_plan
    effective_spec = updated_spec or baseline_spec

    # Keep plan.md and spec.md aligned with the understood delta and intent
    if (
        effective_plan
        and not plan_diff.strip()
        and restart_from != "plan"
        and (user_instructions.strip() or spec_diff.strip())
    ):
        effective_plan = refiner.apply_artifact_update(
            "plan",
            effective_plan,
            analysis,
            user_instructions=user_instructions,
            spec_diff=spec_diff,
            other_artifact=effective_spec,
        )
        if plan_rel and not config.SANDBOX_READ_ONLY:
            orch.workspace.write_file(plan_rel, effective_plan)

    if (
        effective_spec
        and not spec_diff.strip()
        and cp.complexity != "SIMPLE"
        and restart_from in ("coder", "qa", "review")
        and (user_instructions.strip() or plan_diff.strip())
    ):
        effective_spec = refiner.apply_artifact_update(
            "spec",
            effective_spec,
            analysis,
            user_instructions=user_instructions,
            plan_diff=plan_diff,
            other_artifact=effective_plan,
        )
        if spec_rel and not config.SANDBOX_READ_ONLY:
            orch.workspace.write_file(spec_rel, effective_spec)

    if cp.complexity == "SIMPLE" and effective_plan:
        effective_spec = effective_plan

    cp.plan = effective_plan
    cp.spec = effective_spec

    # Reconcile staged files with obsolete/rewrite impact
    if analysis.change_scope == "MAJOR_REWRITE":
        cp.generated_files = {}
        cp.file_blocks = {}
        cp.deleted_files = []
        cp.subtask_executions = []
        if cp.task_name and not config.SANDBOX_READ_ONLY:
            orch.workspace.cleanup_task(cp.task_name, staging_only=True)
    elif analysis.obsolete_files:
        norm_obsolete = [
            orch.workspace.normalize_relative_path(fp)
            for fp in analysis.obsolete_files
            if str(fp).strip()
        ]
        for fp in norm_obsolete:
            cp.generated_files.pop(fp, None)
            cp.file_blocks.pop(fp, None)
            abs_repo_file = os.path.join(orch.repo_path, fp)
            if (
                os.path.isfile(abs_repo_file)
                and orch.workspace.is_path_deletable(fp)
                and fp not in cp.deleted_files
            ):
                cp.deleted_files.append(fp)
        if cp.task_name and not config.SANDBOX_READ_ONLY:
            orch.workspace.remove_from_staging(cp.task_name, norm_obsolete)

    # Record refinement metadata in TaskContext & workspace progress
    if isinstance(cp.task_context_dict, dict):
        cp.task_context_dict["task"] = updated_task
        cp.task_context_dict["plan"] = effective_plan or cp.task_context_dict.get("plan")
        cp.task_context_dict["spec"] = effective_spec or cp.task_context_dict.get("spec")
    if cp.task_name and not config.SANDBOX_READ_ONLY:
        try:
            orch.workspace.record_task_progress(
                cp.task_name,
                "refinement",
                {
                    "status": "REFINED",
                    "change_summary": analysis.change_summary,
                    "inferred_intent": analysis.inferred_intent,
                    "change_scope": analysis.change_scope,
                    "restart_from": restart_from,
                    "affected_files": list(analysis.affected_files),
                    "obsolete_files": list(analysis.obsolete_files),
                },
                task_description=updated_task,
            )
        except OSError:
            pass

    task_store = getattr(orch, "task_store", None)
    if task_store is not None and cp.task_id:
        task_store.update_task(
            cp.task_id,
            task_description=updated_task,
            status="in_progress",
            stage=f"refined_{restart_from}",
            plan_file=plan_rel or cp.plan_file,
            spec_file=spec_rel or cp.spec_file,
            generated_files=list(cp.generated_files.keys()),
        )

    extra = _build_resume_state_from_checkpoint(cp)
    # Reset stage routing and attempt counters so verification/QA/review re-run cleanly
    extra["skip_to_stage"] = ""
    extra["force_replan"] = False
    extra["force_respec"] = False
    extra["refinement_planning_context"] = ""
    extra["nudge_prompt"] = None
    extra["refinement_nudge"] = False
    extra["verify_attempt"] = 0
    extra["qa_attempt"] = 0
    extra["qa_best_score"] = None
    extra["qa_best_files"] = None
    extra["qa_best_diagnosis"] = None
    extra["qa_best_output"] = ""
    extra["qa_attempt_history"] = []
    extra["qa_stagnant_coder_attempts"] = 0
    extra["qa_last_coder_failure_sig"] = ""
    extra["qa_failed"] = False
    extra["review_attempt"] = 0
    extra["cancelled"] = False

    planning_ctx = build_refinement_planning_context(
        analysis,
        plan_diff=plan_diff,
        spec_diff=spec_diff,
        user_instructions=user_instructions,
    )
    coder_nudge = build_refinement_coder_nudge(
        analysis,
        plan_diff=plan_diff,
        spec_diff=spec_diff,
        user_instructions=user_instructions,
    )

    if restart_from == "plan":
        extra["force_replan"] = True
        extra["force_respec"] = cp.complexity != "SIMPLE"
        extra["refinement_planning_context"] = planning_ctx
        if cp.generated_files:
            extra["nudge_prompt"] = coder_nudge
            extra["refinement_nudge"] = True
    elif restart_from == "spec":
        extra["force_respec"] = True
        extra["refinement_planning_context"] = planning_ctx
        if cp.generated_files:
            extra["nudge_prompt"] = coder_nudge
            extra["refinement_nudge"] = True
    elif restart_from == "coder":
        if cp.generated_files:
            extra["nudge_prompt"] = coder_nudge
            extra["refinement_nudge"] = True
    elif restart_from == "qa":
        if cp.generated_files:
            extra["skip_to_stage"] = "qa"
            extra["qa_feedback"] = coder_nudge
        else:
            restart_from = "coder"
    elif restart_from == "review":
        if cp.generated_files:
            extra["skip_to_stage"] = "review"
        else:
            restart_from = "coder"

    return updated_task, extra


def build_swainiti_app(name: str = "swainiti") -> App:
    """Construct the canonical resumable ADK 2 App wrapping Swainiti's graph workflow."""
    return App(
        name=name,
        root_agent=create_swainiti_workflow(),
        resumability_config=ResumabilityConfig(is_resumable=True),
    )


def create_session_service(
    repo_path: str,
    use_in_memory: bool = False,
) -> BaseSessionService:
    """Create a local SQLite session store under .swainiti/ (or InMemory in read-only/test mode)."""
    if use_in_memory or config.SANDBOX_READ_ONLY:
        return InMemorySessionService()
    db_path = os.path.join(os.path.abspath(repo_path), ".swainiti", "adk_sessions.db")
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    return SqliteSessionService(db_path=db_path)


_TRANSIENT_EXC_TYPES = (
    TimeoutError,
    socket.timeout,
    ConnectionResetError,
    ConnectionAbortedError,
    BrokenPipeError,
    http.client.RemoteDisconnected,
    http.client.IncompleteRead,
)

_NON_TRANSIENT_MARKERS = (
    "invalid api key",
    "api key not valid",
    "authentication failed",
    "unauthorized",
    "forbidden",
    "permission denied",
    "model not found",
    "not found",
    "invalid model",
    "bad request",
)

_TRANSIENT_MARKERS = (
    "ollama http request timed out",
    "read timed out",
    "timed out",
    "request timeout",
    "connection reset",
    "remote end closed connection",
    "incomplete read",
    "http error 429",
    "http error 500",
    "http error 502",
    "http error 503",
    "http error 504",
    "service unavailable",
    "too many requests",
    "rate limit",
    "temporarily unavailable",
)


def is_transient_llm_error(exc: BaseException) -> bool:
    """Return True when ``exc`` (or its cause chain) is a transient LLM timeout/transport error."""
    chain: List[BaseException] = []
    seen: set[int] = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen and len(chain) < 12:
        seen.add(id(cur))
        chain.append(cur)
        cur = cur.__cause__ or cur.__context__

    # Fail fast on permanent auth, permission, config, or 4xx client errors (except 408/429)
    for err in chain:
        if isinstance(err, PermissionError):
            return False
        if isinstance(err, urllib.error.HTTPError):
            code = int(getattr(err, "code", 0) or 0)
            if 400 <= code < 500 and code not in (408, 429):
                return False
        msg_l = str(err).lower()
        if any(marker in msg_l for marker in _NON_TRANSIENT_MARKERS):
            return False

    for err in chain:
        if isinstance(err, _TRANSIENT_EXC_TYPES):
            return True
        if isinstance(err, urllib.error.HTTPError):
            code = int(getattr(err, "code", 0) or 0)
            if code in (408, 429) or 500 <= code < 600:
                return True
        if isinstance(err, urllib.error.URLError):
            reason = getattr(err, "reason", None)
            if isinstance(reason, _TRANSIENT_EXC_TYPES):
                return True
        msg_l = str(err).lower()
        if any(marker in msg_l for marker in _TRANSIENT_MARKERS):
            return True

    return False


def _apply_timeout_bump(base_timeout: float, base_explicit: Optional[float], attempt: int) -> float:
    """Progressively increase Ollama timeout for an auto-recovery attempt."""
    step = max(0.0, float(getattr(config, "AUTO_RESUME_TIMEOUT_STEP_SECONDS", 60.0)))
    baseline = max(float(base_timeout or 0.0), float(base_explicit or 0.0))
    bumped = baseline + step * max(1, attempt)
    config.OLLAMA_TIMEOUT_SECONDS = bumped
    config.OLLAMA_TIMEOUT_EXPLICIT = bumped
    return bumped


def _record_auto_recovery_event(
    orch: Any,
    cp: Optional[WorkflowCheckpoint],
    *,
    attempt: int,
    max_retries: int,
    error_msg: str,
    backoff_seconds: float,
    timeout_seconds: float,
) -> Dict[str, Any]:
    """Persist and display a transient-error auto-recovery checkpoint event."""
    stage = (cp.stage if cp is not None and cp.stage else "start").strip()
    event: Dict[str, Any] = {
        "attempt": attempt,
        "max_retries": max_retries,
        "stage": stage,
        "error": error_msg[:400],
        "backoff_seconds": round(backoff_seconds, 2),
        "timeout_seconds": round(timeout_seconds, 1),
    }
    if cp is not None and isinstance(cp.task_context_dict, dict):
        history = cp.task_context_dict.get("auto_recoveries")
        if not isinstance(history, list):
            history = []
        history.append(dict(event))
        cp.task_context_dict["auto_recoveries"] = history

    if cp is not None and cp.task_name and not config.SANDBOX_READ_ONLY:
        if cp.generated_files:
            orch.workspace.flush_to_staging(cp.task_name, cp.generated_files)
        try:
            orch.workspace.record_task_progress(
                cp.task_name,
                "auto_recovery",
                {
                    "status": "AUTO_RECOVERING",
                    **event,
                    "files": list(cp.generated_files.keys()),
                },
                task_description=cp.task_description,
            )
        except OSError:
            pass

    console.print(
        f"[bold yellow]Transient LLM error at stage '{stage}': {error_msg[:180]}\n"
        f"Auto-recovering from checkpoint (retry {attempt}/{max_retries}, "
        f"backoff={backoff_seconds:.1f}s, ollama_timeout={timeout_seconds:.0f}s)...[/bold yellow]"
    )
    return event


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


class SwainitiAdkRunner:
    """Executes Swainiti's ADK 2 Workflow via Runner with console/programmatic HITL resumption."""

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
        self.app = app or build_swainiti_app()
        self.use_in_memory_sessions = use_in_memory_sessions
        self.enable_telemetry = enable_telemetry
        self.planning_stage = planning_stage
        self.coding_stage = coding_stage
        self.qa_stage = qa_stage
        self.review_stage = review_stage
        self._last_checkpoint: Optional[WorkflowCheckpoint] = None
        self._last_client: Any = None

    def _handle_task_interrupt(
        self,
        cp: WorkflowCheckpoint,
        active_client: Any,
        *,
        task_description: str,
        model_override: Optional[str],
        interactive: bool,
        interrupt_handler: Optional[InterruptHandler],
        events_count: int,
        hitl_interrupts: List[Dict[str, Any]],
        refinements: List[Dict[str, Any]],
        session_id: str,
        invocation_id: str,
    ) -> Tuple[Optional[str], Optional[Dict[str, Any]], Optional[WorkflowRunResult]]:
        """Handle a mid-task interrupt: pause, refine (delta + intent + confirm), continue, or stop."""
        _ensure_checkpoint_identity(self.orch, cp, task_description, model_override)

        plan_rel = cp.plan_file or (
            os.path.join(".swainiti", cp.task_name, "plan.md") if cp.task_name else None
        )
        spec_rel = cp.spec_file or (
            os.path.join(".swainiti", cp.task_name, "spec.md") if cp.task_name else None
        )
        abs_plan = os.path.join(self.orch.repo_path, plan_rel) if plan_rel else None
        abs_spec = os.path.join(self.orch.repo_path, spec_rel) if spec_rel else None
        plan_exists = bool(abs_plan and os.path.exists(abs_plan))
        spec_exists = bool(abs_spec and os.path.exists(abs_spec))

        baseline_plan = cp.plan or (_read_disk_artifact(self.orch, plan_rel) if plan_exists else "")
        baseline_spec = cp.spec or (_read_disk_artifact(self.orch, spec_rel) if spec_exists else "")

        if cp.generated_files and cp.task_name and not config.SANDBOX_READ_ONLY:
            self.orch.workspace.flush_to_staging(cp.task_name, cp.generated_files)

        def _make_stopped_result(
            status: str, summary: str, task_id: Optional[str]
        ) -> WorkflowRunResult:
            return WorkflowRunResult(
                status=status,
                task_id=str(task_id or ""),
                task_name=cp.task_name,
                complexity=cp.complexity,
                model_name=cp.model_name,
                generated_files=dict(cp.generated_files),
                is_approved=False,
                cancelled=True,
                permission_denied=False,
                final_response=summary,
                session_id=session_id,
                invocation_id=invocation_id,
                events_count=events_count,
                hitl_interrupts=hitl_interrupts,
                refinements=refinements,
                state={"status": status, "task_id": task_id, "task_name": cp.task_name},
            )

        if not interactive and interrupt_handler is None:
            saved_id = _persist_paused_checkpoint(
                self.orch, cp, reason="Task interrupted (non-interactive)"
            )
            return (
                None,
                None,
                _make_stopped_result("paused", "Task interrupted and paused.", saved_id),
            )

        handler = interrupt_handler or default_console_interrupt_handler

        while True:
            try:
                raw_decision = handler(
                    "menu",
                    {
                        "checkpoint": cp,
                        "plan_path": plan_rel if plan_exists else None,
                        "spec_path": spec_rel if spec_exists else None,
                        "staged_files": sorted(cp.generated_files.keys()),
                        "display": self.orch.display,
                    },
                )
            except (KeyboardInterrupt, EOFError):
                saved_id = _persist_paused_checkpoint(
                    self.orch, cp, reason="Task terminated during pause menu"
                )
                return (
                    None,
                    None,
                    _make_stopped_result("paused", "Task terminated; progress saved.", saved_id),
                )

            decision = _coerce_interrupt_decision(raw_decision)

            if decision.action == "continue":
                return cp.task_description, _build_resume_state_from_checkpoint(cp), None

            if decision.action == "stop":
                if decision.keep_work:
                    saved_id = _persist_paused_checkpoint(
                        self.orch, cp, reason="Task stopped — work saved for future resume"
                    )
                    return (
                        None,
                        None,
                        _make_stopped_result(
                            "paused", "Task stopped and saved for future resume.", saved_id
                        ),
                    )
                _cleanup_stopped_checkpoint(self.orch, cp)
                return (
                    None,
                    None,
                    _make_stopped_result(
                        "stopped_cleaned",
                        f"Task '{cp.task_name}' stopped and WIP cleaned up.",
                        None,
                    ),
                )

            # decision.action == "refine"
            if decision.edited_plan is not None and plan_rel and not config.SANDBOX_READ_ONLY:
                self.orch.workspace.write_file(plan_rel, decision.edited_plan)
            if decision.edited_spec is not None and spec_rel and not config.SANDBOX_READ_ONLY:
                self.orch.workspace.write_file(spec_rel, decision.edited_spec)

            updated_plan = (
                decision.edited_plan
                if decision.edited_plan is not None
                else _read_disk_artifact(self.orch, plan_rel, baseline_plan)
            )
            updated_spec = (
                decision.edited_spec
                if decision.edited_spec is not None
                else _read_disk_artifact(self.orch, spec_rel, baseline_spec)
            )
            plan_diff = compute_unified_diff(baseline_plan, updated_plan, "plan.md")
            spec_diff = compute_unified_diff(baseline_spec, updated_spec, "spec.md")
            user_instructions = decision.user_instructions.strip()

            if not plan_diff and not spec_diff and not user_instructions:
                console.print(
                    "[bold yellow]No changes detected in plan.md, spec.md, or instructions.[/bold yellow]"
                )
                if interrupt_handler is not None:
                    return cp.task_description, _build_resume_state_from_checkpoint(cp), None
                continue

            refiner = TaskRefinerAgent(
                active_client,
                repo_path=self.orch.repo_path,
                allowed_directory=self.orch.allowed_directory,
            )
            completed_subtasks = [
                f"{st.get('id', '?')}: {st.get('title', '')}"
                for st in cp.subtask_executions
                if isinstance(st, dict) and st.get("status") == "completed"
            ]
            clarification_answers = decision.clarification_answers.strip()

            analysis: Optional[TaskRefinementOutput] = None
            confirmed = False
            for _round in range(3):
                analysis = refiner.analyze_delta(
                    original_task=cp.task_description,
                    current_stage=cp.stage,
                    baseline_plan=baseline_plan,
                    updated_plan=updated_plan,
                    plan_diff=plan_diff,
                    baseline_spec=baseline_spec,
                    updated_spec=updated_spec,
                    spec_diff=spec_diff,
                    user_instructions=user_instructions,
                    staged_files=sorted(cp.generated_files.keys()),
                    completed_subtasks=completed_subtasks,
                    clarification_answers=clarification_answers,
                )
                needs_double_check = should_double_check_with_user(
                    analysis,
                    plan_changed=bool(plan_diff),
                    spec_changed=bool(spec_diff),
                    staged_files=sorted(cp.generated_files.keys()),
                )
                try:
                    confirm_reply = str(
                        handler(
                            "confirm_refinement",
                            {
                                "analysis": analysis,
                                "plan_diff": plan_diff,
                                "spec_diff": spec_diff,
                                "needs_double_check": needs_double_check,
                                "display": self.orch.display,
                            },
                        )
                        or "y"
                    ).strip()
                except (KeyboardInterrupt, EOFError):
                    saved_id = _persist_paused_checkpoint(
                        self.orch, cp, reason="Task terminated during refinement confirmation"
                    )
                    return (
                        None,
                        None,
                        _make_stopped_result(
                            "paused", "Task terminated; progress saved.", saved_id
                        ),
                    )

                reply_low = confirm_reply.lower()
                if reply_low in ("", "y", "yes", "ok", "confirm", "proceed"):
                    confirmed = True
                    break
                if reply_low in ("n", "no", "cancel", "back"):
                    confirmed = False
                    break
                # User typed clarification or correction — refine analysis with their answer
                clarification_answers = (
                    f"{clarification_answers}\n{confirm_reply}".strip()
                    if clarification_answers
                    else confirm_reply
                )
            else:
                confirmed = True

            if not confirmed or analysis is None:
                if interrupt_handler is not None:
                    saved_id = _persist_paused_checkpoint(
                        self.orch, cp, reason="Refinement cancelled by user"
                    )
                    return (
                        None,
                        None,
                        _make_stopped_result(
                            "paused", "Refinement cancelled; task paused.", saved_id
                        ),
                    )
                continue

            refinements.append(
                {
                    "change_summary": analysis.change_summary,
                    "inferred_intent": analysis.inferred_intent,
                    "change_scope": analysis.change_scope,
                    "restart_from": analysis.restart_from,
                    "confidence": analysis.confidence,
                    "plan_diff": plan_diff,
                    "spec_diff": spec_diff,
                    "user_instructions": user_instructions,
                    "clarification_answers": clarification_answers,
                }
            )
            effective_instructions = (
                f"{user_instructions}\nClarifications: {clarification_answers}".strip()
                if clarification_answers
                else user_instructions
            )
            next_task, next_extra = _apply_refinement_and_build_state(
                self.orch,
                refiner,
                cp,
                analysis,
                baseline_plan=baseline_plan,
                updated_plan=updated_plan,
                plan_diff=plan_diff,
                baseline_spec=baseline_spec,
                updated_spec=updated_spec,
                spec_diff=spec_diff,
                user_instructions=effective_instructions,
                plan_rel=plan_rel,
                spec_rel=spec_rel,
            )
            display = getattr(self.orch, "display", None)
            if display is not None and hasattr(display, "show_progress_event"):
                display.show_progress_event(
                    "plan_change",
                    "Refinement Applied",
                    str(getattr(analysis, "change_summary", "") or "Plan/spec refined"),
                    impact=f"Restarting from '{getattr(analysis, 'restart_from', 'coder')}'.",
                )
            return next_task, next_extra, None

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
        interrupt_handler: Optional[InterruptHandler] = None,
        user_id: str = "swainiti_cli",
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

        active_task = task_description
        current_state: Dict[str, Any] = {
            "swainiti_run_id": run_id,
            "repo_path": self.orch.repo_path,
            "allowed_directory": self.orch.allowed_directory,
            "task_description": active_task,
            "model_override": model_override,
            "is_resume": is_resume,
            "task_record": task_record,
            "skip_permission_gate": skip_permission_gate,
            "interactive": interactive,
            "auto_approve_spec": auto_approve_spec,
        }
        if extra_state:
            current_state.update(extra_state)

        events_count = 0
        hitl_interrupts: List[Dict[str, Any]] = []
        refinements: List[Dict[str, Any]] = []
        auto_recoveries: List[Dict[str, Any]] = []
        auto_recovery_attempts = 0
        orig_ollama_timeout = config.OLLAMA_TIMEOUT_SECONDS
        orig_ollama_explicit = config.OLLAMA_TIMEOUT_EXPLICIT
        final_response = ""
        invocation_id = ""
        last_session_id = ""

        try:
            while True:
                session = await session_service.create_session(
                    app_name=self.app.name,
                    user_id=user_id,
                    state=dict(current_state),
                )
                last_session_id = session.id
                current_message = types.Content(role="user", parts=[types.Part(text=active_task)])
                resume_invocation_id: Optional[str] = None

                try:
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
                        hitl_interrupts.append(
                            {"id": pending_fc.id, "kind": kind, "message": message}
                        )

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
                except TaskTerminatedInterrupt:
                    cp = get_workflow_checkpoint(run_id) or WorkflowCheckpoint(
                        task_description=active_task,
                        model_override=model_override,
                    )
                    _ensure_checkpoint_identity(self.orch, cp, active_task, model_override)
                    saved_id = _persist_paused_checkpoint(self.orch, cp, reason="Task terminated")
                    return WorkflowRunResult(
                        status="terminated",
                        task_id=str(saved_id or ""),
                        task_name=cp.task_name,
                        complexity=cp.complexity,
                        model_name=cp.model_name,
                        generated_files=dict(cp.generated_files),
                        is_approved=False,
                        cancelled=True,
                        permission_denied=False,
                        final_response="Task terminated; progress saved.",
                        session_id=last_session_id,
                        invocation_id=invocation_id,
                        events_count=events_count,
                        hitl_interrupts=hitl_interrupts,
                        refinements=refinements,
                        state={
                            "status": "terminated",
                            "task_id": saved_id,
                            "task_name": cp.task_name,
                        },
                    )
                except KeyboardInterrupt:
                    rt = get_workflow_runtime(run_id)
                    cp = get_workflow_checkpoint(run_id) or WorkflowCheckpoint(
                        task_description=active_task,
                        model_override=model_override,
                    )
                    next_task, next_extra, early_result = self._handle_task_interrupt(
                        cp,
                        rt.client if rt is not None else None,
                        task_description=active_task,
                        model_override=model_override,
                        interactive=interactive,
                        interrupt_handler=interrupt_handler,
                        events_count=events_count,
                        hitl_interrupts=hitl_interrupts,
                        refinements=refinements,
                        session_id=last_session_id,
                        invocation_id=invocation_id,
                    )
                    if early_result is not None:
                        return early_result
                    active_task = next_task or active_task
                    current_state.update(next_extra or {})
                    current_state["swainiti_run_id"] = run_id
                    current_state["task_description"] = active_task
                    continue
                except Exception as exc:
                    cp_err = get_workflow_checkpoint(run_id)
                    max_retries = max(0, int(getattr(config, "AUTO_RESUME_MAX_RETRIES", 2)))
                    if is_transient_llm_error(exc) and auto_recovery_attempts < max_retries:
                        auto_recovery_attempts += 1
                        backoff_s = (
                            max(0.0, float(getattr(config, "AUTO_RESUME_BACKOFF_SECONDS", 3.0)))
                            * auto_recovery_attempts
                        )
                        bumped_timeout = _apply_timeout_bump(
                            orig_ollama_timeout, orig_ollama_explicit, auto_recovery_attempts
                        )
                        if cp_err is not None and (
                            cp_err.task_id
                            or cp_err.task_name
                            or cp_err.complexity
                            or cp_err.plan
                            or cp_err.spec
                            or cp_err.generated_files
                        ):
                            _ensure_checkpoint_identity(
                                self.orch, cp_err, active_task, model_override
                            )
                        rec_event = _record_auto_recovery_event(
                            self.orch,
                            cp_err,
                            attempt=auto_recovery_attempts,
                            max_retries=max_retries,
                            error_msg=str(exc),
                            backoff_seconds=backoff_s,
                            timeout_seconds=bumped_timeout,
                        )
                        auto_recoveries.append(rec_event)
                        display = getattr(self.orch, "display", None)
                        if display is not None and hasattr(display, "show_progress_event"):
                            display.show_progress_event(
                                "retry",
                                "Transient Model Timeout Recovery",
                                str(exc)[:200],
                                impact=(
                                    f"Retrying with backoff {backoff_s:.1f}s "
                                    f"(timeout bumped to {bumped_timeout:.0f}s)."
                                ),
                                attempt=auto_recovery_attempts,
                                max_attempts=max_retries,
                            )
                        if backoff_s > 0:
                            await asyncio.sleep(backoff_s)
                        if cp_err is not None and (
                            cp_err.complexity
                            or cp_err.plan
                            or cp_err.spec
                            or cp_err.generated_files
                        ):
                            next_extra = _build_resume_state_from_checkpoint(cp_err)
                            current_state.update(next_extra)
                            current_state["swainiti_run_id"] = run_id
                            current_state["task_description"] = active_task
                        continue

                    if cp_err is not None and (cp_err.task_id or cp_err.task_name):
                        _ensure_checkpoint_identity(self.orch, cp_err, active_task, model_override)
                        reason = (
                            f"Transient LLM failure persisted after {auto_recovery_attempts} "
                            f"auto-recovery attempt(s)"
                            if auto_recovery_attempts > 0
                            else "Task aborted due to an error"
                        )
                        _persist_paused_checkpoint(self.orch, cp_err, reason=reason)
                    raise

                break

            final_session = await session_service.get_session(
                app_name=self.app.name,
                user_id=user_id,
                session_id=last_session_id,
            )
            final_state = dict(final_session.state) if final_session else {}
            if not final_response and final_state.get("final_summary"):
                final_response = str(final_state["final_summary"])

            return WorkflowRunResult(
                status=str(final_state.get("status") or "completed"),
                task_id=str(final_state.get("task_id") or ""),
                task_name=str(final_state.get("task_name") or ""),
                complexity=str(final_state.get("complexity") or ""),
                model_name=str(final_state.get("model_name") or ""),
                generated_files=dict(final_state.get("generated_files") or {}),
                is_approved=bool(final_state.get("is_approved", False)),
                cancelled=bool(final_state.get("cancelled", False)),
                permission_denied=bool(final_state.get("permission_denied", False)),
                final_response=final_response,
                session_id=last_session_id,
                invocation_id=invocation_id,
                events_count=events_count,
                hitl_interrupts=hitl_interrupts,
                refinements=refinements,
                auto_recoveries=auto_recoveries,
                state=final_state,
            )
        finally:
            config.OLLAMA_TIMEOUT_SECONDS = orig_ollama_timeout
            config.OLLAMA_TIMEOUT_EXPLICIT = orig_ollama_explicit
            rt_final = get_workflow_runtime(run_id)
            if rt_final is not None:
                self._last_checkpoint = rt_final.checkpoint
                self._last_client = rt_final.client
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
        self._last_checkpoint = None
        self._last_client = None
        active_task = task_description
        call_kwargs = dict(kwargs)
        refinements: List[Dict[str, Any]] = []

        while True:
            try:
                result = asyncio.run(self.run_async(active_task, **call_kwargs))
                if refinements:
                    result.refinements = refinements + list(result.refinements)
                return result
            except TaskTerminatedInterrupt:
                cp = self._last_checkpoint or WorkflowCheckpoint(
                    task_description=active_task,
                    model_override=call_kwargs.get("model_override"),
                )
                _ensure_checkpoint_identity(
                    self.orch, cp, active_task, call_kwargs.get("model_override")
                )
                saved_id = _persist_paused_checkpoint(self.orch, cp, reason="Task terminated")
                return WorkflowRunResult(
                    status="terminated",
                    task_id=str(saved_id or ""),
                    task_name=cp.task_name,
                    complexity=cp.complexity,
                    model_name=cp.model_name,
                    generated_files=dict(cp.generated_files),
                    is_approved=False,
                    cancelled=True,
                    permission_denied=False,
                    final_response="Task terminated; progress saved.",
                    refinements=refinements,
                    state={
                        "status": "terminated",
                        "task_id": saved_id,
                        "task_name": cp.task_name,
                    },
                )
            except KeyboardInterrupt:
                cp = self._last_checkpoint or WorkflowCheckpoint(
                    task_description=active_task,
                    model_override=call_kwargs.get("model_override"),
                )
                next_task, next_extra, early_result = self._handle_task_interrupt(
                    cp,
                    self._last_client,
                    task_description=active_task,
                    model_override=call_kwargs.get("model_override"),
                    interactive=bool(call_kwargs.get("interactive", True)),
                    interrupt_handler=call_kwargs.get("interrupt_handler"),
                    events_count=0,
                    hitl_interrupts=[],
                    refinements=refinements,
                    session_id="",
                    invocation_id="",
                )
                if early_result is not None:
                    return early_result
                active_task = next_task or active_task
                merged_extra = dict(call_kwargs.get("extra_state") or {})
                merged_extra.update(next_extra or {})
                call_kwargs["extra_state"] = merged_extra
                call_kwargs["is_resume"] = bool(merged_extra.get("is_resume", True))
                if merged_extra.get("task_record"):
                    call_kwargs["task_record"] = merged_extra["task_record"]
