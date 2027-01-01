"""ADK 2.x graph workflow coordinating Swainiti's multi-agent coding stages and HITL flows."""

from __future__ import annotations

import hashlib
import os
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from google.adk.agents.context import Context
from google.adk.events import Event, EventActions
from google.adk.events.request_input import RequestInput
from google.adk.workflow import START, Edge, Workflow, node

from swainiti import swainiti_config as config
from swainiti.context import TaskContext, bind_task_context
from swainiti.models.router import ModelRouter
from swainiti.permissions import grant_workspace_permission, has_workspace_permission
from swainiti.progress import TaskProgressTracker
from swainiti.review_rebuttal import (
    DisputeResolution,
    apply_user_dispute_decision,
    format_resolved_disputes_for_reviewer,
    format_upheld_disputes_for_coder,
    parse_review_rebuttals,
    resolve_single_dispute,
)
from swainiti.rich_compat import Console
from swainiti.stages.coding import CodingStage
from swainiti.stages.common import (
    build_missing_steps_nudge,
    build_qa_code_fix_nudge,
    build_review_revision_nudge,
    build_verify_task_description,
    format_bootstrap_task_description,
    record_step_progress,
    resolve_task_artifact_path,
)
from swainiti.stages.planning import PlanningStage
from swainiti.stages.qa import QAStage
from swainiti.stages.review import ReviewStage
from swainiti.task_dag import parse_spec_subtasks
from swainiti.task_refiner import WorkflowCheckpoint, format_resume_command
from swainiti.telemetry import trace_node_span

console = Console()

MAX_VERIFICATION_ATTEMPTS = 10
MAX_REVIEW_ATTEMPTS = 10

_APPROVAL_TOKENS = frozenset({"y", "yes", "true", "approve", "approved"})
_CANCEL_TOKENS = frozenset({"/cancel", "cancel", "reject", "rejected", "n"})
_RESUME_CONTEXT_FIELDS = (
    "bootstrap_config",
    "tech_context",
    "brownfield_localization",
    "model_coverage",
    "version_examples",
)


@dataclass
class _WorkflowRuntime:
    """In-process runtime handles kept outside JSON-serialized ADK session state."""

    orchestrator: Any
    planning_stage: PlanningStage
    coding_stage: CodingStage
    qa_stage: QAStage
    review_stage: ReviewStage
    client: Any = None
    model_name: str = ""
    checkpoint: WorkflowCheckpoint = field(default_factory=WorkflowCheckpoint)
    progress: TaskProgressTracker = field(default_factory=TaskProgressTracker)
    extra: Dict[str, Any] = field(default_factory=dict)


def _emit_stage_progress(
    rt: _WorkflowRuntime,
    stage_key: str,
    status: str,
    summary: str,
    *,
    rationale: Optional[str] = None,
) -> None:
    """Record a stage transition and emit a deduplicated progress update to the user."""
    if not rt.progress.mark_stage(stage_key, status, summary):
        return
    display = getattr(rt.orchestrator, "display", None)
    if display is None or not hasattr(display, "show_progress_update"):
        return
    step_idx, total_steps = rt.progress.stage_step(stage_key)
    display.show_progress_update(
        rt.progress.stage_label(stage_key),
        status,
        summary,
        step_index=step_idx,
        total_steps=total_steps,
        completed_steps=rt.progress.completed_stage_labels(),
        next_steps=rt.progress.next_stage_labels(stage_key),
        rationale=rationale,
    )


def _emit_decision(
    rt: _WorkflowRuntime,
    title: str,
    decision: str,
    rationale: str,
    *,
    constraints: Optional[List[str]] = None,
) -> None:
    """Record and display an observable decision rationale (never private chain-of-thought)."""
    rt.progress.record_decision(title, decision, rationale, constraints=constraints)
    display = getattr(rt.orchestrator, "display", None)
    if display is not None and hasattr(display, "show_decision_rationale"):
        display.show_decision_rationale(title, decision, rationale, constraints=constraints)


def _emit_event(
    rt: _WorkflowRuntime,
    kind: str,
    title: str,
    detail: str,
    *,
    impact: Optional[str] = None,
    attempt: Optional[int] = None,
    max_attempts: Optional[int] = None,
) -> None:
    """Record and surface a blocker, retry, or material plan-change event."""
    rt.progress.record_event(
        kind, title, detail, impact=impact, attempt=attempt, max_attempts=max_attempts
    )
    display = getattr(rt.orchestrator, "display", None)
    if display is not None and hasattr(display, "show_progress_event"):
        display.show_progress_event(
            kind, title, detail, impact=impact, attempt=attempt, max_attempts=max_attempts
        )


_RUNTIME_REGISTRY: Dict[str, _WorkflowRuntime] = {}


def get_workflow_runtime(run_id: str) -> Optional[_WorkflowRuntime]:
    """Return the live ``_WorkflowRuntime`` for ``run_id``, if registered."""
    return _RUNTIME_REGISTRY.get(run_id)


def get_workflow_checkpoint(run_id: str) -> Optional[WorkflowCheckpoint]:
    """Return the live ``WorkflowCheckpoint`` for ``run_id``, if registered."""
    rt = _RUNTIME_REGISTRY.get(run_id)
    return rt.checkpoint if rt is not None else None


def _sync_checkpoint(
    ctx: Context,
    rt: _WorkflowRuntime,
    *,
    stage: Optional[str] = None,
    tc: Optional[TaskContext] = None,
) -> None:
    """Keep ``rt.checkpoint`` synchronized with the active workflow state for safe interrupts."""
    cp = rt.checkpoint
    if stage:
        cp.stage = stage
    if ctx.state.get("task_id"):
        cp.task_id = str(ctx.state["task_id"])
    if tc is not None:
        cp.task_name = tc.task_name
        cp.task_description = tc.task
        if tc.complexity:
            cp.complexity = tc.complexity
        if tc.plan:
            cp.plan = tc.plan
        if tc.spec:
            cp.spec = tc.spec
        if tc.subtask_executions:
            cp.subtask_executions = list(tc.subtask_executions)
        cp.task_context_dict = tc.to_dict()
    else:
        if ctx.state.get("task_name"):
            cp.task_name = str(ctx.state["task_name"])
        if ctx.state.get("task_description"):
            cp.task_description = str(ctx.state["task_description"])
    if ctx.state.get("complexity"):
        cp.complexity = str(ctx.state["complexity"])
    if ctx.state.get("model_name") or rt.model_name:
        cp.model_name = str(ctx.state.get("model_name") or rt.model_name)
    if "model_override" in ctx.state:
        cp.model_override = ctx.state.get("model_override")
    if ctx.state.get("plan"):
        cp.plan = str(ctx.state["plan"])
    if ctx.state.get("plan_file"):
        cp.plan_file = str(ctx.state["plan_file"])
    if ctx.state.get("spec"):
        cp.spec = str(ctx.state["spec"])
    if ctx.state.get("spec_file"):
        cp.spec_file = str(ctx.state["spec_file"])
    if ctx.state.get("repo_files") is not None:
        cp.repo_files = list(ctx.state.get("repo_files") or [])
    if ctx.state.get("repo_files_content"):
        cp.repo_files_content = dict(ctx.state["repo_files_content"])
    if ctx.state.get("generated_files"):
        cp.generated_files = dict(ctx.state["generated_files"])
    if ctx.state.get("deleted_files"):
        cp.deleted_files = list(ctx.state["deleted_files"])
    if ctx.state.get("file_blocks"):
        cp.file_blocks = dict(ctx.state["file_blocks"])
    if isinstance(ctx.state.get("task_record"), dict):
        cp.task_record = dict(ctx.state["task_record"])


def register_workflow_runtime(
    orchestrator: Any,
    planning_stage: Optional[PlanningStage] = None,
    coding_stage: Optional[CodingStage] = None,
    qa_stage: Optional[QAStage] = None,
    review_stage: Optional[ReviewStage] = None,
) -> str:
    """Register an Orchestrator & stages for an ADK workflow invocation and return run_id."""
    run_id = uuid.uuid4().hex
    _RUNTIME_REGISTRY[run_id] = _WorkflowRuntime(
        orchestrator=orchestrator,
        planning_stage=planning_stage or PlanningStage(orchestrator),
        coding_stage=coding_stage or CodingStage(orchestrator),
        qa_stage=qa_stage or QAStage(orchestrator),
        review_stage=review_stage or ReviewStage(orchestrator),
    )
    return run_id


def release_workflow_runtime(run_id: str) -> None:
    """Remove runtime handles after an invocation completes."""
    _RUNTIME_REGISTRY.pop(run_id, None)


def _get_or_create_runtime(ctx: Context) -> _WorkflowRuntime:
    run_id = str(ctx.state.get("swainiti_run_id") or "").strip()
    if run_id and run_id in _RUNTIME_REGISTRY:
        return _RUNTIME_REGISTRY[run_id]

    from swainiti.orchestrator import Orchestrator

    repo_path = str(
        ctx.state.get("repo_path") or os.environ.get("SWAINITI_REPO_PATH") or os.getcwd()
    ).strip()
    allowed_dir = str(
        ctx.state.get("allowed_directory") or os.environ.get("SWAINITI_ALLOWED_DIR") or "."
    ).strip()
    orch = Orchestrator(repo_path=repo_path, allowed_directory=allowed_dir)
    new_run_id = register_workflow_runtime(orch)
    ctx.state["swainiti_run_id"] = new_run_id
    ctx.state["repo_path"] = orch.repo_path
    ctx.state["allowed_directory"] = orch.allowed_directory
    return _RUNTIME_REGISTRY[new_run_id]


def _extract_resume_text(ctx: Context) -> Optional[str]:
    """Extract normalized user text from ADK 2 ``ctx.resume_inputs``."""
    if not ctx.resume_inputs:
        return None
    raw = next(iter(ctx.resume_inputs.values()))
    if isinstance(raw, dict):
        for key in ("response", "text", "value", "confirmed", "approved"):
            val = raw.get(key)
            if val is not None:
                return ("y" if val else "n") if isinstance(val, bool) else str(val)
        return ""
    if isinstance(raw, bool):
        return "y" if raw else "n"
    return str(raw)


def _is_approval_response(text: str) -> bool:
    return text.strip().lower() in _APPROVAL_TOKENS


def _is_cancel_response(text: str) -> bool:
    return text.strip().lower() in _CANCEL_TOKENS


def _extract_user_prompt(ctx: Context) -> str:
    prompt = str(ctx.state.get("task_description") or "").strip()
    if prompt:
        return prompt
    user_content = getattr(ctx, "user_content", None)
    parts = getattr(user_content, "parts", None) or []
    prompt = "\n".join(str(p.text) for p in parts if getattr(p, "text", None)).strip()
    if prompt:
        ctx.state["task_description"] = prompt
    return prompt


def _load_task_context(ctx: Context, rt: _WorkflowRuntime) -> TaskContext:
    raw = ctx.state.get("task_context")
    if isinstance(raw, dict) and raw.get("task"):
        return TaskContext.from_dict(raw)
    task_desc = _extract_user_prompt(ctx)
    task_name = str(
        ctx.state.get("task_name") or rt.orchestrator.workspace.generate_task_slug(task_desc)
    )
    tc = TaskContext(
        task=task_desc,
        task_name=task_name,
        repo_path=rt.orchestrator.repo_path,
        allowed_directory=rt.orchestrator.allowed_directory,
    )
    ctx.state["task_name"] = task_name
    ctx.state["task_context"] = tc.to_dict()
    return tc


def _save_task_context(ctx: Context, tc: TaskContext) -> None:
    ctx.state["task_context"] = tc.to_dict()
    ctx.state["task_name"] = tc.task_name


def _restore_resume_context(tc: TaskContext, task_record: Dict[str, Any]) -> None:
    for attr in _RESUME_CONTEXT_FIELDS:
        value = task_record.get(attr)
        if value:
            setattr(tc, attr, dict(value))


def _update_store(rt: _WorkflowRuntime, task_id: Optional[str], **updates: Any) -> None:
    task_store = getattr(rt.orchestrator, "task_store", None)
    if task_id and task_store is not None:
        task_store.update_task(task_id, **updates)


def _ensure_model_client(ctx: Context, rt: _WorkflowRuntime) -> tuple[str, Any]:
    if rt.client is not None and rt.model_name:
        return rt.model_name, rt.client
    complexity = str(ctx.state.get("complexity") or "SIMPLE")
    model_override = ctx.state.get("model_override")
    model_name, client = ModelRouter.select_model(
        complexity=complexity,
        model_override=model_override,
        is_gemini_online_fn=rt.orchestrator._is_gemini_online,
        is_claude_online_fn=rt.orchestrator._is_claude_online,
    )
    rt.model_name = model_name
    rt.client = client
    ctx.state["model_name"] = model_name
    return model_name, client


def _record_conversation_summary(
    orchestrator: Any,
    tc: TaskContext,
    plan: str,
    files_list: str,
    *,
    is_approved: bool,
) -> None:
    history = orchestrator.conversation_history
    history.append(f"User Request: {tc.task}")
    history.append(f"Planner Implementation Steps:\n{plan}")
    if not is_approved:
        history.append(
            "Reviewer Decision: REVISION_FAILED (Staged in .swainiti, not applied to repository)"
        )
        return
    if config.SANDBOX_READ_ONLY:
        history.append(f"Files Created/Modified (Dry-Run Preview only): {files_list}")
    else:
        history.append(f"Files Modified/Created: {files_list}")
    history.append("Reviewer Decision: APPROVED")


@node(name="intake_permission", rerun_on_resume=True)
def intake_permission_node(ctx: Context):
    """Stage 0a: Resolve prompt & enforce workspace access permission via ADK 2 HITL."""
    rt = _get_or_create_runtime(ctx)
    task_description = _extract_user_prompt(ctx)
    repo_path = rt.orchestrator.repo_path

    with trace_node_span(
        "swainiti.node.intake_permission",
        {"swainiti.repo_path": repo_path, "swainiti.has_task": bool(task_description)},
    ):
        if not task_description:
            ctx.state["status"] = "empty_task"
            ctx.state["final_summary"] = "No coding task description provided."
            yield Event(actions=EventActions(route="denied"))
            return

        if bool(ctx.state.get("skip_permission_gate", False)) or has_workspace_permission(
            repo_path
        ):
            ctx.state["permission_granted"] = True
            yield Event(actions=EventActions(route="approved"))
            return

        resume_ans = _extract_resume_text(ctx)
        if resume_ans is not None:
            if _is_approval_response(resume_ans):
                try:
                    grant_workspace_permission(repo_path)
                except OSError:
                    pass
                ctx.state["permission_granted"] = True
                yield Event(actions=EventActions(route="approved"))
            else:
                ctx.state["permission_granted"] = False
                ctx.state["permission_denied"] = True
                ctx.state["status"] = "permission_denied"
                ctx.state["final_summary"] = "Access denied by user. Safe exit."
                yield Event(actions=EventActions(route="denied"))
            return

        yield RequestInput(
            message=(
                f"Do you grant Swainiti permission to access and modify files in {repo_path}? (y/n)"
            ),
            payload={
                "kind": "workspace_permission",
                "repo_path": repo_path,
                "choices": ["y", "n"],
                "default": "y",
            },
            response_schema=None,
        )


@node(name="classify_and_route")
def classify_and_route_node(ctx: Context):
    """Stage 0b: Classify complexity, record task metadata, and route model backend."""
    rt = _get_or_create_runtime(ctx)
    task_description = _extract_user_prompt(ctx)
    is_resume = bool(ctx.state.get("is_resume", False))
    task_record = ctx.state.get("task_record")
    resuming_record = task_record if (is_resume and isinstance(task_record, dict)) else None
    model_override = ctx.state.get("model_override")

    with trace_node_span(
        "swainiti.node.classify_and_route",
        {"swainiti.is_resume": is_resume, "swainiti.model_override": str(model_override or "auto")},
    ):
        header_title = f"[RESUMING] {task_description}" if is_resume else task_description
        rt.orchestrator.display.show_task_header(
            header_title, rt.orchestrator.repo_path, rt.orchestrator.allowed_directory
        )
        _emit_stage_progress(
            rt,
            "intake",
            "in_progress",
            "Resuming task context"
            if is_resume
            else "Classifying task complexity and routing model",
        )

        safe_task_name = str(
            (resuming_record.get("task_name") if resuming_record else None)
            or rt.orchestrator.workspace.generate_task_slug(task_description)
        )
        tc = TaskContext(
            task=task_description,
            task_name=safe_task_name,
            repo_path=rt.orchestrator.repo_path,
            allowed_directory=rt.orchestrator.allowed_directory,
        )
        if resuming_record:
            _restore_resume_context(tc, resuming_record)
        prior_tc_raw = ctx.state.get("task_context")
        if isinstance(prior_tc_raw, dict):
            if prior_tc_raw.get("auto_recoveries"):
                tc.auto_recoveries = list(prior_tc_raw["auto_recoveries"])
            if prior_tc_raw.get("review_disputes") and not tc.review_disputes:
                tc.review_disputes = list(prior_tc_raw["review_disputes"])
            if prior_tc_raw.get("model_calls") and not tc.model_calls:
                tc.model_calls = list(prior_tc_raw["model_calls"])
                tc.agent_runs = dict(prior_tc_raw.get("agent_runs") or {})
                tc.attempt_history = list(prior_tc_raw.get("attempt_history") or [])
                tc.stage_timings = dict(prior_tc_raw.get("stage_timings") or {})
                tc._refresh_execution_stats()

        if resuming_record and resuming_record.get("complexity"):
            complexity = str(resuming_record["complexity"])
            tc.complexity = complexity
            rt.orchestrator.display.show_complexity(complexity)
        else:
            with (
                tc.track_stage("stage_0_intake"),
                tc.track_attempt(
                    "intake", 1, workflow_stage="stage_0_intake", agent="ComplexityEvaluator"
                ) as intake_att,
                bind_task_context(tc),
            ):
                complexity = rt.planning_stage.classify_task(task_description, tc)
                intake_att.status = "completed"

        task_store = getattr(rt.orchestrator, "task_store", None)
        if resuming_record:
            task_id = resuming_record.get("task_id")
            _update_store(
                rt,
                task_id,
                status="in_progress",
                task_name=safe_task_name,
                complexity=complexity,
                model_override=model_override,
            )
        else:
            created_record = (
                task_store.create_task(
                    task_description=task_description,
                    task_name=safe_task_name,
                    complexity=complexity,
                    model_override=model_override,
                )
                if task_store is not None
                else None
            )
            task_id = created_record.get("task_id") if created_record else None
            ctx.state["task_record"] = created_record

        ctx.state["task_id"] = task_id
        ctx.state["complexity"] = complexity
        _save_task_context(ctx, tc)

        # Force fresh model selection for this run
        rt.client = None
        rt.model_name = ""
        model_name, _ = _ensure_model_client(ctx, rt)
        rt.orchestrator.display.show_model_selection(model_name, model_override)
        eval_reason = str(
            getattr(getattr(rt.orchestrator, "evaluator", None), "last_reason", "") or ""
        ).strip()
        routing_rationale = (
            f"Explicit model override '{model_override}' requested by user."
            if model_override
            else (eval_reason or f"Routed based on evaluated {complexity} complexity.")
        )
        _emit_decision(
            rt,
            "Complexity & Model Routing",
            f"{complexity} -> {model_name}",
            routing_rationale,
        )
        _emit_stage_progress(
            rt,
            "intake",
            "completed",
            f"Complexity={complexity}, model={model_name}",
        )
        _sync_checkpoint(ctx, rt, stage="classified", tc=tc)

        return {
            "stage": "classified",
            "task_name": safe_task_name,
            "complexity": complexity,
            "model_name": model_name,
        }


@node(name="clarify")
def clarify_node(ctx: Context):
    """Stage 1a: Framework bootstrap clarification & cutoff knowledge check."""
    rt = _get_or_create_runtime(ctx)
    tc = _load_task_context(ctx, rt)
    is_resume = bool(ctx.state.get("is_resume", False))
    plan_rel_path = resolve_task_artifact_path(
        ctx.state.get("task_record"), tc.task_name, "plan_file", "plan.md"
    )
    abs_plan_path = os.path.join(rt.orchestrator.repo_path, plan_rel_path)

    with trace_node_span("swainiti.node.clarify", {"swainiti.task_name": tc.task_name}):
        if is_resume and (os.path.exists(abs_plan_path) or tc.bootstrap_config or tc.tech_context):
            _emit_stage_progress(
                rt,
                "clarify",
                "skipped",
                "Reusing saved discovery and clarification state from resumed task",
            )
            return {"stage": "clarify_skipped_resume"}

        _emit_stage_progress(
            rt,
            "clarify",
            "in_progress",
            "Checking tech stack, ambiguities, and repository contracts",
        )
        model_name, client = _ensure_model_client(ctx, rt)
        with (
            tc.track_stage("stage_1_planning"),
            tc.track_attempt(
                "clarify", 1, workflow_stage="stage_1_planning", agent="Clarifier"
            ) as clarify_att,
            bind_task_context(tc),
        ):
            bootstrap_config = rt.planning_stage.clarify_task(
                tc.task,
                tc,
                client=client,
                model_name=model_name,
                interactive=bool(ctx.state.get("interactive", True)),
            )
            clarify_att.status = "completed"

        brownfield_loc: Dict[str, Any] = {}
        if not bootstrap_config:
            with (
                tc.track_stage("stage_1_planning"),
                tc.track_attempt(
                    "codebase_exploration",
                    1,
                    workflow_stage="stage_1_planning",
                    agent="CodebaseExplorer",
                ) as explore_att,
                bind_task_context(tc),
            ):
                brownfield_loc = rt.planning_stage.explore_brownfield_codebase(
                    tc.task,
                    tc,
                    client=client,
                    interactive=bool(ctx.state.get("interactive", True)),
                )
                explore_att.status = "completed"

        with (
            tc.track_stage("stage_1_planning"),
            tc.track_attempt(
                "requirements_clarify",
                1,
                workflow_stage="stage_1_planning",
                agent="Clarifier",
            ) as req_att,
            bind_task_context(tc),
        ):
            rt.planning_stage.clarify_functional_requirements(
                tc.task,
                tc,
                client=client,
                interactive=bool(ctx.state.get("interactive", True)),
            )
            req_att.status = "completed"

        if bootstrap_config or tc.tech_context or brownfield_loc or tc.clarified_requirements:
            _update_store(
                rt,
                ctx.state.get("task_id"),
                stage="clarified" if bootstrap_config else "discovered",
                bootstrap_config=bootstrap_config or None,
                tech_context=tc.tech_context,
                brownfield_localization=brownfield_loc or None,
                clarified_requirements=tc.clarified_requirements or None,
                model_coverage=tc.model_coverage,
                version_examples=tc.version_examples,
            )
        _save_task_context(ctx, tc)
        clarify_bits: List[str] = []
        if bootstrap_config:
            clarify_bits.append(f"bootstrap={bootstrap_config.get('framework', 'framework')}")
        if brownfield_loc:
            clarify_bits.append(
                f"{len(brownfield_loc.get('target_files') or [])} target file(s) localized"
            )
        if tc.clarified_requirements:
            req_n = len(tc.clarified_requirements.get("resolved_requirements") or [])
            contract_n = len(tc.clarified_requirements.get("preserved_contracts") or [])
            clarify_bits.append(
                f"{req_n} requirement decision(s), {contract_n} preserved contract(s)"
            )
        _emit_stage_progress(
            rt,
            "clarify",
            "completed",
            "; ".join(clarify_bits) if clarify_bits else "No additional clarification required",
        )
        _sync_checkpoint(
            ctx,
            rt,
            stage="clarified"
            if bootstrap_config
            else ("discovered" if tc.tech_context else "clarified"),
            tc=tc,
        )
        return {
            "stage": "clarified"
            if bootstrap_config
            else ("discovered" if tc.tech_context else "clarified"),
            "has_bootstrap": bool(bootstrap_config),
            "has_tech_context": bool(tc.tech_context),
        }


@node(name="plan")
def plan_node(ctx: Context):
    """Stage 1b: Build AST repo map and generate (or reload) implementation plan."""
    rt = _get_or_create_runtime(ctx)
    tc = _load_task_context(ctx, rt)
    is_resume = bool(ctx.state.get("is_resume", False))
    complexity = str(ctx.state.get("complexity") or "SIMPLE")
    model_name, client = _ensure_model_client(ctx, rt)

    plan_rel_path = resolve_task_artifact_path(
        ctx.state.get("task_record"), tc.task_name, "plan_file", "plan.md"
    )
    abs_plan_path = os.path.join(rt.orchestrator.repo_path, plan_rel_path)

    with trace_node_span(
        "swainiti.node.plan",
        {"swainiti.task_name": tc.task_name, "swainiti.complexity": complexity},
    ):
        force_replan = bool(ctx.state.get("force_replan", False))
        refinement_ctx = str(ctx.state.get("refinement_planning_context") or "").strip()
        _emit_stage_progress(
            rt,
            "plan",
            "in_progress",
            "Re-planning after refinement" if force_replan else "Drafting implementation plan",
        )
        with tc.track_stage("stage_1_planning"), bind_task_context(tc):
            if is_resume and not force_replan and os.path.exists(abs_plan_path):
                rt.orchestrator.display.show_step_header(
                    "Step 1: Resuming with saved implementation plan...",
                    plan_rel_path,
                )
                plan = rt.orchestrator.workspace.read_file(plan_rel_path)
                tc.plan = plan
                repo_files = [] if tc.bootstrap_config else rt.orchestrator.workspace.list_files()
            else:
                planner_task = (
                    f"{tc.task}\n\n{refinement_ctx}"
                    if (force_replan and refinement_ctx)
                    else tc.task
                )
                with tc.track_attempt(
                    "plan", 1, workflow_stage="stage_1_planning", agent="Planner"
                ) as plan_att:
                    plan, repo_files = rt.planning_stage.plan_task(
                        planner_task, tc, client, model_name
                    )
                    plan_att.status = "completed"
                ctx.state["force_replan"] = False
                _update_store(
                    rt, ctx.state.get("task_id"), stage="planned", plan_file=plan_rel_path
                )

            ctx.state["plan"] = plan
            ctx.state["plan_file"] = plan_rel_path
            ctx.state["repo_files"] = list(repo_files)

            if complexity == "SIMPLE":
                rt.orchestrator.display.show_step_header(
                    "Step 1.5: Spec Agent skipped for SIMPLE task..."
                )
                _emit_decision(
                    rt,
                    "Specification Step",
                    "Skipped SpecAgent",
                    "SIMPLE complexity uses direct plan-to-code execution to minimize latency.",
                )
                tc.spec = plan
                ctx.state["spec"] = plan
                record_step_progress(
                    rt.orchestrator,
                    tc,
                    "spec",
                    "specification",
                    "SKIPPED_FOR_SIMPLE",
                    "Skipped for SIMPLE task",
                    file_path=plan_rel_path,
                )

        _save_task_context(ctx, tc)
        _sync_checkpoint(ctx, rt, stage="planned", tc=tc)
        if complexity == "SIMPLE":
            needs_brownfield_plan_hitl = (
                bool(tc.brownfield_localization)
                and not tc.bootstrap_config
                and bool(ctx.state.get("interactive", True))
                and not bool(ctx.state.get("auto_approve_spec", False))
                and not is_resume
            )
            if needs_brownfield_plan_hitl:
                yield Event(
                    actions=EventActions(route="await_plan_approval"),
                    output={
                        "stage": "planned",
                        "route": "await_plan_approval",
                        "plan_file": plan_rel_path,
                    },
                )
                return
            yield Event(
                actions=EventActions(route="simple"),
                output={"stage": "planned", "route": "simple", "plan_file": plan_rel_path},
            )
            return

        yield Event(
            actions=EventActions(route="needs_spec"),
            output={"stage": "planned", "route": "needs_spec", "plan_file": plan_rel_path},
        )


@node(name="plan_approval_hitl", rerun_on_resume=True)
def plan_approval_hitl_node(ctx: Context):
    """Stage 1b-HITL: Confirm brownfield localized targets & plan.md before editing existing repos."""
    rt = _get_or_create_runtime(ctx)
    tc = _load_task_context(ctx, rt)
    task_id = ctx.state.get("task_id")
    plan_rel_path = str(
        ctx.state.get("plan_file") or os.path.join(".swainiti", tc.task_name, "plan.md")
    )

    with trace_node_span("swainiti.node.plan_approval_hitl", {"swainiti.plan_file": plan_rel_path}):
        if bool(ctx.state.get("auto_approve_spec", False)):
            _save_task_context(ctx, tc)
            yield Event(actions=EventActions(route="approved"))
            return

        resume_ans = _extract_resume_text(ctx)
        if resume_ans is not None:
            if _is_cancel_response(resume_ans):
                console.print("[bold red]Task cancelled by user.[/bold red]")
                _emit_event(
                    rt,
                    "blocker",
                    "Brownfield Plan Approval Cancelled",
                    f"User paused/cancelled during review of {plan_rel_path}.",
                    impact="No repository files were modified; task can be resumed later.",
                )
                _emit_stage_progress(rt, "plan", "blocked", "Paused during plan approval")
                _update_store(
                    rt,
                    task_id,
                    status="paused",
                    stage="planned",
                    plan_file=plan_rel_path,
                )
                if task_id and hasattr(rt.orchestrator.display, "show_resume_hint"):
                    rt.orchestrator.display.show_resume_hint(
                        format_resume_command(str(task_id), rt.orchestrator.repo_path),
                        task_id=str(task_id),
                        reason="Task paused during brownfield plan review",
                    )
                ctx.state["cancelled"] = True
                ctx.state["status"] = "cancelled"
                ctx.state["final_summary"] = (
                    f"Task paused/cancelled during brownfield plan review ({plan_rel_path})."
                )
                _save_task_context(ctx, tc)
                _sync_checkpoint(ctx, rt, stage="planned", tc=tc)
                yield Event(actions=EventActions(route="cancelled"))
                return

            reloaded = rt.orchestrator.workspace.read_file(plan_rel_path)
            updated_plan = (
                reloaded
                if isinstance(reloaded, str) and reloaded and not reloaded.startswith("Error")
                else str(ctx.state.get("plan") or tc.plan or "")
            )
            extra_note = resume_ans.strip()
            if extra_note and not _is_approval_response(extra_note):
                _emit_event(
                    rt,
                    "plan_change",
                    "Plan Updated During Approval",
                    extra_note,
                    impact="Appended user refinement to plan.md before coding begins.",
                )
                updated_plan = (
                    f"{updated_plan.rstrip()}\n\n## User Plan Refinement\n- {extra_note}\n"
                )
                if not config.SANDBOX_READ_ONLY:
                    rt.orchestrator.workspace.write_file(plan_rel_path, updated_plan)

            ctx.state["plan"] = updated_plan
            ctx.state["spec"] = updated_plan
            tc.plan = updated_plan
            tc.spec = updated_plan
            record_step_progress(
                rt.orchestrator,
                tc,
                "planner",
                "planning",
                "APPROVED",
                "Brownfield plan approved by user",
                file_path=plan_rel_path,
            )
            _update_store(rt, task_id, stage="planned", plan_file=plan_rel_path)
            _save_task_context(ctx, tc)
            _sync_checkpoint(ctx, rt, stage="planned", tc=tc)
            yield Event(actions=EventActions(route="approved"))
            return

        targets = list((tc.brownfield_localization or {}).get("target_files") or [])
        targets_note = f" (targets: {', '.join(targets[:5])})" if targets else ""
        yield RequestInput(
            message=(
                f"Brownfield plan is ready for review at {plan_rel_path}{targets_note}. "
                "Modify it if needed. Press Enter to approve and proceed, type refinement notes, "
                "or type '/cancel' to abort"
            ),
            payload={
                "kind": "plan_approval",
                "plan_path": plan_rel_path,
                "target_files": targets,
            },
            response_schema=None,
        )


@node(name="spec")
def spec_node(ctx: Context):
    """Stage 1c: Generate technical specification for MEDIUM+ tasks."""
    rt = _get_or_create_runtime(ctx)
    tc = _load_task_context(ctx, rt)
    is_resume = bool(ctx.state.get("is_resume", False))
    plan = str(ctx.state.get("plan") or "")
    complexity = str(ctx.state.get("complexity") or "MEDIUM")
    model_name, client = _ensure_model_client(ctx, rt)

    spec_rel_path = resolve_task_artifact_path(
        ctx.state.get("task_record"), tc.task_name, "spec_file", "spec.md"
    )
    abs_spec_path = os.path.join(rt.orchestrator.repo_path, spec_rel_path)

    with trace_node_span("swainiti.node.spec", {"swainiti.task_name": tc.task_name}):
        force_respec = bool(ctx.state.get("force_respec", False))
        refinement_ctx = str(ctx.state.get("refinement_planning_context") or "").strip()
        if is_resume and not force_respec and os.path.exists(abs_spec_path):
            rt.orchestrator.display.show_step_header(
                "Step 1.5: Resuming with saved technical specification...",
                spec_rel_path,
            )
            spec = rt.orchestrator.workspace.read_file(spec_rel_path)
            tc.spec = spec
            ctx.state["spec"] = spec
            ctx.state["spec_file"] = spec_rel_path
            _save_task_context(ctx, tc)
            _sync_checkpoint(ctx, rt, stage="spec_ready", tc=tc)
            yield Event(
                actions=EventActions(route="approved"),
                output={"stage": "spec_resumed", "spec_file": spec_rel_path},
            )
            return

        spec_task_desc = (
            f"{tc.task}\n\n{refinement_ctx}" if (force_respec and refinement_ctx) else tc.task
        )
        with (
            tc.track_stage("stage_1_planning"),
            tc.track_attempt(
                "spec", 1, workflow_stage="stage_1_planning", agent="SpecWriter"
            ) as spec_att,
            bind_task_context(tc),
        ):
            spec, written_rel_path = rt.planning_stage.generate_spec(
                spec_task_desc, plan, complexity, client, model_name, tc
            )
            spec_att.status = "completed"
        ctx.state["force_respec"] = False
        ctx.state["refinement_planning_context"] = ""
        ctx.state["spec"] = spec
        ctx.state["spec_file"] = written_rel_path
        _save_task_context(ctx, tc)
        _sync_checkpoint(ctx, rt, stage="spec_generated", tc=tc)
        yield Event(
            actions=EventActions(route="await_approval"),
            output={"stage": "spec_generated", "spec_file": written_rel_path},
        )


@node(name="spec_approval_hitl", rerun_on_resume=True)
def spec_approval_hitl_node(ctx: Context):
    """Stage 1d: Native ADK 2 HITL pause gate for human specification approval."""
    rt = _get_or_create_runtime(ctx)
    tc = _load_task_context(ctx, rt)
    task_id = ctx.state.get("task_id")
    spec_rel_path = str(
        ctx.state.get("spec_file") or os.path.join(".swainiti", tc.task_name, "spec.md")
    )

    with trace_node_span("swainiti.node.spec_approval_hitl", {"swainiti.spec_file": spec_rel_path}):
        if bool(ctx.state.get("auto_approve_spec", False)):
            record_step_progress(
                rt.orchestrator,
                tc,
                "spec",
                "specification",
                "APPROVED",
                "Auto-approved",
                file_path=spec_rel_path,
            )
            _update_store(rt, task_id, stage="spec_ready", spec_file=spec_rel_path)
            _save_task_context(ctx, tc)
            yield Event(actions=EventActions(route="approved"))
            return

        resume_ans = _extract_resume_text(ctx)
        if resume_ans is not None:
            if _is_cancel_response(resume_ans):
                console.print("[bold red]Task cancelled by user.[/bold red]")
                _emit_event(
                    rt,
                    "blocker",
                    "Specification Approval Cancelled",
                    f"User paused/cancelled during review of {spec_rel_path}.",
                    impact="No repository files were modified; task can be resumed later.",
                )
                _emit_stage_progress(rt, "plan", "blocked", "Paused during specification approval")
                record_step_progress(
                    rt.orchestrator,
                    tc,
                    "spec",
                    "specification",
                    "CANCELLED_BY_USER",
                    "Cancelled by user",
                )
                _update_store(
                    rt,
                    task_id,
                    status="paused",
                    stage="spec_ready",
                    spec_file=spec_rel_path,
                )
                if task_id and hasattr(rt.orchestrator.display, "show_resume_hint"):
                    rt.orchestrator.display.show_resume_hint(
                        format_resume_command(str(task_id), rt.orchestrator.repo_path),
                        task_id=str(task_id),
                        reason="Task paused during specification review",
                    )
                ctx.state["cancelled"] = True
                ctx.state["status"] = "cancelled"
                ctx.state["final_summary"] = (
                    f"Task paused/cancelled during specification review ({spec_rel_path})."
                )
                _save_task_context(ctx, tc)
                _sync_checkpoint(ctx, rt, stage="spec_ready", tc=tc)
                yield Event(actions=EventActions(route="cancelled"))
                return

            updated_spec = rt.planning_stage.reload_approved_spec(
                spec_rel_path, tc, client=rt.client
            )
            if updated_spec is not None:
                if tc.spec and updated_spec != tc.spec:
                    _emit_event(
                        rt,
                        "plan_change",
                        "Specification Modified by User",
                        f"Reloaded updated {spec_rel_path} from disk.",
                        impact="Coder and QA will execute against the revised specification.",
                    )
                ctx.state["spec"] = updated_spec
                tc.spec = updated_spec
            _emit_stage_progress(rt, "plan", "completed", f"Approved {spec_rel_path}")
            record_step_progress(
                rt.orchestrator,
                tc,
                "spec",
                "specification",
                "APPROVED",
                "Approved by user",
                file_path=spec_rel_path,
            )
            _update_store(rt, task_id, stage="spec_ready", spec_file=spec_rel_path)
            _save_task_context(ctx, tc)
            _sync_checkpoint(ctx, rt, stage="spec_ready", tc=tc)
            yield Event(actions=EventActions(route="approved"))
            return

        targets = list((tc.brownfield_localization or {}).get("target_files") or [])
        targets_note = f" (targets: {', '.join(targets[:5])})" if targets else ""
        yield RequestInput(
            message=(
                f"Spec is ready for review at {spec_rel_path}{targets_note}. "
                "Modify it if needed. Press Enter to approve and continue, "
                "or type '/cancel' to abort"
            ),
            payload={
                "kind": "spec_approval",
                "spec_path": spec_rel_path,
                "target_files": targets,
            },
            response_schema=None,
        )


_POST_CODING_RESUME_STAGES = frozenset(
    {
        "coding_dag",
        "coded",
        "verified",
        "qa_verification",
        "qa_passed",
        "qa_failed",
        "reviewed",
        "revision_failed",
        "paused",
        "refined_coder",
        "refined_qa",
        "refined_review",
    }
)
_REVIEW_RESUME_STAGES = frozenset({"qa_passed", "staged", "reviewed"})


def _reload_staged_files_for_resume(
    ctx: Context,
    rt: _WorkflowRuntime,
    tc: TaskContext,
    repo_files_content: Dict[str, str],
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """Reload previously staged files when resuming from a post-coding stage."""
    if not bool(ctx.state.get("is_resume", False)):
        return {}, {}

    task_record = ctx.state.get("task_record")
    resumed_stage = (
        str(task_record.get("stage") or "").strip().lower() if isinstance(task_record, dict) else ""
    )
    resumed_status = (
        str(task_record.get("status") or "").strip().lower()
        if isinstance(task_record, dict)
        else ""
    )
    can_reload = resumed_stage in _POST_CODING_RESUME_STAGES or resumed_status in {
        "qa_failed",
        "revision_failed",
    }
    if not can_reload:
        return {}, {}

    staged_paths = rt.orchestrator.workspace.list_staging_files(tc.task_name)
    if not staged_paths:
        return {}, {}

    reloaded: Dict[str, str] = {}
    for rel_path in staged_paths:
        content = rt.orchestrator.workspace.read_staging_file(tc.task_name, rel_path)
        if not content.startswith("Error reading staged file"):
            reloaded[rel_path] = content
    if not reloaded:
        return {}, {}

    file_blocks = rt.orchestrator.workspace.compute_file_blocks(reloaded, repo_files_content)
    skip_direct_to_review = (
        resumed_stage in _REVIEW_RESUME_STAGES
        and not str(ctx.state.get("skip_to_stage") or "").strip()
    )
    if skip_direct_to_review:
        ctx.state["skip_to_stage"] = "review"
        if isinstance(task_record, dict) and isinstance(task_record.get("qa_report"), dict):
            saved_qa = dict(task_record["qa_report"])
            if not tc.qa_report:
                tc.qa_report = saved_qa
            if not ctx.state.get("qa_report"):
                ctx.state["qa_report"] = saved_qa

    skip_note = (
        "skipping directly to Reviewer" if skip_direct_to_review else "skipping re-generation"
    )
    rt.orchestrator.display.show_step_header(
        "Step 2: Resuming with staged implementation...",
        subtitle=(
            f"Reloaded {len(reloaded)} staged file(s) from "
            f".swainiti/{tc.task_name}/staging ({skip_note})"
        ),
    )
    tc.refresh_todo_status()
    tc.update_agent(
        "coder",
        completed=True,
        summary=f"Resumed {len(reloaded)} staged files",
        details={"files": list(reloaded.keys()), "file_blocks": file_blocks},
    )
    return reloaded, file_blocks


def _run_initial_coder_pass(
    ctx: Context,
    rt: _WorkflowRuntime,
    tc: TaskContext,
    *,
    coder_type: str,
    effective_task: str,
    plan: str,
    spec: str,
    complexity: str,
    repo_files_content: Dict[str, str],
    client: Any,
    model_name: str,
    deleted_files: List[str],
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """Execute either the per-subtask DAG or a single SimpleCoder/SpecCoder pass."""
    subtasks = parse_spec_subtasks(spec, default_complexity=complexity)
    if subtasks:
        rt.orchestrator.display.show_step_header(
            "Step 2: Executing Sub-Task Dependency DAG...",
            subtitle=f"{len(subtasks)} sub-task(s) routed by per-task complexity",
        )

        def _on_subtask_done(
            sub_gen: Dict[str, str], sub_blocks: Dict[str, Any], sub_execs: List[Dict[str, Any]]
        ) -> None:
            rt.checkpoint.stage = "coding_dag"
            rt.checkpoint.generated_files = dict(sub_gen)
            rt.checkpoint.file_blocks = dict(sub_blocks)
            rt.checkpoint.subtask_executions = list(sub_execs)
            rt.checkpoint.task_context_dict = tc.to_dict()

        generated_files, file_blocks, _ = rt.coding_stage.execute_subtask_dag(
            task_description=effective_task,
            plan=plan,
            spec=spec,
            repo_files_content=repo_files_content,
            default_client=client,
            default_model_name=model_name,
            task_context=tc,
            model_override=ctx.state.get("model_override"),
            subtasks=subtasks,
            deleted_files=deleted_files,
            on_subtask_complete=_on_subtask_done,
        )
        ctx.state["subtask_executions"] = list(tc.subtask_executions)
        _update_store(
            rt,
            ctx.state.get("task_id"),
            stage="coding_dag",
            subtask_executions=list(tc.subtask_executions),
        )
        return generated_files, file_blocks

    coder_label = "SimpleCoder" if coder_type == "SIMPLE" else "SpecCoder"
    rt.orchestrator.display.show_step_header(f"Step 2: {coder_label} Agent starting...")
    with (
        tc.track_attempt(
            "coding", 1, workflow_stage="stage_2_coding_qa", agent=coder_label
        ) as coding_att,
        console.status(
            f"[bold yellow]{coder_label} Agent is implementing the solution...",
            spinner="dots",
        ),
    ):
        generated_files, file_blocks, coder_resp = rt.coding_stage.run_coder_step(
            coder_type=coder_type,
            task_description=effective_task,
            plan=plan,
            spec=spec,
            repo_files_content=repo_files_content,
            client=client,
            model_name=model_name,
            task_context=tc,
        )
        coding_att.status = "completed"
    rt.coding_stage.apply_deletions_from_response(
        response_text=coder_resp,
        updated_files=generated_files,
        generated_files=generated_files,
        repo_files_content=repo_files_content,
        task_context=tc,
        deleted_files=deleted_files,
    )
    if generated_files:
        rt.orchestrator.workspace.flush_to_staging(tc.task_name, generated_files, prune_stale=True)
    tc.refresh_todo_status()
    tc.update_agent(
        "coder",
        completed=True,
        summary=f"Generated {len(generated_files)} files",
        details={"files": list(generated_files.keys()), "file_blocks": file_blocks},
    )
    return generated_files, file_blocks


@node(name="coder")
def coder_node(ctx: Context):
    """Stage 2a: Run SimpleCoder or SpecCoder (initial pass and verification nudges)."""
    rt = _get_or_create_runtime(ctx)
    tc = _load_task_context(ctx, rt)
    plan = str(ctx.state.get("plan") or "")
    spec = str(ctx.state.get("spec") or plan)
    complexity = str(ctx.state.get("complexity") or "SIMPLE")
    coder_type = "SIMPLE" if complexity == "SIMPLE" else "SPEC"
    model_name, client = _ensure_model_client(ctx, rt)
    nudge_prompt = ctx.state.get("nudge_prompt")

    with trace_node_span(
        "swainiti.node.coder",
        {
            "swainiti.task_name": tc.task_name,
            "swainiti.coder_type": coder_type,
            "swainiti.is_nudge": bool(nudge_prompt),
        },
    ):
        with tc.track_stage("stage_2_coding_qa"), bind_task_context(tc):
            repo_files_content: Dict[str, str] = dict(ctx.state.get("repo_files_content") or {})
            if not repo_files_content and not nudge_prompt:
                repo_files: List[str] = list(ctx.state.get("repo_files") or [])
                repo_files_content = rt.coding_stage.collect_repo_files_content(
                    repo_files,
                    plan,
                    spec,
                    localization=tc.brownfield_localization or None,
                )
                ctx.state["repo_files_content"] = repo_files_content

            generated_files: Dict[str, str] = dict(ctx.state.get("generated_files") or {})
            deleted_files: List[str] = list(ctx.state.get("deleted_files") or [])
            file_blocks: Dict[str, Any] = dict(ctx.state.get("file_blocks") or {})
            effective_task = format_bootstrap_task_description(
                tc.task,
                tc.bootstrap_config,
                include_root_layout=bool(tc.bootstrap_config),
                task_context=tc,
                role="code",
            )

            skip_to_stage = str(ctx.state.get("skip_to_stage") or "").strip().lower()
            is_refinement_nudge = bool(ctx.state.get("refinement_nudge", False))
            if skip_to_stage in ("qa", "review") and generated_files and not nudge_prompt:
                _save_task_context(ctx, tc)
                _sync_checkpoint(ctx, rt, stage="coded", tc=tc)
                return {
                    "stage": "coded_skipped",
                    "files": sorted(generated_files.keys()),
                    "is_nudge": False,
                }

            if nudge_prompt:
                compact_nudge_spec = spec[:3000] if len(spec) > 3000 else spec
                nudge_attempt = max(1, int(ctx.state.get("verify_attempt", 1)))
                nudge_banner = (
                    "[bold cyan]Applying user refinement delta on top of staged files...[/bold cyan]"
                    if is_refinement_nudge
                    else "[bold yellow]Nudging Coder Agent to finish the task...[/bold yellow]"
                )
                nudge_spinner = (
                    "[bold cyan]Coder Agent is applying the refined requirements..."
                    if is_refinement_nudge
                    else "[bold yellow]Coder Agent is continuing implementation based on todo list..."
                )
                with tc.track_attempt(
                    "coder_refinement" if is_refinement_nudge else "coder_nudge",
                    nudge_attempt,
                    workflow_stage="stage_2_coding_qa",
                    agent="SimpleCoder" if coder_type == "SIMPLE" else "SpecCoder",
                ) as nudge_tracker:
                    file_blocks = rt.coding_stage.nudge_coder(
                        coder_type=coder_type,
                        task_description=effective_task,
                        plan=plan[:1500] if len(plan) > 1500 else plan,
                        spec=compact_nudge_spec,
                        generated_files=generated_files,
                        file_blocks=file_blocks,
                        repo_files_content=repo_files_content,
                        feedback_text=str(
                            ctx.state.get("verify_feedback")
                            or (nudge_prompt if is_refinement_nudge else "")
                        ),
                        nudge_prompt=str(nudge_prompt),
                        client=client,
                        model_name=model_name,
                        task_context=tc,
                        banner=nudge_banner,
                        spinner_text=nudge_spinner,
                        summary_label=(
                            "apply user refinement delta"
                            if is_refinement_nudge
                            else "finish the task"
                        ),
                        attempt=nudge_attempt,
                        deleted_files=deleted_files,
                    )
                    nudge_tracker.status = "completed"
                ctx.state["nudge_prompt"] = None
                ctx.state["refinement_nudge"] = False
            else:
                if not generated_files:
                    generated_files, file_blocks = _reload_staged_files_for_resume(
                        ctx, rt, tc, repo_files_content
                    )
                if not generated_files:
                    generated_files, file_blocks = _run_initial_coder_pass(
                        ctx,
                        rt,
                        tc,
                        coder_type=coder_type,
                        effective_task=effective_task,
                        plan=plan,
                        spec=spec,
                        complexity=complexity,
                        repo_files_content=repo_files_content,
                        client=client,
                        model_name=model_name,
                        deleted_files=deleted_files,
                    )

        ctx.state["generated_files"] = generated_files
        ctx.state["deleted_files"] = deleted_files
        ctx.state["file_blocks"] = file_blocks
        ctx.state["coder_type"] = coder_type
        _save_task_context(ctx, tc)
        _sync_checkpoint(ctx, rt, stage="coded", tc=tc)
        return {
            "stage": "coded",
            "files": sorted(generated_files.keys()),
            "is_nudge": bool(nudge_prompt),
        }


@node(name="verify_completion")
def verify_completion_node(ctx: Context):
    """Stage 2b: Verify completion; route 'nudge' back to coder or 'done' to staging."""
    rt = _get_or_create_runtime(ctx)
    tc = _load_task_context(ctx, rt)
    spec = str(ctx.state.get("spec") or ctx.state.get("plan") or "")
    generated_files: Dict[str, str] = dict(ctx.state.get("generated_files") or {})
    attempt = int(ctx.state.get("verify_attempt", 0))
    max_attempts = int(ctx.state.get("max_nudge_attempts", MAX_VERIFICATION_ATTEMPTS))
    _, client = _ensure_model_client(ctx, rt)

    with trace_node_span(
        "swainiti.node.verify_completion",
        {"swainiti.task_name": tc.task_name, "swainiti.attempt": attempt + 1},
    ):
        skip_to_stage = str(ctx.state.get("skip_to_stage") or "").strip().lower()
        if skip_to_stage in ("qa", "review") and generated_files:
            if skip_to_stage == "qa":
                ctx.state["skip_to_stage"] = ""
            _sync_checkpoint(
                ctx,
                rt,
                stage="qa_passed" if skip_to_stage == "review" else "verified",
                tc=tc,
            )
            yield Event(
                actions=EventActions(route="done"),
                output={"stage": "verified_skipped", "is_done": True, "attempt": attempt},
            )
            return

        with (
            tc.track_stage("stage_2_coding_qa"),
            tc.track_attempt(
                "verify_completion",
                attempt + 1,
                workflow_stage="stage_2_coding_qa",
                agent="CodeCompletionVerifier",
            ) as verify_tracker,
            bind_task_context(tc),
        ):
            console.print(
                f"[bold yellow]Checking if Coder completed all planned steps (Attempt {attempt + 1})...[/bold yellow]"
            )
            deleted_files: List[str] = list(ctx.state.get("deleted_files") or [])
            verify_kwargs: Dict[str, Any] = {
                "task_name": tc.task_name,
                "context": tc.to_dict(),
            }
            if deleted_files:
                verify_kwargs["deleted_files"] = deleted_files
            is_done, feedback = rt.orchestrator._is_coder_done(
                client,
                build_verify_task_description(tc, tc.task),
                spec,
                generated_files,
                **verify_kwargs,
            )
            verify_tracker.status = "passed" if is_done else "incomplete"
            tc.refresh_todo_status()
            tc.update_agent(
                "code_completion_verifier",
                completed=is_done,
                summary=(
                    "All planned tasks confirmed complete"
                    if is_done
                    else f"Missing tasks: {feedback[:80]}"
                ),
                details={"is_done": is_done, "feedback": feedback},
            )
        _save_task_context(ctx, tc)

        stagnant_limit = 3
        is_test_failure_feedback = not is_done and feedback.startswith(
            "NO - Automated unit tests FAILED"
        )
        effective_stagnant_limit = 1 if is_test_failure_feedback else stagnant_limit
        feedback_sig = "" if is_done else _failure_output_signature(feedback)
        prev_sig = str(ctx.state.get("verify_last_sig") or "")
        stagnant_count = 0
        seen_sigs_raw = ctx.state.get("verify_seen_sigs")
        seen_sigs: Dict[str, int] = dict(seen_sigs_raw) if isinstance(seen_sigs_raw, dict) else {}
        seen_sig_count = 0
        files_hash = _generated_files_digest(generated_files)
        prev_files_hash = str(ctx.state.get("verify_last_files_hash") or "")
        unchanged_files_count = 0
        if not is_done:
            if feedback_sig:
                stagnant_count = (
                    int(ctx.state.get("verify_stagnant_count", 0)) + 1
                    if feedback_sig == prev_sig
                    else 1
                )
                seen_sig_count = int(seen_sigs.get(feedback_sig, 0)) + 1
                seen_sigs[feedback_sig] = seen_sig_count
            ctx.state["verify_last_sig"] = feedback_sig
            ctx.state["verify_stagnant_count"] = stagnant_count
            ctx.state["verify_seen_sigs"] = seen_sigs
            if prev_files_hash and files_hash == prev_files_hash:
                unchanged_files_count = int(ctx.state.get("verify_unchanged_files_count", 0)) + 1
            ctx.state["verify_last_files_hash"] = files_hash
            ctx.state["verify_unchanged_files_count"] = unchanged_files_count
        else:
            ctx.state["verify_last_sig"] = ""
            ctx.state["verify_stagnant_count"] = 0
            ctx.state["verify_seen_sigs"] = {}
            ctx.state["verify_last_files_hash"] = files_hash
            ctx.state["verify_unchanged_files_count"] = 0

        hit_stagnant_limit = not is_done and (
            stagnant_count >= effective_stagnant_limit or seen_sig_count >= effective_stagnant_limit
        )
        hit_noop_limit = not is_done and unchanged_files_count >= 2
        if is_done or hit_stagnant_limit or hit_noop_limit or attempt >= max_attempts - 1:
            if is_done:
                console.print(
                    "[bold green]Coder confirmed all planned tasks are complete![/bold green]"
                )
            else:
                console.print(
                    f"[bold red]Coder has NOT completed all steps. Feedback:[/bold red]\n{feedback}"
                )
                if is_test_failure_feedback:
                    reason = "Automated unit tests failed; advancing directly to QA triage."
                elif hit_stagnant_limit:
                    repeat_n = max(stagnant_count, seen_sig_count)
                    reason = (
                        f"Repeated verification failure {repeat_n} times; advancing to QA triage."
                    )
                elif hit_noop_limit:
                    reason = (
                        "Coder made no file changes across consecutive nudges; "
                        "advancing to QA triage."
                    )
                else:
                    reason = "Reached maximum coder nudge attempts. Proceeding to review."
                console.print(f"[bold red]{reason}[/bold red]")
            store_updates: Dict[str, Any] = {
                "stage": "coded",
                "generated_files": list(generated_files.keys()),
            }
            if tc.subtask_executions:
                store_updates["subtask_executions"] = list(tc.subtask_executions)
            _update_store(
                rt,
                ctx.state.get("task_id"),
                **store_updates,
            )
            _sync_checkpoint(ctx, rt, stage="verified", tc=tc)
            _emit_stage_progress(
                rt,
                "code",
                "completed" if is_done else "blocked",
                (
                    f"Generated and verified {len(generated_files)} file(s)"
                    if is_done
                    else f"Max verification attempts reached ({len(generated_files)} file(s))"
                ),
            )
            yield Event(
                actions=EventActions(route="done"),
                output={
                    "stage": "verified" if is_done else "verify_max_reached",
                    "is_done": is_done,
                    "attempt": attempt + 1,
                },
            )
            return

        console.print(
            f"[bold red]Coder has NOT completed all steps. Feedback:[/bold red]\n{feedback}"
        )
        _emit_event(
            rt,
            "retry",
            "Coding Completion Retry",
            feedback[:240],
            impact="Re-running Coder with missing-step feedback.",
            attempt=attempt + 1,
            max_attempts=max_attempts,
        )
        ctx.state["verify_attempt"] = attempt + 1
        ctx.state["verify_feedback"] = feedback
        ctx.state["nudge_prompt"] = build_missing_steps_nudge(feedback)
        yield Event(
            actions=EventActions(route="nudge"),
            output={"stage": "verify_nudge", "attempt": attempt + 1},
        )


def _qa_result_score(result: Any) -> Tuple[int, int, int, int]:
    """Rank QA BuildTestResult lexicographically so fix loops stay monotonic."""
    compiled = 1 if getattr(result, "compiled", False) else 0
    built = 1 if getattr(result, "built", False) else 0
    tests_run = int(getattr(result, "tests_run", 0) or 0)
    failures = int(getattr(result, "failures", 0) or 0)
    errors = int(getattr(result, "errors", 0) or 0)
    passed_count = max(0, tests_run - failures - errors)
    broken = failures + errors
    return (compiled, built, passed_count, -broken)


def _format_qa_feedback(raw_fix: str, last_output: str) -> str:
    if last_output:
        from swainiti.test_runner import truncate_head_tail

        return f"{raw_fix}\n\nLatest Failing Test Output:\n{truncate_head_tail(last_output, 2000)}"
    return raw_fix


def _generated_files_digest(generated_files: Dict[str, str]) -> str:
    """Compute a deterministic SHA-256 digest over generated workspace files."""
    hasher = hashlib.sha256()
    for path in sorted(generated_files):
        hasher.update(path.encode("utf-8", errors="replace"))
        hasher.update(b"\0")
        hasher.update(str(generated_files[path]).encode("utf-8", errors="replace"))
        hasher.update(b"\0")
    return hasher.hexdigest()


def _failure_output_signature(output: str) -> str:
    """Build a normalized signature of failing lines to detect stagnant identical retries."""
    from swainiti.stages.qa import build_qa_failure_signature

    return build_qa_failure_signature(output)


def _resolve_max_qa_attempts(ctx: Context) -> int:
    """Resolve QA attempt budget: 7 for COMPLEX tasks (default), 5 for SIMPLE/MEDIUM."""
    explicit = ctx.state.get("max_qa_attempts")
    if explicit is not None:
        return max(1, int(explicit))
    base_attempts = max(1, int(config.QA_MAX_ATTEMPTS))
    complexity = str(ctx.state.get("complexity") or "").strip().upper()
    env_override = os.environ.get("SWAINITI_QA_MAX_ATTEMPTS", "").strip()
    if complexity == "COMPLEX" and not env_override and base_attempts == 5:
        return max(base_attempts, int(getattr(config, "QA_COMPLEX_MAX_ATTEMPTS", 7)))
    return base_attempts


def _is_catastrophic_qa_regression(
    *,
    best_score: Tuple[int, int, int, int],
    best_tests_run: int,
    cur_score: Tuple[int, int, int, int],
    cur_tests_run: int,
    prev_sig: str,
    cur_sig: str,
) -> bool:
    """Return True only when a QA fix causes a catastrophic regression that warrants rollback.

    Preserves forward progress when compilation, build, and test discovery remain intact,
    the normalized failure signature changed, and at least 50% of passing tests still pass.
    """
    best_compiled, best_built, best_passed, _ = best_score
    cur_compiled, cur_built, cur_passed, _ = cur_score

    if (best_compiled == 1 and cur_compiled == 0) or (best_built == 1 and cur_built == 0):
        return True
    if best_tests_run > 0 and cur_tests_run == 0:
        return True
    if cur_passed < best_passed:
        if cur_sig == prev_sig:
            return True
        if cur_passed < max(1, best_passed // 2):
            return True
    return False


def _apply_qa_regression_guard(
    ctx: Context,
    rt: _WorkflowRuntime,
    tc: TaskContext,
    *,
    test_result: Any,
    generated_files: Dict[str, str],
    repo_files_content: Dict[str, str],
    diagnosis: Optional[Dict[str, Any]],
    current_output: str,
    verdict: str,
) -> Tuple[Optional[Dict[str, Any]], str, str]:
    """Revert staged files on catastrophic QA regression; detect stagnant retries."""
    if test_result is None:
        return diagnosis, current_output, verdict

    cur_score = _qa_result_score(test_result)
    cur_tests_run = int(getattr(test_result, "tests_run", 0) or 0)
    cur_sig = _failure_output_signature(current_output)
    best_score_raw = ctx.state.get("qa_best_score")
    best_files_raw = ctx.state.get("qa_best_files")
    has_best = (
        isinstance(best_score_raw, (list, tuple))
        and len(best_score_raw) == 4
        and isinstance(best_files_raw, dict)
        and bool(best_files_raw)
    )
    regressed = False
    if has_best:
        best_tuple_check = (
            int(best_score_raw[0]),
            int(best_score_raw[1]),
            int(best_score_raw[2]),
            int(best_score_raw[3]),
        )
        default_best_tests_run = best_tuple_check[2] + (-best_tuple_check[3])
        best_tests_run = int(ctx.state.get("qa_best_tests_run", default_best_tests_run) or 0)
        prev_best_sig = _failure_output_signature(
            str(ctx.state.get("qa_best_output") or ctx.state.get("qa_last_output") or "")
        )
        regressed = _is_catastrophic_qa_regression(
            best_score=best_tuple_check,
            best_tests_run=best_tests_run,
            cur_score=cur_score,
            cur_tests_run=cur_tests_run,
            prev_sig=prev_best_sig,
            cur_sig=cur_sig,
        )
    if not regressed:
        ctx.state["qa_coder_regressions"] = 0
        ctx.state["qa_best_score"] = list(cur_score)
        ctx.state["qa_best_tests_run"] = cur_tests_run
        ctx.state["qa_best_files"] = dict(generated_files)
        ctx.state["qa_best_diagnosis"] = dict(diagnosis or {})
        ctx.state["qa_best_output"] = current_output

        # Stagnation guard: if repeated CODER attempts produce the exact same test failure
        # signature with zero score improvement, hand off to QA to inspect/fix test setup.
        target = str((diagnosis or {}).get("target") or "CODER").upper()
        prev_sig = str(ctx.state.get("qa_last_coder_failure_sig") or "")
        if verdict == "fix_code" and target == "CODER" and cur_sig:
            if cur_sig == prev_sig:
                stagnant = int(ctx.state.get("qa_stagnant_coder_attempts", 0)) + 1
            else:
                stagnant = 1
            ctx.state["qa_last_coder_failure_sig"] = cur_sig
            ctx.state["qa_stagnant_coder_attempts"] = stagnant
            if (
                stagnant >= 2
                and getattr(test_result, "compiled", True)
                and getattr(test_result, "built", True)
            ):
                handoff_diag: Dict[str, Any] = dict(diagnosis or {})
                prev_instr = str(handoff_diag.get("fix_instructions") or "").strip()
                handoff_diag["target"] = "QA"
                handoff_diag["fix_instructions"] = (
                    "STAGNATION HANDOFF: Repeated Coder fixes left the exact same test failure "
                    "unchanged. Inspect BOTH the failing test setup/assertions AND the actual "
                    "production source code (e.g., whether tests invoke HTTP handlers directly "
                    "without router path parameters or assert outdated expectations) and fix "
                    "the failing test file(s) in-place.\n\n" + prev_instr
                ).strip()
                ctx.state["qa_stagnant_coder_attempts"] = 0
                return handoff_diag, current_output, "fix_tests"
        else:
            ctx.state["qa_stagnant_coder_attempts"] = 0
            ctx.state["qa_last_coder_failure_sig"] = ""
        return diagnosis, current_output, verdict

    best_tuple = tuple(int(x) for x in best_score_raw)
    best_snapshot = {str(k): str(v) for k, v in best_files_raw.items()}
    console.print(
        "[bold yellow]QA fix regressed test results — reverting to best snapshot "
        f"(passed={best_tuple[2]}, broken={-best_tuple[3]}) before next retry.[/bold yellow]"
    )
    generated_files.clear()
    generated_files.update(best_snapshot)
    rt.orchestrator.workspace.flush_to_staging(tc.task_name, best_snapshot, prune_stale=True)
    ctx.state["generated_files"] = generated_files
    ctx.state["file_blocks"] = rt.orchestrator.workspace.compute_file_blocks(
        generated_files, repo_files_content
    )

    best_diag = ctx.state.get("qa_best_diagnosis")
    reverted_diag: Dict[str, Any] = (
        dict(best_diag) if isinstance(best_diag, dict) and best_diag else dict(diagnosis or {})
    )
    best_out = str(ctx.state.get("qa_best_output") or "")
    effective_output = best_out or current_output
    prev_instr = str(reverted_diag.get("fix_instructions") or "").strip()
    regression_note = (
        "REGRESSION WARNING: Your previous edit broke working tests "
        f"(regressed from {best_tuple[2]} passing / {-best_tuple[3]} broken to "
        f"{cur_score[2]} passing / {-cur_score[3]} broken) and was REVERTED. "
        "Make ONLY minimal, targeted fixes to the failing logic without altering "
        "working modules, method names, or constructor signatures."
    )
    reverted_diag["fix_instructions"] = (
        f"{regression_note}\n\n{prev_instr}" if prev_instr else regression_note
    )

    target = str(reverted_diag.get("target") or "CODER").upper()
    # First regression retries CODER with a warning; a second hands off to QA so buggy test
    # assertions cannot trap CODER in an infinite revert loop.
    if target == "CODER" and best_tuple[2] > 0:
        coder_regressions = int(ctx.state.get("qa_coder_regressions", 0)) + 1
        ctx.state["qa_coder_regressions"] = coder_regressions
        if coder_regressions >= 2:
            target = "QA"
            reverted_diag["target"] = "QA"
            reverted_diag["fix_instructions"] = (
                "REGRESSION HANDOFF: Repeated Coder changes broke working tests "
                f"(regressed from {best_tuple[2]} passing / {-best_tuple[3]} broken to "
                f"{cur_score[2]} passing / {-cur_score[3]} broken) and were REVERTED. "
                "Inspect the failing test assertion(s) and imports against the actual "
                "production source code and user task requirements; if the test "
                "expectation or import path is wrong, fix the test file in-place.\n\n" + prev_instr
            ).strip()

    return reverted_diag, effective_output, ("fix_tests" if target == "QA" else "fix_code")


@node(name="qa_test")
def qa_test_node(ctx: Context):
    """Stage 2c: Mandatory QA compile, build & automated test gate before Reviewer engages."""
    rt = _get_or_create_runtime(ctx)
    tc = _load_task_context(ctx, rt)
    plan = str(ctx.state.get("plan") or "")
    spec = str(ctx.state.get("spec") or plan)
    generated_files: Dict[str, str] = dict(ctx.state.get("generated_files") or {})
    repo_files_content: Dict[str, str] = dict(ctx.state.get("repo_files_content") or {})
    qa_attempt = int(ctx.state.get("qa_attempt", 0))
    max_qa_attempts = _resolve_max_qa_attempts(ctx)
    qa_feedback = str(ctx.state.get("qa_feedback") or "")
    allow_pre_rev = bool(ctx.state.get("qa_allow_pre_revision", True))
    _, client = _ensure_model_client(ctx, rt)

    with trace_node_span(
        "swainiti.node.qa_test",
        {"swainiti.task_name": tc.task_name, "swainiti.attempt": qa_attempt + 1},
    ):
        skip_to_stage = str(ctx.state.get("skip_to_stage") or "").strip().lower()
        if skip_to_stage == "review" and generated_files:
            ctx.state["skip_to_stage"] = ""
            _sync_checkpoint(ctx, rt, stage="qa_passed", tc=tc)
            yield Event(
                actions=EventActions(route="passed"),
                output={"stage": "qa_skipped_to_review", "attempt": qa_attempt},
            )
            return

        with (
            tc.track_stage("stage_2_coding_qa"),
            tc.track_attempt(
                "qa_gate", qa_attempt + 1, workflow_stage="stage_2_coding_qa", agent="QAEngineer"
            ) as qa_tracker,
            bind_task_context(tc),
        ):
            if qa_attempt == 0:
                rt.orchestrator.display.show_step_header(
                    "Step 2.5: QA Engineer Build & Test Gate...",
                    subtitle="Writing tests and verifying compile, build, and automated tests before review",
                )

            deleted_files: List[str] = list(ctx.state.get("deleted_files") or [])
            prior_attempts: List[Dict[str, Any]] = list(ctx.state.get("qa_attempt_history") or [])
            verdict, test_result, diagnosis, updated_files = rt.qa_stage.run_qa_gate_step(
                task_description=tc.task,
                spec=spec,
                generated_files=generated_files,
                client=client,
                task_context=tc,
                model_override=ctx.state.get("model_override"),
                attempt=qa_attempt + 1,
                qa_feedback=qa_feedback,
                allow_code_revision_before_run=allow_pre_rev,
                deleted_files=deleted_files,
                prior_attempts=prior_attempts,
            )
            qa_tracker.status = verdict
            if test_result is not None:
                qa_tracker.tool_duration_seconds = float(
                    getattr(test_result, "duration_seconds", 0.0) or 0.0
                )
                qa_tracker.details = {
                    "tests_run": int(getattr(test_result, "tests_run", 0) or 0),
                    "failures": int(getattr(test_result, "failures", 0) or 0),
                    "errors": int(getattr(test_result, "errors", 0) or 0),
                }
        ctx.state["qa_feedback"] = ""
        ctx.state["qa_allow_pre_revision"] = False

        if updated_files:
            ctx.state["file_blocks"] = rt.orchestrator.workspace.compute_file_blocks(
                generated_files, repo_files_content
            )

        ctx.state["generated_files"] = generated_files
        if test_result is not None:
            ctx.state["qa_report"] = test_result.to_dict()
        _save_task_context(ctx, tc)
        _sync_checkpoint(
            ctx,
            rt,
            stage="qa_passed" if verdict == "passed" else "qa_verification",
            tc=tc,
        )

        if verdict == "passed":
            console.print(
                "[bold green]QA Gate PASSED: code compiles, builds, and all tests pass! Advancing to Reviewer.[/bold green]"
            )
            _emit_stage_progress(
                rt,
                "qa",
                "completed",
                f"Passed ({test_result.tests_run if test_result else 0} test(s))",
            )
            _update_store(
                rt,
                ctx.state.get("task_id"),
                stage="qa_passed",
                generated_files=list(generated_files.keys()),
                qa_report=tc.qa_report or None,
            )
            yield Event(
                actions=EventActions(route="passed"),
                output={
                    "stage": "qa_passed",
                    "attempt": qa_attempt + 1,
                    "tests_run": test_result.tests_run if test_result else 0,
                },
            )
            return

        if qa_attempt >= max_qa_attempts - 1:
            console.print(
                "[bold red]QA Gate FAILED after maximum attempts. Reviewer will NOT be engaged and changes remain in staging.[/bold red]"
            )
            fail_summary = test_result.summary if test_result else "QA gate failed"
            _emit_event(
                rt,
                "blocker",
                "QA Gate Blocked Promotion",
                fail_summary[:240],
                impact="Reviewer skipped; changes remain safely in staging.",
            )
            _emit_stage_progress(rt, "qa", "failed", fail_summary[:180])
            _emit_stage_progress(rt, "review", "skipped", "Skipped because QA gate failed")
            ctx.state["qa_failed"] = True
            ctx.state["is_approved"] = False
            ctx.state["qa_diagnosis"] = diagnosis or {}
            _update_store(
                rt,
                ctx.state.get("task_id"),
                stage="qa_failed",
                generated_files=list(generated_files.keys()),
                qa_report=tc.qa_report or None,
            )
            yield Event(
                actions=EventActions(route="qa_failed"),
                output={
                    "stage": "qa_failed",
                    "attempt": qa_attempt + 1,
                    "summary": test_result.summary if test_result else "QA gate failed",
                },
            )
            return

        current_output = (
            f"{test_result.stdout}\n{test_result.stderr}".strip() if test_result is not None else ""
        )
        diagnosis, current_output, verdict = _apply_qa_regression_guard(
            ctx,
            rt,
            tc,
            test_result=test_result,
            generated_files=generated_files,
            repo_files_content=repo_files_content,
            diagnosis=diagnosis,
            current_output=current_output,
            verdict=verdict,
        )

        ctx.state["qa_attempt"] = qa_attempt + 1
        ctx.state["qa_diagnosis"] = diagnosis or {}
        ctx.state["qa_last_output"] = current_output
        _emit_event(
            rt,
            "retry",
            "QA Gate Retry",
            str(
                (diagnosis or {}).get("root_cause")
                or (test_result.summary if test_result else "QA check failed")
            )[:240],
            impact=(
                "Updating automated tests before re-running QA."
                if verdict == "fix_tests"
                else "Sending targeted fix instructions to Coder before re-running QA."
            ),
            attempt=qa_attempt + 1,
            max_attempts=max_qa_attempts,
        )
        prior_attempts.append(
            {
                "attempt": qa_attempt + 1,
                "target": str((diagnosis or {}).get("target") or "CODER").upper(),
                "root_cause": str((diagnosis or {}).get("root_cause") or "")[:300],
                "summary": str(test_result.summary if test_result else "")[:200],
                "tests_run": int(test_result.tests_run) if test_result else 0,
                "failures": int(test_result.failures) if test_result else 0,
                "errors": int(test_result.errors) if test_result else 0,
                "failure_excerpt": _failure_output_signature(current_output)[:500],
            }
        )
        ctx.state["qa_attempt_history"] = prior_attempts[-max_qa_attempts:]

        if verdict == "fix_tests":
            raw_fix = str(
                (diagnosis or {}).get("fix_instructions")
                or (test_result.summary if test_result else "Fix failing automated tests.")
            )
            ctx.state["qa_feedback"] = _format_qa_feedback(raw_fix, current_output)
            yield Event(
                actions=EventActions(route="fix_tests"),
                output={"stage": "qa_fix_tests", "attempt": qa_attempt + 1},
            )
            return

        if str((diagnosis or {}).get("target") or "").upper() == "BOTH":
            raw_fix = str((diagnosis or {}).get("fix_instructions") or "")
            ctx.state["qa_feedback"] = _format_qa_feedback(raw_fix, current_output)
        yield Event(
            actions=EventActions(route="fix_code"),
            output={"stage": "qa_fix_code", "attempt": qa_attempt + 1},
        )


@node(name="qa_fix_tests")
def qa_fix_tests_node(ctx: Context):
    """Stage 2d: Pass QA test-fix feedback cleanly back into qa_test_node."""
    tc = _load_task_context(ctx, _get_or_create_runtime(ctx))
    with trace_node_span("swainiti.node.qa_fix_tests", {"swainiti.task_name": tc.task_name}):
        console.print(
            "[bold yellow]QA Engineer is revising automated tests based on failure diagnosis...[/bold yellow]"
        )
        return {"stage": "qa_revising_tests"}


@node(name="coder_qa_fix")
def coder_qa_fix_node(ctx: Context):
    """Stage 2e: Nudge Coder to fix compile, build, test, or testability issues flagged by QA."""
    rt = _get_or_create_runtime(ctx)
    tc = _load_task_context(ctx, rt)
    plan = str(ctx.state.get("plan") or "")
    spec = str(ctx.state.get("spec") or plan)
    coder_type = str(ctx.state.get("coder_type") or "SIMPLE")
    generated_files: Dict[str, str] = dict(ctx.state.get("generated_files") or {})
    deleted_files: List[str] = list(ctx.state.get("deleted_files") or [])
    file_blocks: Dict[str, Any] = dict(ctx.state.get("file_blocks") or {})
    repo_files_content: Dict[str, str] = dict(ctx.state.get("repo_files_content") or {})
    diagnosis: Dict[str, Any] = dict(ctx.state.get("qa_diagnosis") or {})
    last_output = str(ctx.state.get("qa_last_output") or "")
    model_name, client = _ensure_model_client(ctx, rt)

    with trace_node_span("swainiti.node.coder_qa_fix", {"swainiti.task_name": tc.task_name}):
        qa_fix_attempt = max(1, int(ctx.state.get("qa_attempt", 1)))
        with (
            tc.track_stage("stage_2_coding_qa"),
            tc.track_attempt(
                "coder_qa_fix",
                qa_fix_attempt,
                workflow_stage="stage_2_coding_qa",
                agent="SimpleCoder" if coder_type == "SIMPLE" else "SpecCoder",
            ) as fix_tracker,
            bind_task_context(tc),
        ):
            effective_task = format_bootstrap_task_description(
                tc.task,
                tc.bootstrap_config,
                include_root_layout=bool(tc.bootstrap_config),
                task_context=tc,
                role="code",
            )
            nudge_prompt = build_qa_code_fix_nudge(diagnosis, last_output)
            compact_spec = spec[:1800] if len(spec) > 1800 else spec
            is_scope_update = "test scope" in str(diagnosis.get("root_cause") or "").lower()
            updated_blocks = rt.coding_stage.nudge_coder(
                coder_type=coder_type,
                task_description=effective_task,
                plan=plan[:1500] if len(plan) > 1500 else plan,
                spec=compact_spec,
                generated_files=generated_files,
                file_blocks=file_blocks,
                repo_files_content=repo_files_content,
                feedback_text=nudge_prompt,
                nudge_prompt=nudge_prompt,
                client=client,
                model_name=model_name,
                task_context=tc,
                banner="[bold yellow]QA Engineer requested source code fixes — nudging Coder Agent...[/bold yellow]",
                spinner_text="[bold yellow]Coder Agent is fixing QA build/test failures...",
                summary_label="fix QA build/test failures",
                exclude_test_files=not is_scope_update,
                attempt=qa_fix_attempt,
                deleted_files=deleted_files,
            )
            fix_tracker.status = "completed"
        ctx.state["file_blocks"] = updated_blocks
        ctx.state["generated_files"] = generated_files
        ctx.state["deleted_files"] = deleted_files
        _save_task_context(ctx, tc)
        _sync_checkpoint(ctx, rt, stage="qa_verification", tc=tc)
        return {"stage": "qa_code_fixed", "files": sorted(generated_files.keys())}


@node(name="stage_pre_review")
def stage_pre_review_node(ctx: Context):
    """Stage 3a: Persist staged code changes in .swainiti/<task>/staging before review."""
    rt = _get_or_create_runtime(ctx)
    tc = _load_task_context(ctx, rt)
    generated_files: Dict[str, str] = dict(ctx.state.get("generated_files") or {})
    file_blocks: Dict[str, Any] = dict(ctx.state.get("file_blocks") or {})

    with trace_node_span("swainiti.node.stage_pre_review", {"swainiti.task_name": tc.task_name}):
        rt.review_stage.persist_pre_review(
            generated_files=generated_files,
            file_blocks=file_blocks,
            task_context=tc,
        )
        rt.orchestrator.display.show_step_header(
            "Step 3: Reviewer Agent starting...",
            subtitle="Reviewing modified file and line blocks...",
        )
        _save_task_context(ctx, tc)
        _sync_checkpoint(ctx, rt, stage="staged", tc=tc)
        return {"stage": "staged", "files": sorted(generated_files.keys())}


@node(name="reviewer")
def reviewer_node(ctx: Context):
    """Stage 3b: Audit staged diffs; route 'revise' to coder_revision or 'done' to promote."""
    rt = _get_or_create_runtime(ctx)
    tc = _load_task_context(ctx, rt)
    spec = str(ctx.state.get("spec") or ctx.state.get("plan") or "")
    generated_files: Dict[str, str] = dict(ctx.state.get("generated_files") or {})
    file_blocks: Dict[str, Any] = dict(ctx.state.get("file_blocks") or {})
    r_attempt = int(ctx.state.get("review_attempt", 0))
    max_attempts = int(ctx.state.get("max_review_attempts", MAX_REVIEW_ATTEMPTS))
    model_name, client = _ensure_model_client(ctx, rt)

    with trace_node_span(
        "swainiti.node.reviewer",
        {"swainiti.task_name": tc.task_name, "swainiti.attempt": r_attempt + 1},
    ):
        with (
            tc.track_stage("stage_3_review"),
            tc.track_attempt(
                "review", r_attempt + 1, workflow_stage="stage_3_review", agent="Reviewer"
            ) as rev_tracker,
            bind_task_context(tc),
        ):
            console.print(
                f"[bold yellow]Running Reviewer Agent (Attempt {r_attempt + 1})...[/bold yellow]"
            )
            with console.status(
                "[bold yellow]Reviewer Agent is auditing the generated code line blocks...",
                spinner="dots",
            ):
                prior_disputes = [
                    DisputeResolution.from_dict(d)
                    for d in (ctx.state.get("review_disputes") or [])
                    if isinstance(d, dict)
                ]
                resolved_disputes_text = format_resolved_disputes_for_reviewer(prior_disputes)
                reviewer_kwargs: Dict[str, Any] = {
                    "client": client,
                    "task_description": tc.task,
                    "spec": spec,
                    "generated_files": generated_files,
                    "file_blocks": file_blocks,
                    "model_name": model_name,
                    "task_context": tc,
                }
                if resolved_disputes_text:
                    reviewer_kwargs["resolved_disputes"] = resolved_disputes_text
                reviewer_response, is_approved, reviewed_files = rt.review_stage.run_reviewer_step(
                    **reviewer_kwargs
                )
            rev_tracker.status = "approved" if is_approved else "revisions_requested"

        record_step_progress(
            rt.orchestrator,
            tc,
            "reviewer",
            "review",
            "APPROVED" if is_approved else "REVIEWED",
            "Approved" if is_approved else "Revisions requested",
            details={
                "approved": is_approved,
                "reviewed_files": list(reviewed_files.keys()) if reviewed_files else [],
            },
        )
        rt.orchestrator.display.show_review_report(reviewer_response, r_attempt + 1)

        if is_approved or r_attempt >= max_attempts - 1:
            if reviewed_files:
                generated_files.update(reviewed_files)
                rt.orchestrator.workspace.flush_to_staging(tc.task_name, reviewed_files)
            if is_approved:
                console.print("[bold green]Reviewer APPROVED the implementation![/bold green]")
            else:
                console.print(
                    "[bold red]Reached maximum review attempts. Proceeding with current code.[/bold red]"
                )
                _emit_event(
                    rt,
                    "blocker",
                    "Code Review Did Not Approve",
                    "Reached maximum review attempts without approval.",
                    impact="Changes remain safely in staging and were not promoted.",
                )
                _emit_stage_progress(rt, "review", "failed", "Maximum review attempts reached")
            ctx.state["generated_files"] = generated_files
            ctx.state["is_approved"] = bool(is_approved)
            _update_store(
                rt,
                ctx.state.get("task_id"),
                stage="reviewed",
                generated_files=list(generated_files.keys()),
            )
            _save_task_context(ctx, tc)
            _sync_checkpoint(ctx, rt, stage="reviewed", tc=tc)
            yield Event(
                actions=EventActions(route="done"),
                output={
                    "stage": "reviewed",
                    "approved": bool(is_approved),
                    "attempt": r_attempt + 1,
                },
            )
            return

        ctx.state["review_attempt"] = r_attempt + 1
        ctx.state["review_feedback"] = reviewer_response
        _emit_event(
            rt,
            "retry",
            "Code Review Revision",
            "Reviewer requested changes before promotion.",
            impact="Applying fixes and re-running QA verification.",
            attempt=r_attempt + 1,
            max_attempts=max_attempts,
        )
        _save_task_context(ctx, tc)
        yield Event(
            actions=EventActions(route="revise"),
            output={"stage": "review_revise", "attempt": r_attempt + 1},
        )


@node(name="coder_revision")
def coder_revision_node(ctx: Context):
    """Stage 3c: Apply Reviewer-requested corrections via delta context before re-review."""
    rt = _get_or_create_runtime(ctx)
    tc = _load_task_context(ctx, rt)
    plan = str(ctx.state.get("plan") or "")
    spec = str(ctx.state.get("spec") or plan)
    coder_type = str(ctx.state.get("coder_type") or "SIMPLE")
    generated_files: Dict[str, str] = dict(ctx.state.get("generated_files") or {})
    deleted_files: List[str] = list(ctx.state.get("deleted_files") or [])
    file_blocks: Dict[str, Any] = dict(ctx.state.get("file_blocks") or {})
    repo_files_content: Dict[str, str] = dict(ctx.state.get("repo_files_content") or {})
    reviewer_response = str(ctx.state.get("review_feedback") or "")
    model_name, client = _ensure_model_client(ctx, rt)

    with trace_node_span("swainiti.node.coder_revision", {"swainiti.task_name": tc.task_name}):
        rev_attempt = max(1, int(ctx.state.get("review_attempt", 1)))
        with (
            tc.track_stage("stage_3_review"),
            tc.track_attempt(
                "coder_revision",
                rev_attempt,
                workflow_stage="stage_3_review",
                agent="SimpleCoder" if coder_type == "SIMPLE" else "SpecCoder",
            ) as rev_fix_tracker,
            bind_task_context(tc),
        ):
            effective_task = format_bootstrap_task_description(
                tc.task,
                tc.bootstrap_config,
                include_root_layout=bool(tc.bootstrap_config),
                task_context=tc,
                role="code",
            )
            updated_blocks = rt.coding_stage.nudge_coder(
                coder_type=coder_type,
                task_description=effective_task,
                plan=plan,
                spec=spec,
                generated_files=generated_files,
                file_blocks=file_blocks,
                repo_files_content=repo_files_content,
                feedback_text=reviewer_response,
                nudge_prompt=build_review_revision_nudge(reviewer_response),
                client=client,
                model_name=model_name,
                task_context=tc,
                banner="[bold yellow]Nudging Coder Agent to address Reviewer concerns...[/bold yellow]",
                spinner_text="[bold yellow]Coder Agent is applying corrections...",
                summary_label="address Reviewer concerns",
                attempt=rev_attempt,
                deleted_files=deleted_files,
            )
            rev_fix_tracker.status = "completed"

            # Resolve any structured [REBUTTAL] blocks emitted by Coder alongside its fixes
            raw_coder_resp = str(getattr(rt.coding_stage, "last_coder_response", "") or "")
            rebuttals = parse_review_rebuttals(raw_coder_resp)
            new_resolutions: List[DisputeResolution] = []
            if rebuttals:
                from swainiti.agents.coder import SimpleCoderAgent, SpecCoderAgent
                from swainiti.agents.researcher import ResearcherAgent
                from swainiti.agents.reviewer import ReviewerAgent
                from swainiti.stages.common import _get_orch_attr

                coder_cls = (
                    _get_orch_attr("SimpleCoderAgent", SimpleCoderAgent)
                    if coder_type == "SIMPLE"
                    else _get_orch_attr("SpecCoderAgent", SpecCoderAgent)
                )
                rev_cls = _get_orch_attr("ReviewerAgent", ReviewerAgent)
                res_cls = _get_orch_attr("ResearcherAgent", ResearcherAgent)
                debate_coder = coder_cls(
                    "SimpleCoder" if coder_type == "SIMPLE" else "SpecCoder",
                    client,
                    repo_path=rt.orchestrator.repo_path,
                    allowed_directory=rt.orchestrator.allowed_directory,
                )
                debate_reviewer = rev_cls(
                    client,
                    repo_path=rt.orchestrator.repo_path,
                    allowed_directory=rt.orchestrator.allowed_directory,
                )
                debate_researcher = res_cls(
                    client,
                    repo_path=rt.orchestrator.repo_path,
                    allowed_directory=rt.orchestrator.allowed_directory,
                )
                for reb in rebuttals:
                    res = resolve_single_dispute(
                        reb,
                        coder_agent=debate_coder,
                        reviewer_agent=debate_reviewer,
                        researcher_agent=debate_researcher,
                        task_description=effective_task,
                        generated_files=generated_files,
                        qa_report=tc.qa_report or None,
                        tech_context=tc.tech_context or None,
                        task_name=tc.task_name,
                    )
                    if res.needs_user_decision and not bool(ctx.state.get("interactive", True)):
                        res.outcome = "UNRESOLVED_NON_INTERACTIVE"
                        res.summary = (
                            f"{res.summary} (Non-interactive mode: recorded unresolved without guessing.)"
                        ).strip()
                    new_resolutions.append(res)

                existing_disputes = list(ctx.state.get("review_disputes") or [])
                existing_disputes.extend(r.to_dict() for r in new_resolutions)
                ctx.state["review_disputes"] = existing_disputes
                tc.review_disputes = list(existing_disputes)
                if tc.task_name and not config.SANDBOX_READ_ONLY:
                    rt.orchestrator.workspace.record_task_progress(
                        tc.task_name,
                        "review_rebuttal",
                        {
                            "status": "RESOLVED"
                            if not any(r.needs_user_decision for r in new_resolutions)
                            else "AWAITING_USER",
                            "disputes": [r.to_dict() for r in new_resolutions],
                        },
                        task_description=tc.task,
                    )

            pending_hitl = [r for r in new_resolutions if r.needs_user_decision]
            if pending_hitl:
                ctx.state["file_blocks"] = updated_blocks
                ctx.state["generated_files"] = generated_files
                ctx.state["deleted_files"] = deleted_files
                ctx.state["pending_review_disputes"] = [r.to_dict() for r in pending_hitl]
                _save_task_context(ctx, tc)
                _sync_checkpoint(ctx, rt, stage="reviewed", tc=tc)
                yield Event(
                    actions=EventActions(route="hitl"),
                    output={"stage": "review_dispute_hitl", "pending": len(pending_hitl)},
                )
                return

            upheld_nudge = format_upheld_disputes_for_coder(new_resolutions)
            if upheld_nudge:
                updated_blocks = rt.coding_stage.nudge_coder(
                    coder_type=coder_type,
                    task_description=effective_task,
                    plan=plan,
                    spec=spec,
                    generated_files=generated_files,
                    file_blocks=updated_blocks,
                    repo_files_content=repo_files_content,
                    feedback_text=upheld_nudge,
                    nudge_prompt=upheld_nudge,
                    client=client,
                    model_name=model_name,
                    task_context=tc,
                    banner="[bold yellow]Applying fixes for upheld review findings...[/bold yellow]",
                    spinner_text="[bold yellow]Coder Agent is applying upheld review fixes...",
                    summary_label="apply upheld review findings",
                    attempt=rev_attempt + 1,
                    deleted_files=deleted_files,
                )

        ctx.state["file_blocks"] = updated_blocks
        ctx.state["generated_files"] = generated_files
        ctx.state["deleted_files"] = deleted_files
        # Reset QA attempt counter and best snapshot so Reviewer changes re-verify cleanly
        ctx.state["qa_attempt"] = 0
        ctx.state["qa_allow_pre_revision"] = False
        ctx.state["qa_best_score"] = None
        ctx.state["qa_best_files"] = None
        ctx.state["qa_best_diagnosis"] = None
        ctx.state["qa_best_output"] = ""
        ctx.state["qa_attempt_history"] = []
        ctx.state["qa_stagnant_coder_attempts"] = 0
        ctx.state["qa_last_coder_failure_sig"] = ""
        _save_task_context(ctx, tc)
        _sync_checkpoint(ctx, rt, stage="reviewed", tc=tc)
        yield Event(
            actions=EventActions(route="qa"),
            output={"stage": "revised", "files": sorted(generated_files.keys())},
        )


@node(name="review_dispute_hitl", rerun_on_resume=True)
def review_dispute_hitl_node(ctx: Context):
    """Stage 3c-HITL: Ask the user to settle an inconclusive Coder <-> Reviewer dispute."""
    rt = _get_or_create_runtime(ctx)
    tc = _load_task_context(ctx, rt)
    pending_raw: List[Dict[str, Any]] = list(ctx.state.get("pending_review_disputes") or [])
    if not pending_raw:
        return {"stage": "review_dispute_resolved"}

    dispute = DisputeResolution.from_dict(pending_raw[0])
    resume_ans = _extract_resume_text(ctx)
    if resume_ans is not None:
        resolved = apply_user_dispute_decision(dispute, resume_ans)
        all_disputes: List[Dict[str, Any]] = list(ctx.state.get("review_disputes") or [])
        replaced = False
        for idx, item in enumerate(all_disputes):
            if (
                isinstance(item, dict)
                and item.get("topic") == resolved.topic
                and item.get("outcome") == "NEEDS_USER_DECISION"
            ):
                all_disputes[idx] = resolved.to_dict()
                replaced = True
                break
        if not replaced:
            all_disputes.append(resolved.to_dict())
        ctx.state["review_disputes"] = all_disputes
        tc.review_disputes = list(all_disputes)
        ctx.state["pending_review_disputes"] = pending_raw[1:]

        if tc.task_name and not config.SANDBOX_READ_ONLY:
            rt.orchestrator.workspace.record_task_progress(
                tc.task_name,
                "review_rebuttal_user_decision",
                {
                    "status": resolved.outcome,
                    "topic": resolved.topic,
                    "user_guidance": resolved.user_guidance,
                    "summary": resolved.summary,
                },
                task_description=tc.task,
            )

        upheld_nudge = format_upheld_disputes_for_coder([resolved])
        if upheld_nudge:
            plan = str(ctx.state.get("plan") or "")
            spec = str(ctx.state.get("spec") or plan)
            coder_type = str(ctx.state.get("coder_type") or "SIMPLE")
            generated_files: Dict[str, str] = dict(ctx.state.get("generated_files") or {})
            deleted_files: List[str] = list(ctx.state.get("deleted_files") or [])
            file_blocks: Dict[str, Any] = dict(ctx.state.get("file_blocks") or {})
            repo_files_content: Dict[str, str] = dict(ctx.state.get("repo_files_content") or {})
            model_name, client = _ensure_model_client(ctx, rt)
            with tc.track_stage("stage_3_review"), bind_task_context(tc):
                updated_blocks = rt.coding_stage.nudge_coder(
                    coder_type=coder_type,
                    task_description=format_bootstrap_task_description(
                        tc.task,
                        tc.bootstrap_config,
                        include_root_layout=bool(tc.bootstrap_config),
                        task_context=tc,
                        role="code",
                    ),
                    plan=plan,
                    spec=spec,
                    generated_files=generated_files,
                    file_blocks=file_blocks,
                    repo_files_content=repo_files_content,
                    feedback_text=upheld_nudge,
                    nudge_prompt=upheld_nudge,
                    client=client,
                    model_name=model_name,
                    task_context=tc,
                    banner="[bold yellow]Applying user-directed fix for disputed review finding...[/bold yellow]",
                    spinner_text="[bold yellow]Coder Agent is applying user-directed fix...",
                    summary_label="apply user review decision",
                    attempt=max(1, int(ctx.state.get("review_attempt", 1))) + 1,
                    deleted_files=deleted_files,
                )
            ctx.state["file_blocks"] = updated_blocks
            ctx.state["generated_files"] = generated_files
            ctx.state["deleted_files"] = deleted_files

        ctx.state["qa_attempt"] = 0
        ctx.state["qa_allow_pre_revision"] = False
        _save_task_context(ctx, tc)
        _sync_checkpoint(ctx, rt, stage="reviewed", tc=tc)
        return {"stage": "review_dispute_resolved", "outcome": resolved.outcome}

    sources_hint = (
        f" Sources checked: {', '.join(dispute.evidence_urls[:3])}."
        if dispute.evidence_urls
        else ""
    )
    yield RequestInput(
        message=(
            f"Coder and Reviewer could not agree on '{dispute.topic}' after {dispute.rounds_used} "
            f"round(s), and Researcher found no conclusive official guidance.{sources_hint}\n"
            f"Finding: {dispute.finding}\n"
            f"Coder rebuttal: {dispute.coder_reason}\n"
            "Enter 'withdraw' (keep Coder's code), 'uphold' (apply Reviewer's fix), "
            "or custom instructions:"
        ),
        payload={
            "kind": "review_dispute",
            "topic": dispute.topic,
            "finding": dispute.finding,
            "coder_reason": dispute.coder_reason,
            "evidence_urls": dispute.evidence_urls,
        },
        response_schema=None,
    )


@node(name="promote_and_finalize")
def promote_and_finalize_node(ctx: Context):
    """Stage 3d: Atomically promote approved staged files and finalize task records."""
    rt = _get_or_create_runtime(ctx)
    if ctx.state.get("permission_denied") or ctx.state.get("cancelled"):
        return str(ctx.state.get("final_summary") or "Workflow stopped.")

    tc = _load_task_context(ctx, rt)
    plan = str(ctx.state.get("plan") or "")
    generated_files: Dict[str, str] = dict(ctx.state.get("generated_files") or {})
    is_approved = bool(ctx.state.get("is_approved", False))
    task_id = ctx.state.get("task_id")

    with trace_node_span(
        "swainiti.node.promote_and_finalize",
        {
            "swainiti.task_name": tc.task_name,
            "swainiti.approved": is_approved,
            "swainiti.file_count": len(generated_files),
        },
    ):
        deleted_files: List[str] = list(ctx.state.get("deleted_files") or [])
        if is_approved:
            with tc.track_stage("stage_3_review"):
                if generated_files:
                    rt.orchestrator.workspace.flush_to_staging(
                        tc.task_name, generated_files, prune_stale=True
                    )
                _, promoted_records = rt.orchestrator.workspace.promote_staging_files(
                    tc.task_name,
                    sandbox_read_only=config.SANDBOX_READ_ONLY,
                    clean_staging=True,
                )
                if deleted_files:
                    _, delete_records = rt.orchestrator.workspace.apply_deletions(
                        deleted_files,
                        sandbox_read_only=config.SANDBOX_READ_ONLY,
                    )
                    promoted_records = list(promoted_records) + list(delete_records)
                if hasattr(rt.orchestrator.display, "show_promoted_files"):
                    rt.orchestrator.display.show_promoted_files(
                        promoted_records, rt.orchestrator.repo_path, config.SANDBOX_READ_ONLY
                    )
            rt.orchestrator.workspace.record_task_progress(
                tc.task_name,
                "code_promoted",
                {
                    "status": "PROMOTED" if not config.SANDBOX_READ_ONLY else "DRY_RUN",
                    "files": list(generated_files.keys()),
                    "context": tc.to_dict(),
                },
                task_description=tc.task,
            )
        else:
            fail_stage = "qa_failed" if ctx.state.get("qa_failed") else "revision_failed"
            rt.orchestrator.workspace.record_task_progress(
                tc.task_name,
                fail_stage,
                {
                    "status": "FAILED",
                    "files": list(generated_files.keys()),
                    "context": tc.to_dict(),
                },
                task_description=tc.task,
            )

        if hasattr(rt.orchestrator.display, "show_execution_summary"):
            rt.orchestrator.display.show_execution_summary(tc.execution_stats)

        final_status = (
            "completed"
            if is_approved
            else ("qa_failed" if ctx.state.get("qa_failed") else "revision_failed")
        )
        fail_reason = (
            ""
            if is_approved
            else (
                "QA Build & Test Gate failed; files remain in staging and were not promoted."
                if ctx.state.get("qa_failed")
                else "Code review did not approve changes; files remain in staging."
            )
        )
        if is_approved:
            _emit_stage_progress(
                rt,
                "review",
                "completed",
                (
                    f"Approved ({len(generated_files)} file(s) staged; dry-run)"
                    if config.SANDBOX_READ_ONLY
                    else f"Approved and promoted {len(generated_files)} file(s)"
                ),
            )
        if hasattr(rt.orchestrator.display, "show_completion_summary"):
            artifacts: Dict[str, str] = {}
            plan_art = str(ctx.state.get("plan_file") or "")
            spec_art = str(ctx.state.get("spec_file") or "")
            if plan_art:
                artifacts["plan"] = plan_art
            if spec_art and spec_art != plan_art:
                artifacts["spec"] = spec_art
            qa_rep = os.path.join(".swainiti", tc.task_name, "test_report.md")
            if os.path.exists(os.path.join(rt.orchestrator.repo_path, qa_rep)):
                artifacts["test_report"] = qa_rep
            rt.orchestrator.display.show_completion_summary(
                rt.progress.build_completion_summary(
                    final_status=final_status,
                    artifacts=artifacts,
                    files=list(generated_files.keys()),
                    execution_stats=tc.execution_stats,
                    is_dry_run=config.SANDBOX_READ_ONLY,
                    failure_reason=fail_reason,
                )
            )

        if is_approved:
            rt.orchestrator.display.show_task_completed(is_dry_run=config.SANDBOX_READ_ONLY)
        elif hasattr(rt.orchestrator.display, "show_task_failed"):
            rt.orchestrator.display.show_task_failed(fail_reason)
        files_list = ", ".join(generated_files.keys()) if generated_files else "None"
        _record_conversation_summary(rt.orchestrator, tc, plan, files_list, is_approved=is_approved)

        _update_store(
            rt,
            task_id,
            status=final_status,
            stage="completed" if is_approved else final_status,
            generated_files=list(generated_files.keys()),
        )
        if not is_approved and task_id and hasattr(rt.orchestrator.display, "show_resume_hint"):
            rt.orchestrator.display.show_resume_hint(
                format_resume_command(str(task_id), rt.orchestrator.repo_path),
                task_id=str(task_id),
                reason=f"Task stopped with status '{final_status}' (staged WIP preserved)",
            )
        ctx.state["status"] = final_status
        summary = f"Task '{tc.task_name}' finished with status={final_status}. Files: {files_list}."
        ctx.state["final_summary"] = summary
        return summary


def create_swainiti_workflow(name: str = "swainiti_workflow") -> Workflow:
    """Build Swainiti's ADK 2 graph Workflow with HITL gates and cyclic verification/review edges."""
    return Workflow(
        name=name,
        description=(
            "Swainiti multi-agent coding workflow built on Google ADK 2: "
            "Workspace HITL -> Classification & Model Routing -> Clarification -> "
            "Planning -> Spec & HITL Approval -> Coding/Verification Loop -> "
            "Staging & Review/Revision Loop -> Atomic Promotion."
        ),
        edges=[
            Edge(from_node=START, to_node=intake_permission_node),
            Edge(
                from_node=intake_permission_node,
                to_node=promote_and_finalize_node,
                route="denied",
            ),
            Edge(
                from_node=intake_permission_node,
                to_node=classify_and_route_node,
                route="approved",
            ),
            Edge(from_node=classify_and_route_node, to_node=clarify_node),
            Edge(from_node=clarify_node, to_node=plan_node),
            Edge(from_node=plan_node, to_node=coder_node, route="simple"),
            Edge(
                from_node=plan_node,
                to_node=plan_approval_hitl_node,
                route="await_plan_approval",
            ),
            Edge(
                from_node=plan_approval_hitl_node,
                to_node=coder_node,
                route="approved",
            ),
            Edge(
                from_node=plan_approval_hitl_node,
                to_node=promote_and_finalize_node,
                route="cancelled",
            ),
            Edge(from_node=plan_node, to_node=spec_node, route="needs_spec"),
            Edge(from_node=spec_node, to_node=spec_approval_hitl_node, route="await_approval"),
            Edge(from_node=spec_node, to_node=coder_node, route="approved"),
            Edge(
                from_node=spec_approval_hitl_node,
                to_node=promote_and_finalize_node,
                route="cancelled",
            ),
            Edge(from_node=spec_approval_hitl_node, to_node=coder_node, route="approved"),
            Edge(from_node=coder_node, to_node=verify_completion_node),
            Edge(from_node=verify_completion_node, to_node=coder_node, route="nudge"),
            Edge(from_node=verify_completion_node, to_node=qa_test_node, route="done"),
            Edge(from_node=qa_test_node, to_node=coder_qa_fix_node, route="fix_code"),
            Edge(from_node=coder_qa_fix_node, to_node=qa_test_node),
            Edge(from_node=qa_test_node, to_node=qa_fix_tests_node, route="fix_tests"),
            Edge(from_node=qa_fix_tests_node, to_node=qa_test_node),
            Edge(from_node=qa_test_node, to_node=stage_pre_review_node, route="passed"),
            Edge(
                from_node=qa_test_node,
                to_node=promote_and_finalize_node,
                route="qa_failed",
            ),
            Edge(from_node=stage_pre_review_node, to_node=reviewer_node),
            Edge(from_node=reviewer_node, to_node=coder_revision_node, route="revise"),
            Edge(
                from_node=coder_revision_node,
                to_node=review_dispute_hitl_node,
                route="hitl",
            ),
            Edge(from_node=coder_revision_node, to_node=qa_test_node, route="qa"),
            Edge(from_node=review_dispute_hitl_node, to_node=qa_test_node),
            Edge(from_node=reviewer_node, to_node=promote_and_finalize_node, route="done"),
        ],
    )
