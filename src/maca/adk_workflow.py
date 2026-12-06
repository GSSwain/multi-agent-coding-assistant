"""ADK 2.x graph workflow coordinating MACA's multi-agent coding stages and HITL flows."""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from google.adk.agents.context import Context
from google.adk.events import Event, EventActions
from google.adk.events.request_input import RequestInput
from google.adk.workflow import START, Edge, Workflow, node

from maca import maca_config as config
from maca.context import TaskContext
from maca.models.router import ModelRouter
from maca.permissions import grant_workspace_permission, has_workspace_permission
from maca.rich_compat import Console
from maca.stages.coding import CodingStage
from maca.stages.common import (
    build_missing_steps_nudge,
    build_review_revision_nudge,
    build_verify_task_description,
    format_bootstrap_task_description,
    record_step_progress,
    resolve_task_artifact_path,
)
from maca.stages.planning import PlanningStage
from maca.stages.review import ReviewStage
from maca.task_dag import parse_spec_subtasks
from maca.telemetry import trace_node_span

console = Console()

MAX_VERIFICATION_ATTEMPTS = 10
MAX_REVIEW_ATTEMPTS = 10

_APPROVAL_TOKENS = frozenset({"y", "yes", "true", "approve", "approved"})
_CANCEL_TOKENS = frozenset({"/cancel", "cancel", "reject", "rejected", "n"})
_RESUME_CONTEXT_FIELDS = (
    "bootstrap_config",
    "tech_context",
    "model_coverage",
    "version_examples",
)


@dataclass
class _WorkflowRuntime:
    """In-process runtime handles kept outside JSON-serialized ADK session state."""

    orchestrator: Any
    planning_stage: PlanningStage
    coding_stage: CodingStage
    review_stage: ReviewStage
    client: Any = None
    model_name: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)


_RUNTIME_REGISTRY: Dict[str, _WorkflowRuntime] = {}


def register_workflow_runtime(
    orchestrator: Any,
    planning_stage: Optional[PlanningStage] = None,
    coding_stage: Optional[CodingStage] = None,
    review_stage: Optional[ReviewStage] = None,
) -> str:
    """Register an Orchestrator & stages for an ADK workflow invocation and return run_id."""
    run_id = uuid.uuid4().hex
    _RUNTIME_REGISTRY[run_id] = _WorkflowRuntime(
        orchestrator=orchestrator,
        planning_stage=planning_stage or PlanningStage(orchestrator),
        coding_stage=coding_stage or CodingStage(orchestrator),
        review_stage=review_stage or ReviewStage(orchestrator),
    )
    return run_id


def release_workflow_runtime(run_id: str) -> None:
    """Remove runtime handles after an invocation completes."""
    _RUNTIME_REGISTRY.pop(run_id, None)


def _get_or_create_runtime(ctx: Context) -> _WorkflowRuntime:
    run_id = str(ctx.state.get("maca_run_id") or "").strip()
    if run_id and run_id in _RUNTIME_REGISTRY:
        return _RUNTIME_REGISTRY[run_id]

    from maca.orchestrator import Orchestrator

    repo_path = str(
        ctx.state.get("repo_path") or os.environ.get("MACA_REPO_PATH") or os.getcwd()
    ).strip()
    allowed_dir = str(
        ctx.state.get("allowed_directory") or os.environ.get("MACA_ALLOWED_DIR") or "."
    ).strip()
    orch = Orchestrator(repo_path=repo_path, allowed_directory=allowed_dir)
    new_run_id = register_workflow_runtime(orch)
    ctx.state["maca_run_id"] = new_run_id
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
            "Reviewer Decision: REVISION_FAILED (Staged in .maca, not applied to repository)"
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
        "maca.node.intake_permission",
        {"maca.repo_path": repo_path, "maca.has_task": bool(task_description)},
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
                f"Do you grant MACA permission to access and modify files in {repo_path}? (y/n)"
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
        "maca.node.classify_and_route",
        {"maca.is_resume": is_resume, "maca.model_override": str(model_override or "auto")},
    ):
        header_title = f"[RESUMING] {task_description}" if is_resume else task_description
        rt.orchestrator.display.show_task_header(
            header_title, rt.orchestrator.repo_path, rt.orchestrator.allowed_directory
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

        if resuming_record and resuming_record.get("complexity"):
            complexity = str(resuming_record["complexity"])
            tc.complexity = complexity
            rt.orchestrator.display.show_complexity(complexity)
        else:
            complexity = rt.planning_stage.classify_task(task_description, tc)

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

    with trace_node_span("maca.node.clarify", {"maca.task_name": tc.task_name}):
        if is_resume and (os.path.exists(abs_plan_path) or tc.bootstrap_config or tc.tech_context):
            return {"stage": "clarify_skipped_resume"}

        model_name, client = _ensure_model_client(ctx, rt)
        bootstrap_config = rt.planning_stage.clarify_task(
            tc.task,
            tc,
            client=client,
            model_name=model_name,
            interactive=bool(ctx.state.get("interactive", True)),
        )
        if bootstrap_config or tc.tech_context:
            _update_store(
                rt,
                ctx.state.get("task_id"),
                stage="clarified" if bootstrap_config else "discovered",
                bootstrap_config=bootstrap_config or None,
                tech_context=tc.tech_context,
                model_coverage=tc.model_coverage,
                version_examples=tc.version_examples,
            )
        _save_task_context(ctx, tc)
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
        "maca.node.plan", {"maca.task_name": tc.task_name, "maca.complexity": complexity}
    ):
        if is_resume and os.path.exists(abs_plan_path):
            rt.orchestrator.display.show_step_header(
                "Step 1: Resuming with saved implementation plan...",
                plan_rel_path,
            )
            plan = rt.orchestrator.workspace.read_file(plan_rel_path)
            tc.plan = plan
            repo_files = [] if tc.bootstrap_config else rt.orchestrator.workspace.list_files()
        else:
            plan, repo_files = rt.planning_stage.plan_task(tc.task, tc, client, model_name)
            _update_store(rt, ctx.state.get("task_id"), stage="planned", plan_file=plan_rel_path)

        ctx.state["plan"] = plan
        ctx.state["plan_file"] = plan_rel_path
        ctx.state["repo_files"] = list(repo_files)

        if complexity == "SIMPLE":
            rt.orchestrator.display.show_step_header(
                "Step 1.5: Spec Agent skipped for SIMPLE task..."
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
            yield Event(
                actions=EventActions(route="simple"),
                output={"stage": "planned", "route": "simple", "plan_file": plan_rel_path},
            )
            return

        _save_task_context(ctx, tc)
        yield Event(
            actions=EventActions(route="needs_spec"),
            output={"stage": "planned", "route": "needs_spec", "plan_file": plan_rel_path},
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

    with trace_node_span("maca.node.spec", {"maca.task_name": tc.task_name}):
        if is_resume and os.path.exists(abs_spec_path):
            rt.orchestrator.display.show_step_header(
                "Step 1.5: Resuming with saved technical specification...",
                spec_rel_path,
            )
            spec = rt.orchestrator.workspace.read_file(spec_rel_path)
            tc.spec = spec
            ctx.state["spec"] = spec
            ctx.state["spec_file"] = spec_rel_path
            _save_task_context(ctx, tc)
            yield Event(
                actions=EventActions(route="approved"),
                output={"stage": "spec_resumed", "spec_file": spec_rel_path},
            )
            return

        spec, written_rel_path = rt.planning_stage.generate_spec(
            tc.task, plan, complexity, client, model_name, tc
        )
        ctx.state["spec"] = spec
        ctx.state["spec_file"] = written_rel_path
        _save_task_context(ctx, tc)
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
        ctx.state.get("spec_file") or os.path.join(".maca", tc.task_name, "spec.md")
    )

    with trace_node_span("maca.node.spec_approval_hitl", {"maca.spec_file": spec_rel_path}):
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
                ctx.state["cancelled"] = True
                ctx.state["status"] = "cancelled"
                ctx.state["final_summary"] = (
                    f"Task paused/cancelled during specification review ({spec_rel_path})."
                )
                _save_task_context(ctx, tc)
                yield Event(actions=EventActions(route="cancelled"))
                return

            updated_spec = rt.planning_stage.reload_approved_spec(
                spec_rel_path, tc, client=rt.client
            )
            if updated_spec is not None:
                ctx.state["spec"] = updated_spec
                tc.spec = updated_spec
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
            yield Event(actions=EventActions(route="approved"))
            return

        yield RequestInput(
            message=(
                f"Spec is ready for review at {spec_rel_path}. "
                "Modify it if needed. Press Enter to approve and continue, "
                "or type '/cancel' to abort"
            ),
            payload={"kind": "spec_approval", "spec_path": spec_rel_path},
            response_schema=None,
        )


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
        "maca.node.coder",
        {
            "maca.task_name": tc.task_name,
            "maca.coder_type": coder_type,
            "maca.is_nudge": bool(nudge_prompt),
        },
    ):
        repo_files_content: Dict[str, str] = dict(ctx.state.get("repo_files_content") or {})
        if not repo_files_content and not nudge_prompt:
            repo_files: List[str] = list(ctx.state.get("repo_files") or [])
            repo_files_content = rt.coding_stage.collect_repo_files_content(repo_files, plan, spec)
            ctx.state["repo_files_content"] = repo_files_content

        generated_files: Dict[str, str] = dict(ctx.state.get("generated_files") or {})
        file_blocks: Dict[str, Any] = dict(ctx.state.get("file_blocks") or {})
        effective_task = format_bootstrap_task_description(
            tc.task,
            tc.bootstrap_config,
            include_root_layout=bool(tc.bootstrap_config),
            task_context=tc,
            role="code",
        )

        if nudge_prompt:
            file_blocks = rt.coding_stage.nudge_coder(
                coder_type=coder_type,
                task_description=effective_task,
                plan=plan,
                spec=spec,
                generated_files=generated_files,
                file_blocks=file_blocks,
                repo_files_content=repo_files_content,
                feedback_text=str(ctx.state.get("verify_feedback") or ""),
                nudge_prompt=str(nudge_prompt),
                client=client,
                model_name=model_name,
                task_context=tc,
                banner="[bold yellow]Nudging Coder Agent to finish the task...[/bold yellow]",
                spinner_text="[bold yellow]Coder Agent is continuing implementation based on todo list...",
                summary_label="finish the task",
            )
            ctx.state["nudge_prompt"] = None
        else:
            subtasks = parse_spec_subtasks(spec, default_complexity=complexity)
            if subtasks:
                rt.orchestrator.display.show_step_header(
                    "Step 2: Executing Sub-Task Dependency DAG...",
                    subtitle=f"{len(subtasks)} sub-task(s) routed by per-task complexity",
                )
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
                )
                ctx.state["subtask_executions"] = list(tc.subtask_executions)
                _update_store(
                    rt,
                    ctx.state.get("task_id"),
                    stage="coding_dag",
                    subtask_executions=list(tc.subtask_executions),
                )
            else:
                coder_label = "SimpleCoder" if coder_type == "SIMPLE" else "SpecCoder"
                rt.orchestrator.display.show_step_header(f"Step 2: {coder_label} Agent starting...")
                with console.status(
                    f"[bold yellow]{coder_label} Agent is implementing the solution...",
                    spinner="dots",
                ):
                    generated_files, file_blocks, _ = rt.coding_stage.run_coder_step(
                        coder_type=coder_type,
                        task_description=effective_task,
                        plan=plan,
                        spec=spec,
                        repo_files_content=repo_files_content,
                        client=client,
                        model_name=model_name,
                        task_context=tc,
                    )
                if generated_files:
                    rt.orchestrator.workspace.flush_to_staging(tc.task_name, generated_files)
                tc.refresh_todo_status()
                tc.update_agent(
                    "coder",
                    completed=True,
                    summary=f"Generated {len(generated_files)} files",
                    details={"files": list(generated_files.keys()), "file_blocks": file_blocks},
                )

        ctx.state["generated_files"] = generated_files
        ctx.state["file_blocks"] = file_blocks
        ctx.state["coder_type"] = coder_type
        _save_task_context(ctx, tc)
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
        "maca.node.verify_completion",
        {"maca.task_name": tc.task_name, "maca.attempt": attempt + 1},
    ):
        console.print(
            f"[bold yellow]Checking if Coder completed all planned steps (Attempt {attempt + 1})...[/bold yellow]"
        )
        is_done, feedback = rt.orchestrator._is_coder_done(
            client,
            build_verify_task_description(tc, tc.task),
            spec,
            generated_files,
            task_name=tc.task_name,
            context=tc.to_dict(),
        )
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

        if is_done or attempt >= max_attempts - 1:
            if is_done:
                console.print(
                    "[bold green]Coder confirmed all planned tasks are complete![/bold green]"
                )
            else:
                console.print(
                    f"[bold red]Coder has NOT completed all steps. Feedback:[/bold red]\n{feedback}"
                )
                console.print(
                    "[bold red]Reached maximum coder nudge attempts. Proceeding to review.[/bold red]"
                )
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
        ctx.state["verify_attempt"] = attempt + 1
        ctx.state["verify_feedback"] = feedback
        ctx.state["nudge_prompt"] = build_missing_steps_nudge(feedback)
        yield Event(
            actions=EventActions(route="nudge"),
            output={"stage": "verify_nudge", "attempt": attempt + 1},
        )


@node(name="stage_pre_review")
def stage_pre_review_node(ctx: Context):
    """Stage 3a: Persist staged code changes in .maca/<task>/staging before review."""
    rt = _get_or_create_runtime(ctx)
    tc = _load_task_context(ctx, rt)
    generated_files: Dict[str, str] = dict(ctx.state.get("generated_files") or {})
    file_blocks: Dict[str, Any] = dict(ctx.state.get("file_blocks") or {})

    with trace_node_span("maca.node.stage_pre_review", {"maca.task_name": tc.task_name}):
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
        "maca.node.reviewer",
        {"maca.task_name": tc.task_name, "maca.attempt": r_attempt + 1},
    ):
        console.print(
            f"[bold yellow]Running Reviewer Agent (Attempt {r_attempt + 1})...[/bold yellow]"
        )
        with console.status(
            "[bold yellow]Reviewer Agent is auditing the generated code line blocks...",
            spinner="dots",
        ):
            reviewer_response, is_approved, reviewed_files = rt.review_stage.run_reviewer_step(
                client=client,
                task_description=tc.task,
                spec=spec,
                generated_files=generated_files,
                file_blocks=file_blocks,
                model_name=model_name,
                task_context=tc,
            )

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
            ctx.state["generated_files"] = generated_files
            ctx.state["is_approved"] = bool(is_approved)
            _update_store(
                rt,
                ctx.state.get("task_id"),
                stage="reviewed",
                generated_files=list(generated_files.keys()),
            )
            _save_task_context(ctx, tc)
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
    file_blocks: Dict[str, Any] = dict(ctx.state.get("file_blocks") or {})
    repo_files_content: Dict[str, str] = dict(ctx.state.get("repo_files_content") or {})
    reviewer_response = str(ctx.state.get("review_feedback") or "")
    model_name, client = _ensure_model_client(ctx, rt)

    with trace_node_span("maca.node.coder_revision", {"maca.task_name": tc.task_name}):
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
        )
        ctx.state["file_blocks"] = updated_blocks
        ctx.state["generated_files"] = generated_files
        _save_task_context(ctx, tc)
        return {"stage": "revised", "files": sorted(generated_files.keys())}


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
        "maca.node.promote_and_finalize",
        {
            "maca.task_name": tc.task_name,
            "maca.approved": is_approved,
            "maca.file_count": len(generated_files),
        },
    ):
        if is_approved:
            if generated_files:
                rt.orchestrator.workspace.flush_to_staging(tc.task_name, generated_files)
            _, promoted_records = rt.orchestrator.workspace.promote_staging_files(
                tc.task_name,
                sandbox_read_only=config.SANDBOX_READ_ONLY,
                clean_staging=True,
            )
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

        rt.orchestrator.display.show_task_completed(is_dry_run=config.SANDBOX_READ_ONLY)
        files_list = ", ".join(generated_files.keys()) if generated_files else "None"
        _record_conversation_summary(rt.orchestrator, tc, plan, files_list, is_approved=is_approved)

        final_status = "completed" if is_approved else "revision_failed"
        _update_store(
            rt,
            task_id,
            status=final_status,
            stage="completed",
            generated_files=list(generated_files.keys()),
        )
        ctx.state["status"] = final_status
        summary = f"Task '{tc.task_name}' finished with status={final_status}. Files: {files_list}."
        ctx.state["final_summary"] = summary
        return summary


def create_maca_workflow(name: str = "maca_workflow") -> Workflow:
    """Build MACA's ADK 2 graph Workflow with HITL gates and cyclic verification/review edges."""
    return Workflow(
        name=name,
        description=(
            "MACA multi-agent coding workflow built on Google ADK 2: "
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
            Edge(from_node=verify_completion_node, to_node=stage_pre_review_node, route="done"),
            Edge(from_node=stage_pre_review_node, to_node=reviewer_node),
            Edge(from_node=reviewer_node, to_node=coder_revision_node, route="revise"),
            Edge(from_node=coder_revision_node, to_node=reviewer_node),
            Edge(from_node=reviewer_node, to_node=promote_and_finalize_node, route="done"),
        ],
    )
