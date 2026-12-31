"""Delta computation, confirmation heuristics, prompt builders, and resume command helpers for task interrupts."""

from __future__ import annotations

import difflib
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from swainiti.schemas import TaskRefinementOutput

InterruptAction = Literal["refine", "continue", "stop"]


class TaskTerminatedInterrupt(KeyboardInterrupt):
    """Raised on process termination signals (e.g. SIGTERM/SIGHUP) to save WIP and print resume hint without prompting."""


@dataclass
class WorkflowCheckpoint:
    """Live snapshot of an active workflow run, updated across nodes & DAG sub-tasks."""

    task_id: Optional[str] = None
    task_name: str = ""
    task_description: str = ""
    complexity: str = ""
    model_name: str = ""
    model_override: Optional[str] = None
    stage: str = "started"
    plan: str = ""
    plan_file: Optional[str] = None
    spec: str = ""
    spec_file: Optional[str] = None
    repo_files: List[str] = field(default_factory=list)
    repo_files_content: Dict[str, str] = field(default_factory=dict)
    generated_files: Dict[str, str] = field(default_factory=dict)
    deleted_files: List[str] = field(default_factory=list)
    file_blocks: Dict[str, Any] = field(default_factory=dict)
    subtask_executions: List[Dict[str, Any]] = field(default_factory=list)
    task_context_dict: Optional[Dict[str, Any]] = None
    task_record: Optional[Dict[str, Any]] = None


@dataclass
class InterruptDecision:
    """Outcome selected by the user (or test interrupt handler) when pausing a running task."""

    action: InterruptAction
    user_instructions: str = ""
    keep_work: bool = True
    clarification_answers: str = ""
    confirmed: bool = True
    edited_plan: Optional[str] = None
    edited_spec: Optional[str] = None


def compute_unified_diff(baseline: str, updated: str, label: str = "plan.md") -> str:
    """Return a unified diff between ``baseline`` and ``updated`` (empty string if identical)."""
    old_norm = (baseline or "").replace("\r\n", "\n")
    new_norm = (updated or "").replace("\r\n", "\n")
    if old_norm == new_norm:
        return ""
    diff_lines = list(
        difflib.unified_diff(
            old_norm.splitlines(),
            new_norm.splitlines(),
            fromfile=f"a/{label}",
            tofile=f"b/{label}",
            lineterm="",
            n=2,
        )
    )
    return "\n".join(diff_lines)


def summarize_diff_stats(diff_text: str) -> Tuple[int, int]:
    """Count (added_lines, removed_lines) in a unified diff."""
    added = 0
    removed = 0
    for line in (diff_text or "").splitlines():
        if line.startswith(("+++", "---", "@@")):
            continue
        if line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            removed += 1
    return added, removed


def should_double_check_with_user(
    analysis: TaskRefinementOutput,
    *,
    plan_changed: bool = False,
    spec_changed: bool = False,
    staged_files: Optional[Sequence[str]] = None,
) -> bool:
    """Return True when Swainiti should double-check its understood intent with the user before applying."""
    if analysis.needs_confirmation:
        return True
    if analysis.confidence != "HIGH":
        return True
    if analysis.clarifying_questions:
        return True
    if analysis.change_scope in ("PLAN_PIVOT", "MAJOR_REWRITE"):
        return True
    if analysis.obsolete_files:
        return True
    if plan_changed and spec_changed:
        return True
    if staged_files and analysis.restart_from in ("plan", "spec"):
        return True
    return False


def build_refinement_coder_nudge(
    analysis: TaskRefinementOutput,
    *,
    plan_diff: str = "",
    spec_diff: str = "",
    user_instructions: str = "",
) -> str:
    """Build a targeted delta nudge prompt for Coder when applying a mid-task refinement."""
    parts: List[str] = [
        "The user interrupted this task and refined the requirements. "
        "Apply ONLY the requested changes cleanly on top of the existing staged implementation, "
        "preserving all unaffected modules and behavior.",
        f"Understood User Intent: {analysis.inferred_intent or analysis.change_summary}",
        f"Detected Delta Summary: {analysis.change_summary}",
        f"Change Scope: {analysis.change_scope}",
    ]
    if analysis.affected_files:
        parts.append("Affected Files: " + ", ".join(analysis.affected_files))
    if analysis.obsolete_files:
        parts.append(
            "Obsolete Files (removed from staging — do NOT re-create unless required): "
            + ", ".join(analysis.obsolete_files)
        )
    if analysis.coder_delta_instructions.strip():
        parts.append(f"Actionable Delta Instructions:\n{analysis.coder_delta_instructions.strip()}")
    if user_instructions.strip():
        parts.append(f"Direct User Instructions:\n{user_instructions.strip()}")
    if spec_diff.strip():
        parts.append(f"Spec Diff:\n{spec_diff[:2500]}")
    elif plan_diff.strip():
        parts.append(f"Plan Diff:\n{plan_diff[:2500]}")
    parts.append(
        "Output complete updated `[FILE: path]` blocks for every created or modified file "
        "(and `[DELETE: path]` for any file that must be removed)."
    )
    return "\n\n".join(parts)


def build_refinement_planning_context(
    analysis: TaskRefinementOutput,
    *,
    plan_diff: str = "",
    spec_diff: str = "",
    user_instructions: str = "",
) -> str:
    """Build concise delta/intent context injected when regenerating plan.md or spec.md."""
    parts: List[str] = [
        "[Task Refinement Delta & Intent]:",
        f"- Delta Summary: {analysis.change_summary}",
        f"- Understood User Intent: {analysis.inferred_intent}",
        f"- Change Scope: {analysis.change_scope}",
    ]
    if user_instructions.strip():
        parts.append(f"- User Refinement Instructions: {user_instructions.strip()}")
    if analysis.plan_update_guidance.strip():
        parts.append(f"- Plan Update Guidance: {analysis.plan_update_guidance.strip()}")
    if analysis.spec_update_guidance.strip():
        parts.append(f"- Spec Update Guidance: {analysis.spec_update_guidance.strip()}")
    if plan_diff.strip():
        parts.append(f"\n[Plan Diff]:\n{plan_diff[:2500]}")
    if spec_diff.strip():
        parts.append(f"\n[Spec Diff]:\n{spec_diff[:2500]}")
    return "\n".join(parts)


def format_resume_command(task_id: str, repo_path: Optional[str] = None) -> str:
    """Format the canonical CLI command for resuming a paused or terminated task."""
    clean_id = str(task_id or "").strip()
    if not clean_id:
        return "swainiti continue"
    if repo_path:
        try:
            abs_repo = os.path.abspath(repo_path)
            abs_cwd = os.path.abspath(os.getcwd())
            if os.path.normcase(abs_repo) != os.path.normcase(abs_cwd):
                quoted = f'"{abs_repo}"' if " " in abs_repo else abs_repo
                return f"swainiti --repo {quoted} --resume {clean_id}"
        except OSError:
            pass
    return f"swainiti --resume {clean_id}"
