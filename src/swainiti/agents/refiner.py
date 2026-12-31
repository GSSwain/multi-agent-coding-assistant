"""Agent that analyzes task refinement deltas (plan/spec diffs & user instructions) and applies intent."""

from __future__ import annotations

import logging
from typing import Any, List, Literal, Optional, Sequence

from swainiti.agents.base import BaseAgent
from swainiti.schemas import TaskRefinementInput, TaskRefinementOutput

logger = logging.getLogger(__name__)


def _extract_diff_bullets(diff_text: str, max_items: int = 8) -> List[str]:
    """Extract concise added/removed lines from a unified diff for fallback summaries."""
    bullets: List[str] = []
    for raw_line in (diff_text or "").splitlines():
        if raw_line.startswith(("+++", "---", "@@")):
            continue
        if raw_line.startswith("+") and raw_line[1:].strip():
            bullets.append(f"Added: {raw_line[1:].strip()[:120]}")
        elif raw_line.startswith("-") and raw_line[1:].strip():
            bullets.append(f"Removed: {raw_line[1:].strip()[:120]}")
        if len(bullets) >= max_items:
            break
    return bullets


def fallback_analyze_delta(
    *,
    original_task: str,
    current_stage: str,
    plan_diff: str = "",
    spec_diff: str = "",
    user_instructions: str = "",
    staged_files: Optional[Sequence[str]] = None,
    has_spec: bool = False,
) -> TaskRefinementOutput:
    """Deterministic heuristic fallback when structured LLM refinement analysis is unavailable."""
    has_plan_diff = bool(plan_diff.strip())
    has_spec_diff = bool(spec_diff.strip())
    has_instructions = bool(user_instructions.strip())
    staged = list(staged_files or [])

    change_parts: List[str] = []
    if has_plan_diff:
        plan_bullets = _extract_diff_bullets(plan_diff, max_items=4)
        change_parts.append(
            "plan.md updated" + (f" ({'; '.join(plan_bullets)})" if plan_bullets else "")
        )
    if has_spec_diff:
        spec_bullets = _extract_diff_bullets(spec_diff, max_items=4)
        change_parts.append(
            "spec.md updated" + (f" ({'; '.join(spec_bullets)})" if spec_bullets else "")
        )
    if has_instructions:
        change_parts.append(f"User instructions: {user_instructions.strip()[:240]}")

    change_summary = "; ".join(change_parts) or "User requested task refinement."
    inferred_intent = (
        user_instructions.strip()
        if has_instructions
        else f"Apply the user's edits to {'plan.md and spec.md' if (has_plan_diff and has_spec_diff) else ('spec.md' if has_spec_diff else 'plan.md')}."
    )

    stage_l = (current_stage or "").strip().lower()
    if has_plan_diff and not has_spec_diff:
        change_scope: Literal["MINOR_ADJUSTMENT", "SPEC_UPDATE", "PLAN_PIVOT", "MAJOR_REWRITE"] = (
            "PLAN_PIVOT"
        )
        restart_from: Literal["plan", "spec", "coder", "qa", "review"] = (
            "spec" if has_spec else "coder"
        )
    elif has_spec_diff:
        change_scope = "SPEC_UPDATE"
        restart_from = "coder"
    elif stage_l in ("", "started", "classified", "clarified", "discovered"):
        change_scope = "PLAN_PIVOT"
        restart_from = "plan"
    elif staged:
        change_scope = "MINOR_ADJUSTMENT"
        restart_from = "coder"
    elif has_spec:
        change_scope = "SPEC_UPDATE"
        restart_from = "spec"
    else:
        change_scope = "PLAN_PIVOT"
        restart_from = "plan"

    updated_task = original_task
    if has_instructions:
        updated_task = f"{original_task}\n\nRefinement: {user_instructions.strip()}"

    questions: List[str] = []
    if has_plan_diff and has_spec_diff:
        questions.append(
            "Both plan.md and spec.md were edited. Should spec.md take precedence if any detail differs?"
        )
    if staged and restart_from in ("plan", "spec"):
        questions.append(
            f"{len(staged)} file(s) are already staged. Confirm regenerating downstream artifacts from {restart_from}?"
        )

    return TaskRefinementOutput(
        change_summary=change_summary,
        inferred_intent=inferred_intent,
        change_scope=change_scope,
        restart_from=restart_from,
        affected_files=list(staged),
        obsolete_files=[],
        updated_task_description=updated_task,
        plan_update_guidance=user_instructions.strip() if has_instructions else "",
        spec_update_guidance=(
            f"Synchronize spec.md with the updated plan/instructions: {inferred_intent}"
        ),
        coder_delta_instructions=(
            f"Apply the following refinement delta cleanly while preserving unaffected code:\n"
            f"Intent: {inferred_intent}\n"
            f"Summary: {change_summary}"
        ),
        needs_confirmation=True,
        clarifying_questions=questions,
        confidence="MEDIUM",
    )


class TaskRefinerAgent(BaseAgent):
    """Analyzes plan/spec deltas & user refinement instructions, infers intent, and updates artifacts."""

    def __init__(
        self,
        model_client: Any,
        repo_path: str = ".",
        allowed_directory: Optional[str] = None,
    ):
        super().__init__(
            "TaskRefiner", model_client, repo_path=repo_path, allowed_directory=allowed_directory
        )

    def _build_system_instruction(self, *args: Any, **kwargs: Any) -> str:
        return (
            "You are Swainiti's Task Refinement & Delta Analysis Agent.\n"
            "The user interrupted an in-progress coding task to refine its plan, spec, or requirements.\n"
            "Your job is to:\n"
            "1. Precisely identify WHAT changed (the exact delta between the previous plan/spec and the user's edits or instructions).\n"
            "2. Understand WHY the user made this change (the underlying functional/architectural intent).\n"
            "3. Classify the scope of impact (`change_scope`):\n"
            "   - `MINOR_ADJUSTMENT`: Small targeted tweak to existing behavior/files/tests; unaffected staged code can be kept.\n"
            "   - `SPEC_UPDATE`: Sub-tasks, contracts, or endpoints changed while the overall plan remains valid.\n"
            "   - `PLAN_PIVOT`: Significant architectural, dependency, or module pivot requiring plan/spec alignment.\n"
            "   - `MAJOR_REWRITE`: Fundamental direction/stack change that invalidates existing staged WIP.\n"
            "4. Choose the earliest necessary `restart_from` stage (`plan`, `spec`, `coder`, `qa`, `review`) "
            "so unaffected work is preserved while no stale or conflicting artifacts survive.\n"
            "5. List `affected_files` to update and any `obsolete_files` from currently staged files that must be removed.\n"
            "6. Set `needs_confirmation=true` and ask concise `clarifying_questions` whenever:\n"
            "   - The user's intent is ambiguous or underspecified,\n"
            "   - `plan.md` and `spec.md` appear to contradict each other,\n"
            "   - The change discards or invalidates already-staged work (`obsolete_files` or `PLAN_PIVOT`/`MAJOR_REWRITE`), or\n"
            "   - Your `confidence` is not `HIGH`.\n"
            "7. Provide clear `plan_update_guidance`, `spec_update_guidance`, and `coder_delta_instructions`.\n"
            "Return strictly valid JSON matching the `TaskRefinementOutput` schema."
        )

    def _build_prompt(
        self,
        original_task: str = "",
        current_stage: str = "started",
        baseline_plan: str = "",
        plan_diff: str = "",
        baseline_spec: str = "",
        spec_diff: str = "",
        effective_instructions: str = "",
        staged_list: Optional[Sequence[str]] = None,
        subtask_list: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ) -> str:
        staged = list(staged_list or [])
        subtasks = list(subtask_list or [])
        prompt_parts: List[str] = [
            f"Original Task: {original_task}",
            f"Current Workflow Stage When Interrupted: {current_stage}",
            f"Currently Staged Files ({len(staged)}): {', '.join(staged) if staged else 'None'}",
            f"Completed Sub-Tasks: {', '.join(subtasks) if subtasks else 'None'}",
        ]
        if plan_diff.strip():
            prompt_parts.append(
                f"=== Plan Delta (unified diff: old plan.md -> new plan.md) ===\n{plan_diff[:4000]}"
            )
        elif baseline_plan.strip():
            prompt_parts.append(f"=== Existing plan.md (unchanged) ===\n{baseline_plan[:2500]}")
        if spec_diff.strip():
            prompt_parts.append(
                f"=== Spec Delta (unified diff: old spec.md -> new spec.md) ===\n{spec_diff[:5000]}"
            )
        elif baseline_spec.strip():
            prompt_parts.append(f"=== Existing spec.md (unchanged) ===\n{baseline_spec[:3000]}")
        if effective_instructions:
            prompt_parts.append(f"=== User Refinement Instructions ===\n{effective_instructions}")

        prompt_parts.append(
            "Analyze the exact delta and underlying user intent, determine the minimal safe restart stage, "
            "and return the structured JSON `TaskRefinementOutput`."
        )
        return "\n\n".join(prompt_parts)

    def analyze_delta(
        self,
        *,
        original_task: str,
        current_stage: str,
        baseline_plan: str = "",
        updated_plan: str = "",
        plan_diff: str = "",
        baseline_spec: str = "",
        updated_spec: str = "",
        spec_diff: str = "",
        user_instructions: str = "",
        staged_files: Optional[Sequence[str]] = None,
        completed_subtasks: Optional[Sequence[str]] = None,
        clarification_answers: str = "",
    ) -> TaskRefinementOutput:
        """Analyze plan/spec diffs and user instructions to understand the delta and user intent."""
        self._record_agent_run()
        staged_list = list(staged_files or [])
        subtask_list = list(completed_subtasks or [])
        has_spec = bool(updated_spec.strip() or baseline_spec.strip())

        if self.model_client is None:
            return fallback_analyze_delta(
                original_task=original_task,
                current_stage=current_stage,
                plan_diff=plan_diff,
                spec_diff=spec_diff,
                user_instructions=user_instructions,
                staged_files=staged_list,
                has_spec=has_spec,
            )

        effective_instructions = user_instructions.strip()
        if clarification_answers.strip():
            effective_instructions = (
                f"{effective_instructions}\n\nUser Clarifications:\n{clarification_answers.strip()}"
                if effective_instructions
                else f"User Clarifications:\n{clarification_answers.strip()}"
            )

        schema_input = TaskRefinementInput(
            original_task=original_task,
            current_stage=current_stage,
            plan_diff=plan_diff,
            spec_diff=spec_diff,
            user_instructions=effective_instructions,
            staged_files=staged_list,
            completed_subtasks=subtask_list,
        )

        rendered_prompt = self._build_prompt(
            original_task=original_task,
            current_stage=current_stage,
            baseline_plan=baseline_plan,
            plan_diff=plan_diff,
            baseline_spec=baseline_spec,
            spec_diff=spec_diff,
            effective_instructions=effective_instructions,
            staged_list=staged_list,
            subtask_list=subtask_list,
        )
        system_instruction = self._build_system_instruction()

        try:
            parsed, _ = self._generate_structured(
                input_schema=TaskRefinementInput,
                output_schema=TaskRefinementOutput,
                input_data=schema_input,
                system_instruction=system_instruction,
                rendered_prompt=rendered_prompt,
                phase="plan",
            )
            if parsed is not None:
                if not parsed.updated_task_description.strip():
                    parsed.updated_task_description = original_task
                return parsed
        except Exception as exc:
            logger.warning("TaskRefinerAgent.analyze_delta failed (%s); using fallback.", exc)

        return fallback_analyze_delta(
            original_task=original_task,
            current_stage=current_stage,
            plan_diff=plan_diff,
            spec_diff=spec_diff,
            user_instructions=effective_instructions,
            staged_files=staged_list,
            has_spec=has_spec,
        )

    def apply_artifact_update(
        self,
        artifact_kind: Literal["plan", "spec"],
        existing_content: str,
        analysis: TaskRefinementOutput,
        *,
        user_instructions: str = "",
        plan_diff: str = "",
        spec_diff: str = "",
        other_artifact: str = "",
    ) -> str:
        """Apply the understood refinement delta cleanly to ``plan.md`` or ``spec.md``."""
        self._record_agent_run()
        label = (
            "implementation plan (plan.md)"
            if artifact_kind == "plan"
            else "technical specification (spec.md)"
        )
        guidance = (
            analysis.plan_update_guidance
            if artifact_kind == "plan"
            else analysis.spec_update_guidance
        )

        if self.model_client is None:
            return self._fallback_patch_artifact(
                existing_content, analysis, user_instructions=user_instructions
            )

        dag_note = (
            "\n- Preserve the `## Public Interfaces & Integration Contracts`, `## Implementation Tasks` "
            "(with `[COMPLEXITY: ...] [DEPENDS: ...] [FILES: ...]` tags), and `## Automated Testing Specification` "
            "sections in valid format."
            if artifact_kind == "spec"
            else ""
        )
        system_instruction = (
            f"You are updating an existing {label} to apply a user's refinement.\n"
            "- Apply ONLY the changes implied by the delta and inferred intent.\n"
            "- Preserve unaffected sections, conventions, versions, and file paths verbatim where possible.\n"
            "- Output the complete updated markdown document only (no surrounding commentary)."
            f"{dag_note}"
        )

        parts: List[str] = [
            f"Existing {label}:\n{existing_content}",
            f"Delta Summary: {analysis.change_summary}",
            f"Understood User Intent: {analysis.inferred_intent}",
        ]
        if guidance:
            parts.append(f"Update Guidance: {guidance}")
        if user_instructions.strip():
            parts.append(f"User Instructions:\n{user_instructions.strip()}")
        if plan_diff.strip():
            parts.append(f"Plan Diff:\n{plan_diff[:3000]}")
        if spec_diff.strip():
            parts.append(f"Spec Diff:\n{spec_diff[:3000]}")
        if other_artifact.strip():
            other_label = "spec.md" if artifact_kind == "plan" else "plan.md"
            parts.append(f"Current {other_label} (for consistency):\n{other_artifact[:3000]}")
        parts.append(f"Output the complete updated {label} in markdown:")

        try:
            updated = self._generate("\n\n".join(parts), system_instruction, phase=artifact_kind)
            if updated and updated.strip() and not updated.strip().startswith("Error"):
                return updated.strip() + "\n"
        except Exception as exc:
            logger.warning(
                "TaskRefinerAgent.apply_artifact_update failed (%s); using fallback.", exc
            )

        return self._fallback_patch_artifact(
            existing_content, analysis, user_instructions=user_instructions
        )

    @staticmethod
    def _fallback_patch_artifact(
        existing_content: str,
        analysis: TaskRefinementOutput,
        *,
        user_instructions: str = "",
    ) -> str:
        base = existing_content.rstrip()
        note_lines = [
            "",
            "## Task Refinement",
            f"- **Intent:** {analysis.inferred_intent or analysis.change_summary}",
        ]
        if analysis.change_summary and analysis.change_summary != analysis.inferred_intent:
            note_lines.append(f"- **Delta:** {analysis.change_summary}")
        if user_instructions.strip():
            note_lines.append(f"- **User Instructions:** {user_instructions.strip()}")
        if analysis.coder_delta_instructions.strip():
            note_lines.append(f"- **Action:** {analysis.coder_delta_instructions.strip()}")
        return (base + "\n" + "\n".join(note_lines)).strip() + "\n"
