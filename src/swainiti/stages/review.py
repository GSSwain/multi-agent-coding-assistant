import os
from typing import Any, Callable, Dict, Optional, Tuple

from swainiti import swainiti_config as config
from swainiti.agents.reviewer import ReviewerAgent
from swainiti.context import TaskContext
from swainiti.delta_context import build_delta_file_context
from swainiti.rich_compat import Console
from swainiti.stages.common import (
    _get_orch_attr,
    _is_mock,
    build_review_revision_nudge,
    format_bootstrap_task_description,
    record_step_progress,
)

console = Console()


class ReviewStage:
    """Manages pre-review disk persistence, reviewer audit execution,

    and the revision nudge loop.
    """

    def __init__(self, orchestrator: Any):
        self.orch = orchestrator

    def persist_pre_review(
        self,
        generated_files: Dict[str, str],
        file_blocks: Dict[str, Any],
        task_context: TaskContext,
    ) -> None:
        self.orch.display.show_step_header(
            "Step 2.5: Staging generated code changes in .swainiti/<task>/staging before review..."
        )

        _, summary_records = self.orch.workspace.flush_to_staging(
            task_context.task_name, generated_files, prune_stale=True
        )

        staging_dir = self.orch.workspace.get_staging_dir(task_context.task_name)
        try:
            rel_staging_dir = os.path.relpath(staging_dir, self.orch.repo_path)
        except ValueError:
            rel_staging_dir = staging_dir

        self.orch.display.show_pre_review_files(
            summary_records, generated_files, config.SANDBOX_READ_ONLY
        )

        self.orch.workspace.record_task_progress(
            task_context.task_name,
            "code_staged",
            {
                "status": "STAGED",
                "staging_dir": rel_staging_dir,
                "files": list(generated_files.keys()),
                "file_blocks_summary": {
                    fp: [
                        f"Lines {b['start_line']}-{b['end_line']} ({b.get('tag', 'modified')})"
                        for b in blks
                    ]
                    for fp, blks in file_blocks.items()
                },
                "context": task_context.to_dict(),
            },
            task_description=task_context.task,
        )

    def run_reviewer_step(
        self,
        client: Any,
        task_description: str,
        spec: str,
        generated_files: Dict[str, str],
        file_blocks: Dict[str, Any],
        model_name: str,
        task_context: TaskContext,
        resolved_disputes: str = "",
    ) -> Tuple[str, bool, Dict[str, str]]:
        effective_task = format_bootstrap_task_description(
            task_description,
            task_context.bootstrap_config,
            task_context=task_context,
            role="review",
        )
        reviewer_cls = _get_orch_attr("ReviewerAgent", ReviewerAgent)
        reviewer = reviewer_cls(
            client, repo_path=self.orch.repo_path, allowed_directory=self.orch.allowed_directory
        )
        run_kwargs: Dict[str, Any] = {
            "history": self.orch.conversation_history,
            "plan_or_spec": spec,
            "file_blocks": file_blocks,
            "task_name": task_context.task_name,
        }
        if task_context.qa_report and not _is_mock(reviewer_cls) and not _is_mock(reviewer):
            run_kwargs["qa_report"] = task_context.qa_report
        if resolved_disputes and not _is_mock(reviewer_cls) and not _is_mock(reviewer):
            run_kwargs["resolved_disputes"] = resolved_disputes
        reviewer_response = reviewer.run(
            effective_task,
            generated_files,
            **run_kwargs,
        )
        is_approved = reviewer.is_approved(reviewer_response)
        reviewed_files = reviewer.parse_files(reviewer_response)

        return reviewer_response, is_approved, reviewed_files

    def _merge_reviewed_files(
        self,
        generated_files: Dict[str, str],
        reviewed_files: Dict[str, str],
        task_name: str,
    ) -> None:
        if reviewed_files:
            generated_files.update(reviewed_files)
            self.orch.workspace.flush_to_staging(task_name, reviewed_files)

    def reviewer_loop(
        self,
        client: Any,
        task_description: str,
        plan: str,
        spec: str,
        generated_files: Dict[str, str],
        file_blocks: Dict[str, Any],
        repo_files_content: Dict[str, str],
        coder_type: str,
        model_name: str,
        task_context: TaskContext,
        run_coder_fn: Optional[Callable[..., Tuple[Dict[str, str], Any, str]]] = None,
        apply_coder_update_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    ) -> Tuple[bool, Dict[str, str]]:
        self.orch.display.show_step_header(
            "Step 3: Reviewer Agent starting...",
            subtitle="Reviewing modified file and line blocks...",
        )

        max_review_attempts = 10
        is_approved = False
        reviewed_files: Dict[str, str] = {}

        for r_attempt in range(max_review_attempts):
            console.print(
                f"[bold yellow]Running Reviewer Agent (Attempt {r_attempt + 1})...[/bold yellow]"
            )
            with console.status(
                "[bold yellow]Reviewer Agent is auditing the generated code line blocks...",
                spinner="dots",
            ):
                reviewer_response, is_approved, reviewed_files = self.run_reviewer_step(
                    client=client,
                    task_description=task_description,
                    spec=spec,
                    generated_files=generated_files,
                    file_blocks=file_blocks,
                    model_name=model_name,
                    task_context=task_context,
                )

            record_step_progress(
                self.orch,
                task_context,
                "reviewer",
                "review",
                "APPROVED" if is_approved else "REVIEWED",
                "Approved" if is_approved else "Revisions requested",
                details={
                    "approved": is_approved,
                    "reviewed_files": list(reviewed_files.keys()) if reviewed_files else [],
                },
            )

            self.orch.display.show_review_report(reviewer_response, r_attempt + 1)

            if is_approved or r_attempt == max_review_attempts - 1:
                self._merge_reviewed_files(generated_files, reviewed_files, task_context.task_name)
                if is_approved:
                    console.print("[bold green]Reviewer APPROVED the implementation![/bold green]")
                else:
                    console.print(
                        "[bold red]Reached maximum review attempts. Proceeding with current code.[/bold red]"
                    )
                break

            if not (run_coder_fn and apply_coder_update_fn):
                continue

            delta_files = build_delta_file_context(
                repo_files_content,
                generated_files,
                reviewer_response,
            )
            console.print(
                "[bold yellow]Nudging Coder Agent to address Reviewer concerns...[/bold yellow]"
            )
            with console.status(
                "[bold yellow]Coder Agent is applying corrections...", spinner="dots"
            ):
                updated_files, _, _ = run_coder_fn(
                    coder_type=coder_type,
                    task_description=task_description,
                    plan=plan,
                    spec=spec,
                    repo_files_content=delta_files,
                    client=client,
                    model_name=model_name,
                    task_context=task_context,
                    nudge=build_review_revision_nudge(reviewer_response),
                )
                if updated_files:
                    updated_blocks = apply_coder_update_fn(
                        updated_files=updated_files,
                        generated_files=generated_files,
                        repo_files_content=repo_files_content,
                        task_context=task_context,
                        summary_label="address Reviewer concerns",
                        persist_changes=False,
                    )
                    if updated_blocks:
                        file_blocks = updated_blocks

        return is_approved, reviewed_files
