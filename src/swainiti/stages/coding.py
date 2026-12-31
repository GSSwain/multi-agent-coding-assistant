from typing import Any, Dict, List, Optional, Tuple, cast

from swainiti import swainiti_config as config
from swainiti.agents.coder import SimpleCoderAgent, SpecCoderAgent
from swainiti.context import TaskContext
from swainiti.delta_context import build_delta_file_context
from swainiti.models.router import ModelRouter
from swainiti.repo_summarizer import (
    classify_target_vs_reference_files,
    summarize_file_source,
)
from swainiti.rich_compat import Console
from swainiti.stages.common import (
    _get_orch_attr,
    build_missing_steps_nudge,
    build_verify_task_description,
    format_bootstrap_task_description,
    record_step_progress,
)
from swainiti.task_dag import SubTask, TaskDAG, parse_spec_subtasks
from swainiti.test_runner import is_test_file_path
from swainiti.todo import read_todo_file, write_todo_file

console = Console()


class CodingStage:
    """Manages file context gathering, coder execution (SimpleCoder vs SpecCoder),

    and the completion verification loop.
    """

    def __init__(self, orchestrator: Any):
        self.orch = orchestrator
        self.last_coder_response: str = ""

    def collect_repo_files_content(
        self,
        repo_files: List[str],
        plan: str,
        spec: str,
        summarize_references: bool = False,
        reference_max_lines: int = 40,
        localization: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        repo_files_content: Dict[str, str] = {}
        loc_targets: set[str] = set()
        loc_refs: set[str] = set()
        if isinstance(localization, dict) and localization:
            for fp in localization.get("target_files") or []:
                loc_targets.add(str(fp).replace("\\", "/").lstrip("/").lower())
            for key in ("reference_files", "related_test_files"):
                for fp in localization.get(key) or []:
                    norm_fp = str(fp).replace("\\", "/").lstrip("/").lower()
                    if norm_fp not in loc_targets:
                        loc_refs.add(norm_fp)

        if not summarize_references:
            plan_lower = plan.lower().replace("\\", "/")
            spec_lower = spec.lower().replace("\\", "/")
            for filepath in repo_files:
                norm_path = filepath.replace("\\", "/").lstrip("/").lower()
                is_mentioned = norm_path in spec_lower or norm_path in plan_lower
                if is_mentioned or norm_path in loc_targets:
                    content = self.orch.workspace.read_file(filepath)
                    if not content.startswith("Error"):
                        repo_files_content[filepath] = content
                elif norm_path in loc_refs:
                    content = self.orch.workspace.read_file(filepath)
                    if not content.startswith("Error"):
                        if len(content.splitlines()) <= 150:
                            repo_files_content[filepath] = content
                        else:
                            summary = summarize_file_source(
                                filepath, content, max_lines=reference_max_lines
                            )
                            repo_files_content[filepath] = (
                                f"[Read-only reference summary]\n{summary}" if summary else content
                            )
            return repo_files_content

        target_files, reference_files = classify_target_vs_reference_files(repo_files, plan, spec)
        target_set = set(target_files)
        reference_set = set(reference_files)
        for filepath in repo_files:
            norm_path = filepath.replace("\\", "/").lstrip("/").lower()
            in_target = filepath in target_set or norm_path in loc_targets
            in_ref = (filepath in reference_set or norm_path in loc_refs) and not in_target
            if not in_target and not in_ref:
                continue
            content = self.orch.workspace.read_file(filepath)
            if content.startswith("Error"):
                continue
            if in_ref:
                summary = summarize_file_source(filepath, content, max_lines=reference_max_lines)
                repo_files_content[filepath] = (
                    f"[Read-only reference summary]\n{summary}" if summary else content
                )
            else:
                repo_files_content[filepath] = content
        return repo_files_content

    def run_coder_step(
        self,
        coder_type: str,
        task_description: str,
        plan: str,
        spec: str,
        repo_files_content: Dict[str, str],
        client: Any,
        model_name: str,
        task_context: TaskContext,
        nudge: Optional[str] = None,
        skip_research: bool = False,
        complexity: Optional[str] = None,
        phase: Optional[str] = None,
        attempt: int = 1,
    ) -> Tuple[Dict[str, str], Dict[str, Any], str]:
        simple_coder_cls = _get_orch_attr("SimpleCoderAgent", SimpleCoderAgent)
        spec_coder_cls = _get_orch_attr("SpecCoderAgent", SpecCoderAgent)

        coder = (
            simple_coder_cls(
                "SimpleCoder",
                client,
                repo_path=self.orch.repo_path,
                allowed_directory=self.orch.allowed_directory,
            )
            if coder_type == "SIMPLE"
            else spec_coder_cls(
                "SpecCoder",
                client,
                repo_path=self.orch.repo_path,
                allowed_directory=self.orch.allowed_directory,
            )
        )

        effective_task = task_description if not nudge else f"{task_description}\n\nNudge: {nudge}"

        run_extra: Dict[str, Any] = {}
        if skip_research:
            run_extra["skip_research"] = True
        if complexity:
            run_extra["complexity"] = complexity
        if phase:
            run_extra["phase"] = phase
        if attempt > 1:
            run_extra["attempt"] = attempt
        if coder_type == "SIMPLE":
            coder_response = coder.run(
                task_description=effective_task,
                plan=plan,
                repo_files_content=repo_files_content,
                history=self.orch.conversation_history,
                task_name=task_context.task_name,
                nudge=nudge,
                **run_extra,
            )
        else:
            coder_response = coder.run(
                task_description=effective_task,
                spec=spec,
                repo_files_content=repo_files_content,
                history=self.orch.conversation_history,
                task_name=task_context.task_name,
                nudge=nudge,
                **run_extra,
            )
        files = coder.parse_files(coder_response)
        file_blocks = self.orch.workspace.compute_file_blocks(files, repo_files_content)

        return files, file_blocks, coder_response

    def apply_deletions_from_response(
        self,
        *,
        response_text: str,
        updated_files: Dict[str, str],
        generated_files: Dict[str, str],
        repo_files_content: Dict[str, str],
        task_context: TaskContext,
        deleted_files: Optional[List[str]] = None,
        exclude_test_files: bool = False,
    ) -> List[str]:
        """Parse and safely apply ``[DELETE: path]`` directives from a coder response.

        Supports both in-file snippet deletions (updating ``updated_files``) and whole-file
        deletions (removing from ``generated_files`` and staging, and recording in
        ``deleted_files`` for atomic promotion). Strictly enforced within the approved
        workspace directory.
        """
        if not response_text or "[delete:" not in response_text.lower():
            return []

        parser_agent = SimpleCoderAgent(
            "SimpleCoder",
            None,
            repo_path=self.orch.repo_path,
            allowed_directory=self.orch.allowed_directory,
        )
        file_deletions, content_deletions = parser_agent.parse_deletions(response_text)
        ws = self.orch.workspace

        # 1. In-file content deletions
        for fp, snippets in content_deletions.items():
            if not ws.is_path_deletable(fp):
                continue
            if exclude_test_files and is_test_file_path(fp):
                continue
            clean_fp = ws.normalize_relative_path(fp)
            current = (
                updated_files.get(clean_fp)
                or generated_files.get(clean_fp)
                or repo_files_content.get(clean_fp)
            )
            if current is None:
                raw_existing = ws.read_file(clean_fp)
                if not raw_existing.startswith("Error"):
                    current = raw_existing
            if not current:
                continue
            modified = current
            changed_any = False
            for snippet in snippets:
                modified, changed = ws.apply_content_deletion(modified, snippet)
                if changed:
                    changed_any = True
            if changed_any:
                updated_files[clean_fp] = modified

        # 2. Whole-file deletions
        applied_file_deletions: List[str] = []
        for fp in file_deletions:
            if not ws.is_path_deletable(fp):
                continue
            if exclude_test_files and is_test_file_path(fp):
                continue
            clean_fp = ws.normalize_relative_path(fp)
            if clean_fp in updated_files:
                # Recreated/rewritten in the same turn — keep the updated file
                continue
            generated_files.pop(clean_fp, None)
            ws.remove_from_staging(task_context.task_name, [clean_fp])
            applied_file_deletions.append(clean_fp)
            if deleted_files is not None and clean_fp not in deleted_files:
                deleted_files.append(clean_fp)

        return applied_file_deletions

    def apply_coder_update(
        self,
        updated_files: Dict[str, str],
        generated_files: Dict[str, str],
        repo_files_content: Dict[str, str],
        task_context: TaskContext,
        summary_label: str,
        persist_changes: bool = False,
        deleted_paths: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        generated_files.update(updated_files)
        file_blocks = self.orch.workspace.compute_file_blocks(generated_files, repo_files_content)
        if updated_files:
            self.orch.workspace.flush_to_staging(task_context.task_name, updated_files)
        if persist_changes and not config.SANDBOX_READ_ONLY:
            if updated_files:
                self.orch.workspace.apply_changes(updated_files, sandbox_read_only=False)
            if deleted_paths:
                self.orch.workspace.apply_deletions(deleted_paths, sandbox_read_only=False)
        task_context.refresh_todo_status()
        summary_parts = []
        if updated_files:
            summary_parts.append(f"Updated {len(updated_files)} file(s)")
        if deleted_paths:
            summary_parts.append(f"Deleted {len(deleted_paths)} file(s)")
        task_context.update_agent(
            "coder",
            completed=True,
            summary=f"{', '.join(summary_parts) or 'No file changes'} after {summary_label}",
            details={
                "files": list(generated_files.keys()),
                "deleted_files": list(deleted_paths or []),
                "file_blocks": file_blocks,
            },
        )
        return cast(Dict[str, Any], file_blocks)

    def nudge_coder(
        self,
        *,
        coder_type: str,
        task_description: str,
        plan: str,
        spec: str,
        generated_files: Dict[str, str],
        file_blocks: Dict[str, Any],
        repo_files_content: Dict[str, str],
        feedback_text: str,
        nudge_prompt: str,
        client: Any,
        model_name: str,
        task_context: TaskContext,
        banner: str,
        spinner_text: str,
        summary_label: str,
        skip_research: Optional[bool] = None,
        exclude_test_files: bool = False,
        attempt: int = 1,
        deleted_files: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Run a delta-context coder follow-up pass and merge any updated/deleted files."""
        delta_files = build_delta_file_context(repo_files_content, generated_files, feedback_text)
        # Option 1: Keep Attempt 1 fast (skip_research=True), but automatically enable
        # error-driven Researcher lookup on retries (attempt >= 2 or post-rollback).
        effective_skip_research = (
            skip_research
            if skip_research is not None
            else (attempt < 2 and "REGRESSION WARNING" not in (nudge_prompt or ""))
        )
        console.print(banner)
        with console.status(spinner_text, spinner="dots"):
            updated_files, _, coder_response = self.run_coder_step(
                coder_type=coder_type,
                task_description=task_description,
                plan=plan,
                spec=spec,
                repo_files_content=delta_files,
                client=client,
                model_name=model_name,
                task_context=task_context,
                nudge=nudge_prompt,
                skip_research=effective_skip_research,
                phase="fix",
                attempt=attempt,
            )
            self.last_coder_response = str(coder_response or "")
            if exclude_test_files and updated_files:
                updated_files = {
                    fp: content
                    for fp, content in updated_files.items()
                    if not is_test_file_path(fp)
                }
            applied_deletions = self.apply_deletions_from_response(
                response_text=coder_response,
                updated_files=updated_files,
                generated_files=generated_files,
                repo_files_content=repo_files_content,
                task_context=task_context,
                deleted_files=deleted_files,
                exclude_test_files=exclude_test_files,
            )
            if updated_files or applied_deletions:
                return self.apply_coder_update(
                    updated_files=updated_files,
                    generated_files=generated_files,
                    repo_files_content=repo_files_content,
                    task_context=task_context,
                    summary_label=summary_label,
                    persist_changes=False,
                    deleted_paths=applied_deletions,
                )
        return file_blocks

    def completion_verification_loop(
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
    ) -> Tuple[Dict[str, str], Dict[str, Any]]:
        max_nudge_attempts = 10
        for attempt in range(max_nudge_attempts):
            console.print(
                f"[bold yellow]Checking if Coder completed all planned steps (Attempt {attempt + 1})...[/bold yellow]"
            )
            verify_task = build_verify_task_description(task_context, task_description)
            is_done, feedback = self.orch._is_coder_done(
                client,
                verify_task,
                spec,
                generated_files,
                task_name=task_context.task_name,
                context=task_context.to_dict(),
            )
            task_context.refresh_todo_status()
            task_context.update_agent(
                "code_completion_verifier",
                completed=is_done,
                summary="All planned tasks confirmed complete"
                if is_done
                else f"Missing tasks: {feedback[:80]}",
                details={"is_done": is_done, "feedback": feedback},
            )
            if is_done:
                console.print(
                    "[bold green]Coder confirmed all planned tasks are complete![/bold green]"
                )
                break

            console.print(
                f"[bold red]Coder has NOT completed all steps. Feedback:[/bold red]\n{feedback}"
            )
            if attempt == max_nudge_attempts - 1:
                console.print(
                    "[bold red]Reached maximum coder nudge attempts. Proceeding to review.[/bold red]"
                )
                break

            file_blocks = self.nudge_coder(
                coder_type=coder_type,
                task_description=task_description,
                plan=plan,
                spec=spec,
                generated_files=generated_files,
                file_blocks=file_blocks,
                repo_files_content=repo_files_content,
                feedback_text=feedback,
                nudge_prompt=build_missing_steps_nudge(feedback),
                client=client,
                model_name=model_name,
                task_context=task_context,
                banner="[bold yellow]Nudging Coder Agent to finish the task...[/bold yellow]",
                spinner_text="[bold yellow]Coder Agent is continuing implementation based on todo list...",
                summary_label="finish the task",
            )

        return generated_files, file_blocks

    def _select_subtask_model(
        self,
        subtask_complexity: str,
        *,
        model_override: Optional[str],
        health_cache: Dict[str, bool],
    ) -> Tuple[str, Any]:
        """Resolve model client for an individual sub-task via ``ModelRouter``."""

        def _check_gemini() -> bool:
            if "gemini" not in health_cache:
                health_cache["gemini"] = bool(self.orch._is_gemini_online())
            return health_cache["gemini"]

        def _check_claude() -> bool:
            if "claude" not in health_cache:
                health_cache["claude"] = bool(self.orch._is_claude_online())
            return health_cache["claude"]

        router_cls = _get_orch_attr("ModelRouter", ModelRouter)
        return cast(
            Tuple[str, Any],
            router_cls.select_model(
                complexity=subtask_complexity,
                model_override=model_override,
                is_gemini_online_fn=_check_gemini,
                is_claude_online_fn=_check_claude,
            ),
        )

    @staticmethod
    def _build_subtask_prompt(
        base_task_description: str,
        subtask: SubTask,
        *,
        index: int,
        total: int,
        completed_summary: List[str],
    ) -> str:
        deps_str = ", ".join(subtask.depends_on) if subtask.depends_on else "none"
        files_str = ", ".join(subtask.target_files) if subtask.target_files else "as specified"
        upstream_block = (
            "\nCompleted Upstream Dependencies:\n"
            + "\n".join(f"- {item}" for item in completed_summary)
            if completed_summary
            else ""
        )
        return (
            f"{base_task_description}\n\n"
            f"[Active Sub-Task {subtask.id} ({index}/{total}) | Complexity: {subtask.complexity}]\n"
            f"Title: {subtask.title}\n"
            f"Depends On: {deps_str}\n"
            f"Target Files: {files_str}\n"
            f"Instructions:\n{subtask.description}"
            f"{upstream_block}\n\n"
            f"Implement Sub-Task {subtask.id} cleanly and completely while staying consistent with "
            "the overall specification and any files produced by completed upstream sub-tasks. "
            "If modifying a file already created by an earlier sub-task, preserve all previously "
            "implemented classes/functions and output the complete updated file."
        )

    def _init_dag_todo(self, task_name: str, tasks: List[SubTask]) -> None:
        """Initialize ``.swainiti/<task>/coder.todo`` with ordered DAG sub-tasks."""
        if not task_name or not tasks or config.SANDBOX_READ_ONLY:
            return
        lines = [f"# Todo Progress for task: {task_name} (coder)", ""]
        for task in tasks:
            deps = ", ".join(task.depends_on) if task.depends_on else "none"
            lines.append(f"- [ ] {task.id}: {task.title} [{task.complexity}] (depends: {deps})")
        try:
            write_todo_file(self.orch.repo_path, task_name, "coder", "\n".join(lines) + "\n")
        except OSError:
            pass

    def _mark_dag_todo_done(self, task_name: str, subtask_id: str) -> None:
        """Mark a completed DAG sub-task ``[x]`` in ``.swainiti/<task>/coder.todo``."""
        if not task_name or config.SANDBOX_READ_ONLY:
            return
        content = read_todo_file(self.orch.repo_path, task_name, "coder")
        if not content:
            return
        prefix = f"- [ ] {subtask_id}:"
        updated: List[str] = []
        changed = False
        for line in content.splitlines():
            if line.strip().startswith(prefix):
                updated.append(line.replace("- [ ] ", "- [x] ", 1))
                changed = True
            else:
                updated.append(line)
        if changed:
            try:
                write_todo_file(self.orch.repo_path, task_name, "coder", "\n".join(updated) + "\n")
            except OSError:
                pass

    def execute_subtask_dag(
        self,
        *,
        task_description: str,
        plan: str,
        spec: str,
        repo_files_content: Dict[str, str],
        default_client: Any,
        default_model_name: str,
        task_context: TaskContext,
        model_override: Optional[str] = None,
        subtasks: Optional[List[SubTask]] = None,
        deleted_files: Optional[List[str]] = None,
        on_subtask_complete: Optional[Any] = None,
    ) -> Tuple[Dict[str, str], Dict[str, Any], str]:
        """Execute spec sub-tasks sequentially in topological DAG order with per-subtask routing."""
        parsed = (
            list(subtasks)
            if subtasks is not None
            else parse_spec_subtasks(spec, default_complexity=task_context.complexity)
        )
        dag = TaskDAG(parsed, allow_cycle_break=True)
        total = len(dag.tasks)

        if hasattr(self.orch.display, "show_task_dag"):
            self.orch.display.show_task_dag(dag.tasks)

        self._init_dag_todo(task_context.task_name, dag.tasks)

        generated_files: Dict[str, str] = {}
        file_blocks: Dict[str, Any] = {}
        last_response = ""
        completed_summary: List[str] = []
        health_cache: Dict[str, bool] = {}

        idx = 0
        while not dag.is_complete():
            subtask = dag.next_ready()
            if subtask is None:
                break
            idx += 1

            sub_model_name, sub_client = self._select_subtask_model(
                subtask.complexity,
                model_override=model_override,
                health_cache=health_cache,
            )
            # DAG sub-tasks are derived from an existing spec.md, so even SIMPLE
            # sub-tasks execute via SpecCoderAgent (on local Gemma) to preserve full spec contracts.
            sub_coder_type = "SPEC"

            if hasattr(self.orch.display, "show_subtask_start"):
                self.orch.display.show_subtask_start(
                    subtask.id,
                    subtask.title,
                    subtask.complexity,
                    sub_model_name,
                    idx,
                    total,
                )

            subtask_prompt = self._build_subtask_prompt(
                task_description,
                subtask,
                index=idx,
                total=total,
                completed_summary=completed_summary,
            )
            # Downstream sub-tasks see relevant original repo files and upstream generated files,
            # excluding bulky build wrapper scripts (mvnw/gradlew) and unrelated test files during
            # production sub-tasks so local model prompts stay compact and fast.
            is_test_subtask = bool(
                subtask.target_files and all(is_test_file_path(fp) for fp in subtask.target_files)
            )
            _WRAPPER_BASENAMES = {
                "mvnw",
                "mvnw.cmd",
                "gradlew",
                "gradlew.bat",
                "maven-wrapper.properties",
                "gradle-wrapper.properties",
            }
            subtask_files_ctx = {
                fp: content
                for fp, content in {**repo_files_content, **generated_files}.items()
                if fp.replace("\\", "/").rsplit("/", 1)[-1].lower() not in _WRAPPER_BASENAMES
                and (is_test_subtask or not is_test_file_path(fp))
            }

            with (
                task_context.track_attempt(
                    f"subtask_{subtask.id}",
                    1,
                    workflow_stage="stage_2_coding_qa",
                    agent="SimpleCoder" if sub_coder_type == "SIMPLE" else "SpecCoder",
                ) as sub_tracker,
                console.status(
                    f"[bold yellow]Executing {subtask.id} ({subtask.complexity} -> {sub_model_name})...",
                    spinner="dots",
                ),
            ):
                # Consult Researcher once on T1 and reuse findings across T2..TN to avoid redundant lookups
                sub_files, _, sub_response = self.run_coder_step(
                    coder_type=sub_coder_type,
                    task_description=subtask_prompt,
                    plan=plan,
                    spec=spec,
                    repo_files_content=subtask_files_ctx,
                    client=sub_client,
                    model_name=sub_model_name,
                    task_context=task_context,
                    skip_research=(idx > 1),
                    complexity=subtask.complexity,
                )
                sub_tracker.status = "completed"
                sub_tracker.details = {
                    "subtask_id": subtask.id,
                    "complexity": subtask.complexity,
                    "model_name": sub_model_name,
                    "files_count": len(sub_files),
                }

            last_response = sub_response
            sub_deleted = self.apply_deletions_from_response(
                response_text=sub_response,
                updated_files=sub_files,
                generated_files=generated_files,
                repo_files_content=repo_files_content,
                task_context=task_context,
                deleted_files=deleted_files,
            )
            if sub_files or sub_deleted:
                if sub_files:
                    generated_files.update(sub_files)
                    self.orch.workspace.flush_to_staging(task_context.task_name, sub_files)
                file_blocks = self.orch.workspace.compute_file_blocks(
                    generated_files, repo_files_content
                )

            dag.mark_completed(
                subtask.id,
                model_name=sub_model_name,
                coder_type=sub_coder_type,
                generated_files=sub_files.keys(),
            )
            self._mark_dag_todo_done(task_context.task_name, subtask.id)
            task_context.refresh_todo_status()
            files_desc = ", ".join(sorted(sub_files.keys())) if sub_files else "no files"
            completed_summary.append(
                f"{subtask.id} ({subtask.title}) [{subtask.complexity} via {sub_model_name}]: {files_desc}"
            )
            task_context.subtask_executions = dag.to_progress_records()
            if callable(on_subtask_complete):
                on_subtask_complete(generated_files, file_blocks, task_context.subtask_executions)

        record_step_progress(
            self.orch,
            task_context,
            "coder",
            "coding_dag",
            "COMPLETED",
            f"Executed {total} DAG sub-task(s) generating {len(generated_files)} file(s)",
            details={
                "files": sorted(generated_files.keys()),
                "subtasks": dag.to_progress_records(),
            },
        )
        return generated_files, file_blocks, last_response

    def code_and_verify(
        self,
        task_description: str,
        plan: str,
        spec: str,
        complexity: str,
        repo_files_content: Dict[str, str],
        client: Any,
        model_name: str,
        task_context: TaskContext,
        model_override: Optional[str] = None,
    ) -> Tuple[Dict[str, str], Dict[str, Any]]:
        effective_task = format_bootstrap_task_description(
            task_description,
            task_context.bootstrap_config,
            task_context=task_context,
            role="code",
        )

        coder_type = "SIMPLE" if complexity == "SIMPLE" else "SPEC"
        subtasks = parse_spec_subtasks(spec, default_complexity=complexity)
        self.orch.display.show_step_header("Step 2: Coder Agent starting...")
        if subtasks:
            generated_files, file_blocks, coder_response = self.execute_subtask_dag(
                task_description=effective_task,
                plan=plan,
                spec=spec,
                repo_files_content=repo_files_content,
                default_client=client,
                default_model_name=model_name,
                task_context=task_context,
                model_override=model_override,
                subtasks=subtasks,
            )
        else:
            with console.status(
                f"[bold yellow]{coder_type} Coder Agent is implementing the task...[/bold yellow]",
                spinner="dots",
            ):
                generated_files, file_blocks, coder_response = self.run_coder_step(
                    coder_type=coder_type,
                    task_description=effective_task,
                    plan=plan,
                    spec=spec,
                    repo_files_content=repo_files_content,
                    client=client,
                    model_name=model_name,
                    task_context=task_context,
                )

            task_context.refresh_todo_status()
            task_context.update_agent(
                "coder",
                completed=bool(generated_files),
                summary=f"Generated {len(generated_files)} files",
                details={"files": list(generated_files.keys()), "file_blocks": file_blocks},
            )
            if generated_files:
                self.orch.workspace.flush_to_staging(task_context.task_name, generated_files)

        self.orch.display.show_generated_files(generated_files, coder_response)

        return self.completion_verification_loop(
            client=client,
            task_description=effective_task,
            plan=plan,
            spec=spec,
            generated_files=generated_files,
            file_blocks=file_blocks,
            repo_files_content=repo_files_content,
            coder_type=coder_type,
            model_name=model_name,
            task_context=task_context,
        )
