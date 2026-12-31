from typing import Any, Dict, List, Optional

from swainiti import swainiti_config as config
from swainiti.progress import PROGRESS_MODE_SUMMARIZED, parse_progress_mode
from swainiti.rich_compat import Console, Markdown, Panel, Table

console = Console()


class OrchestratorDisplay:
    """Manages CLI presentation and Rich formatting for Swainiti Orchestrator."""

    def __init__(
        self,
        console_instance: Optional[Console] = None,
        progress_mode: Optional[str] = None,
    ):
        self.console = console_instance or console
        default_mode = getattr(config, "PROGRESS_MODE", "verbose")
        self.progress_mode: str = parse_progress_mode(
            progress_mode if progress_mode is not None else default_mode
        )
        self._last_progress_signature: Optional[tuple] = None
        self._last_step_header: Optional[tuple] = None

    @property
    def is_summarized(self) -> bool:
        return self.progress_mode == PROGRESS_MODE_SUMMARIZED

    def set_progress_mode(self, mode: str) -> str:
        """Switch display reporting mode between ``'summarized'`` and ``'verbose'``."""
        self.progress_mode = parse_progress_mode(mode, strict=True)
        return self.progress_mode

    def show_progress_update(
        self,
        stage_label: str,
        status: str,
        summary: str,
        *,
        step_index: Optional[int] = None,
        total_steps: Optional[int] = None,
        completed_steps: Optional[List[str]] = None,
        next_steps: Optional[List[str]] = None,
        rationale: Optional[str] = None,
    ) -> None:
        """Render a deduplicated stage progress update in summarized or verbose mode."""
        clean_summary = " ".join(str(summary or "").split())
        sig = (stage_label, status, clean_summary)
        if sig == self._last_progress_signature:
            return
        self._last_progress_signature = sig

        status_l = str(status or "").strip().lower()
        badge_color = {
            "completed": "green",
            "skipped": "yellow",
            "blocked": "red",
            "failed": "red",
            "in_progress": "cyan",
        }.get(status_l, "white")
        step_prefix = (
            f"[{step_index}/{total_steps}] "
            if step_index is not None and total_steps is not None
            else ""
        )
        status_tag = status_l.upper().replace("_", " ")

        if self.is_summarized:
            line = f"[{badge_color}]● {step_prefix}{stage_label} [{status_tag}][/{badge_color}]" + (
                f" — {clean_summary}" if clean_summary else ""
            )
            if rationale:
                line += f" [dim](why: {rationale})[/dim]"
            self.console.print(line)
            return

        lines = [
            f"[bold {badge_color}]{step_prefix}{stage_label} · {status_tag}[/bold {badge_color}]"
        ]
        if clean_summary:
            lines.append(f"[white]{clean_summary}[/white]")
        if rationale:
            lines.append(f"[cyan]Why:[/cyan] {rationale}")
        if completed_steps:
            lines.append(f"[green]Completed:[/green] {', '.join(completed_steps)}")
        if next_steps:
            lines.append(f"[yellow]Next:[/yellow] {', '.join(next_steps)}")
        self.console.print(Panel("\n".join(lines), border_style=badge_color))

    def show_decision_rationale(
        self,
        title: str,
        decision: str,
        rationale: str,
        *,
        constraints: Optional[List[str]] = None,
    ) -> None:
        """Render a concise, observable decision explanation (never private chain-of-thought)."""
        clean_rationale = " ".join(str(rationale or "").split())
        if self.is_summarized:
            msg = f"[bold cyan]Decision — {title}:[/bold cyan] {decision}"
            if clean_rationale:
                msg += f" [dim]({clean_rationale})[/dim]"
            self.console.print(msg)
            return

        lines = [f"[bold white]Decision:[/bold white] [bold green]{decision}[/bold green]"]
        if clean_rationale:
            lines.append(f"[bold white]Rationale:[/bold white] {clean_rationale}")
        clean_constraints = [str(c).strip() for c in (constraints or []) if str(c).strip()]
        if clean_constraints:
            lines.append("[bold white]Constraints:[/bold white] " + "; ".join(clean_constraints))
        self.console.print(
            Panel(
                "\n".join(lines),
                title=f"[bold cyan]Decision Rationale: {title}[/bold cyan]",
                border_style="cyan",
            )
        )

    def show_progress_event(
        self,
        kind: str,
        title: str,
        detail: str,
        *,
        impact: Optional[str] = None,
        attempt: Optional[int] = None,
        max_attempts: Optional[int] = None,
    ) -> None:
        """Surface a blocker, retry, or material plan change promptly."""
        norm_kind = str(kind or "info").strip().lower()
        color, label = {
            "blocker": ("red", "BLOCKER"),
            "retry": ("yellow", "RETRY"),
            "plan_change": ("magenta", "PLAN UPDATE"),
        }.get(norm_kind, ("cyan", "UPDATE"))
        attempt_str = (
            f" (attempt {attempt}/{max_attempts})"
            if attempt is not None and max_attempts is not None
            else (f" (attempt {attempt})" if attempt is not None else "")
        )
        clean_detail = " ".join(str(detail or "").split())
        clean_impact = " ".join(str(impact or "").split())

        if self.is_summarized:
            msg = f"[bold {color}]{label}{attempt_str} — {title}:[/bold {color}] {clean_detail}"
            if clean_impact:
                msg += f" [dim](impact: {clean_impact})[/dim]"
            self.console.print(msg)
            return

        lines = [f"[white]{clean_detail}[/white]"]
        if clean_impact:
            lines.append(f"[bold {color}]Impact:[/bold {color}] {clean_impact}")
        self.console.print(
            Panel(
                "\n".join(lines),
                title=f"[bold {color}]{label}{attempt_str}: {title}[/bold {color}]",
                border_style=color,
            )
        )

    def show_completion_summary(self, summary: Dict[str, Any]) -> None:
        """Display a completion summary distinguishing completed, skipped, and blocked/failed work."""
        if not isinstance(summary, dict) or not summary:
            return
        final_status = str(summary.get("final_status") or "completed").upper()
        is_ok = final_status == "COMPLETED"
        border = "yellow" if summary.get("is_dry_run") and is_ok else ("green" if is_ok else "red")
        completed = list(summary.get("completed") or [])
        skipped = list(summary.get("skipped") or [])
        blocked = list(summary.get("blocked_or_failed") or [])
        files = list(summary.get("files") or [])
        artifacts = dict(summary.get("artifacts") or {})
        totals = dict(summary.get("totals") or {})

        if self.is_summarized:
            parts = [f"[bold {border}]Summary [{final_status}][/bold {border}]"]
            parts.append(f"completed={len(completed)}")
            if skipped:
                parts.append(f"skipped={len(skipped)}")
            if blocked:
                parts.append(f"blocked/failed={len(blocked)}")
            if files:
                parts.append(f"files={len(files)}")
            if totals.get("wall_duration_seconds"):
                parts.append(f"{float(totals['wall_duration_seconds']):.2f}s")
            self.console.print(" | ".join(parts))
            if blocked:
                self.console.print(f"[red]  Blocked/Failed:[/red] {'; '.join(blocked[:3])}")
            if artifacts:
                art_str = ", ".join(f"{k}={v}" for k, v in artifacts.items())
                self.console.print(f"[cyan]  Artifacts:[/cyan] {art_str}")
            return

        lines: List[str] = [f"[bold {border}]Status:[/bold {border}] {final_status}"]
        if completed:
            lines.append("[bold green]Completed:[/bold green]")
            lines.extend(f"  - {item}" for item in completed)
        if skipped:
            lines.append("[bold yellow]Skipped:[/bold yellow]")
            lines.extend(f"  - {item}" for item in skipped)
        if blocked:
            lines.append("[bold red]Blocked / Failed:[/bold red]")
            lines.extend(f"  - {item}" for item in blocked)
        if files:
            lines.append(f"[bold cyan]Files ({len(files)}):[/bold cyan] {', '.join(files[:12])}")
        if artifacts:
            lines.append("[bold cyan]Artifacts:[/bold cyan]")
            lines.extend(f"  - {k}: {v}" for k, v in artifacts.items())
        if totals:
            lines.append(
                f"[dim]Totals: {float(totals.get('wall_duration_seconds', 0.0)):.2f}s wall | "
                f"{int(totals.get('total_model_calls', 0))} LLM call(s) | "
                f"{int(totals.get('total_tokens', 0)):,} token(s)[/dim]"
            )
        self.console.print(
            Panel(
                "\n".join(lines),
                title="[bold white]Task Completion Summary[/bold white]",
                border_style=border,
            )
        )

    def show_task_header(self, task: str, repo_path: str, allowed_directory: str):
        if self.is_summarized:
            self.console.print(
                f"[bold blue][Swainiti · summarized][/bold blue] [bold white]Task:[/bold white] {task} "
                f"[dim](workspace: {repo_path})[/dim]"
            )
            return
        self.console.print(
            Panel(
                f"[bold blue]Swainiti[/bold blue]\n"
                f"[bold white]Workspace (Modifiable):[/bold white] {repo_path}\n"
                f"[bold white]Allowed Directory (Read-Only):[/bold white] {allowed_directory}\n"
                f"[bold white]Task:[/bold white] {task}",
                border_style="blue",
            )
        )

    def show_complexity(self, complexity: str):
        self.console.print(
            f"[bold green]Task Complexity Evaluated:[/bold green] [bold cyan]{complexity}[/bold cyan]"
        )

    def show_bootstrap_config(self, bootstrap_config: Dict[str, str]):
        if self.is_summarized:
            framework = bootstrap_config.get("framework", "Framework")
            details = ", ".join(f"{k}={v}" for k, v in bootstrap_config.items() if k != "framework")
            self.console.print(
                f"[bold green]Bootstrap:[/bold green] {framework}"
                + (f" [dim]({details})[/dim]" if details else "")
            )
            return
        table = Table(title="[bold green]Resolved Framework Bootstrap Configuration[/bold green]")
        table.add_column("Parameter", style="cyan")
        table.add_column("Selection", style="green")
        for key, val in bootstrap_config.items():
            table.add_row(key.replace("_", " ").title(), str(val))
        self.console.print(table)

    def show_model_selection(self, model_name: str, model_override: Optional[str] = None):
        if model_override:
            self.console.print(
                f"[bold yellow]Model override active:[/bold yellow] [bold cyan]{model_name}[/bold cyan]"
            )
        self.console.print(
            f"[bold green]Selected Model Client:[/bold green] [bold cyan]{model_name}[/bold cyan]\n"
        )

    def show_step_header(self, title: str, subtitle: Optional[str] = None):
        if self.is_summarized:
            sig = (title, subtitle or "")
            if sig == self._last_step_header:
                return
            self._last_step_header = sig
            line = f"[bold yellow]▸ {title}[/bold yellow]"
            if subtitle:
                line += f" [dim]— {subtitle}[/dim]"
            self.console.print(line)
            return
        body = f"[bold yellow]{title}[/bold yellow]"
        if subtitle:
            body += f"\n[cyan]{subtitle}[/cyan]"
        self.console.print(Panel(body, border_style="yellow"))

    def show_plan(self, plan: str, plan_file_path: str):
        if self.is_summarized:
            line_count = len((plan or "").splitlines())
            self.console.print(
                f"[bold green]Plan saved[/bold green] ({line_count} lines) -> {plan_file_path}"
            )
            return
        self.console.print(
            Panel(
                Markdown(plan),
                title="[bold green]Implementation Plan[/bold green]",
                border_style="green",
            )
        )
        self.console.print(f"[bold green]Plan saved to {plan_file_path}[/bold green]")

    def show_spec(self, spec: str, spec_file_path: str):
        if self.is_summarized:
            line_count = len((spec or "").splitlines())
            self.console.print(
                f"[bold green]Spec saved[/bold green] ({line_count} lines) -> {spec_file_path}"
            )
            return
        self.console.print(
            Panel(
                Markdown(spec),
                title="[bold green]Technical Specification[/bold green]",
                border_style="green",
            )
        )
        self.console.print(f"[bold green]Spec saved to {spec_file_path}[/bold green]")

    def show_task_dag(self, subtasks: List[Any]):
        """Display the topological sub-task dependency DAG before coding begins."""
        if not subtasks:
            return
        if self.is_summarized:
            ids = ", ".join(str(st.id) for st in subtasks[:8])
            if len(subtasks) > 8:
                ids += ", ..."
            self.console.print(
                f"[bold cyan]Sub-Task DAG:[/bold cyan] {len(subtasks)} sub-task(s) ({ids})"
            )
            return
        table = Table(title="Sub-Task Execution Plan (Dependency DAG)")
        table.add_column("ID", style="cyan")
        table.add_column("Sub-Task", style="white")
        table.add_column("Complexity", style="yellow")
        table.add_column("Depends On", style="magenta")
        table.add_column("Target Files", style="green")
        for st in subtasks:
            deps = ", ".join(st.depends_on) if getattr(st, "depends_on", None) else "-"
            files = ", ".join(st.target_files[:3]) if getattr(st, "target_files", None) else "-"
            table.add_row(str(st.id), str(st.title), str(st.complexity), deps, files)
        self.console.print(table)

    def show_subtask_start(
        self,
        subtask_id: str,
        title: str,
        complexity: str,
        model_name: str,
        index: int,
        total: int,
    ):
        self.console.print(
            f"[bold cyan]Sub-Task [{index}/{total}] {subtask_id}[/bold cyan] "
            f"[bold yellow]({complexity})[/bold yellow] -> "
            f"[bold green]{model_name}[/bold green]: {title}"
        )

    def show_generated_files(self, generated_files: Dict[str, str], raw_response: str):
        if not generated_files:
            self.console.print(
                "[bold red]Warning: Coder did not output any files in the expected format [FILE: path]...[/bold red]"
            )
            if not self.is_summarized:
                self.console.print("[yellow]Raw coder response structure check:[/yellow]")
                self.console.print(raw_response[:500] + "...")
        elif self.is_summarized:
            preview = ", ".join(list(generated_files.keys())[:6])
            if len(generated_files) > 6:
                preview += ", ..."
            self.console.print(
                f"[bold green]Generated {len(generated_files)} file(s):[/bold green] {preview}"
            )
        else:
            self.console.print(
                f"[bold green]Coder generated {len(generated_files)} files:[/bold green]"
            )
            for fp in generated_files.keys():
                self.console.print(f" - [cyan]{fp}[/cyan]")

    def show_pre_review_files(
        self,
        summary_records: List[Dict[str, str]],
        generated_files: Dict[str, str],
        sandbox_read_only: bool,
    ):
        if self.is_summarized:
            if sandbox_read_only:
                self.console.print(
                    f"[bold yellow]Dry-run preview:[/bold yellow] {len(generated_files)} file(s) not written (read-only sandbox)"
                )
            elif generated_files:
                self.console.print(
                    f"[bold cyan]Staged {len(generated_files)} file(s) for review[/bold cyan]"
                )
            return
        if sandbox_read_only:
            self.console.print(
                "[bold red]Sandbox Protection Active: Current directory is read-only. Previewing writes.[/bold red]"
            )
            for rel_path, content in generated_files.items():
                self.console.print(
                    Panel(content, title=f"[cyan]File Preview: {rel_path}[/cyan] (Read-Only Mode)")
                )
        else:
            table = Table(title="Generated Code Files Staged (Pre-Review)")
            table.add_column("File Path", style="cyan")
            table.add_column("Action", style="green")
            table.add_column("Size (chars)", style="magenta")
            for rec in summary_records:
                table.add_row(rec["path"], rec["action"], rec["size"])
            if len(generated_files) > 0:
                self.console.print(table)

    def show_review_report(self, report: str, attempt: int):
        if self.is_summarized:
            verdict = (
                "APPROVED" if "APPROVED" in str(report or "").upper() else "REVISIONS REQUESTED"
            )
            color = "green" if verdict == "APPROVED" else "yellow"
            self.console.print(
                f"[bold {color}]Reviewer (Attempt {attempt}):[/bold {color}] {verdict}"
            )
            return
        self.console.print(
            Panel(
                Markdown(report),
                title=f"[bold green]Reviewer Report (Attempt {attempt})[/bold green]",
                border_style="green",
            )
        )

    def show_promoted_files(
        self,
        summary_records: List[Dict[str, Any]],
        repo_path: str,
        sandbox_read_only: bool,
    ):
        if self.is_summarized:
            if sandbox_read_only:
                self.console.print(
                    "[bold yellow]Dry-run mode:[/bold yellow] approved files left in staging (read-only sandbox)"
                )
            elif summary_records:
                self.console.print(
                    f"[bold green]✓ Promoted {len(summary_records)} approved file(s) to {repo_path}[/bold green]"
                )
            return
        self.show_step_header(
            f"Step 3.5: Promoting approved code changes from staging to target directory ({repo_path})..."
        )
        if sandbox_read_only:
            self.console.print(
                "[bold yellow]Dry-Run Mode: Staged files were not promoted to target directory due to read-only sandbox.[/bold yellow]"
            )
            return

        table = Table(title="Approved Code Files Moved to Target Directory (Post-Review)")
        table.add_column("Target File Path", style="cyan")
        table.add_column("Action", style="green")
        table.add_column("Size (chars)", style="magenta")
        for rec in summary_records:
            table.add_row(rec["path"], f"Promoted ({rec['action']})", rec["size"])
        if summary_records:
            self.console.print(table)
            self.console.print(
                f"[bold green]✓ Moved {len(summary_records)} approved file(s) from staging into {repo_path}[/bold green]"
            )

    def show_qa_report(self, result: Any, attempt: int = 1) -> None:
        passed = bool(getattr(result, "passed", False))
        border = "green" if passed else "red"
        verdict = "PASSED" if passed else "FAILED"
        if self.is_summarized:
            self.console.print(
                f"[bold {border}]QA Gate (Attempt {attempt}): {verdict}[/bold {border}] — "
                f"{getattr(result, 'tests_run', 0)} test(s), "
                f"{getattr(result, 'failures', 0)} failure(s), "
                f"{getattr(result, 'errors', 0)} error(s), "
                f"{float(getattr(result, 'duration_seconds', 0.0)):.2f}s"
            )
            return
        lines = [
            f"Verdict: {verdict}",
            f"Compiled: {getattr(result, 'compiled', False)} | Built: {getattr(result, 'built', False)} | Tests Passed: {getattr(result, 'tests_passed', False)}",
            f"Tests Run: {getattr(result, 'tests_run', 0)} (failures={getattr(result, 'failures', 0)}, errors={getattr(result, 'errors', 0)}, skipped={getattr(result, 'skipped', 0)})",
            f"Duration: {float(getattr(result, 'duration_seconds', 0.0)):.2f}s",
            f"Summary: {getattr(result, 'summary', '')}",
        ]
        self.console.print(
            Panel(
                "\n".join(lines),
                title=f"QA Build & Test Gate (Attempt {attempt})",
                border_style=border,
            )
        )

    def show_execution_summary(self, execution_stats: Optional[Dict[str, Any]]) -> None:
        """Display a compact CLI summary of stage-level and per-agent token & timing metrics."""
        if not isinstance(execution_stats, dict):
            return
        total_calls = int(execution_stats.get("total_model_calls") or 0)
        stage_summary = execution_stats.get("stage_summary")
        agent_summary = execution_stats.get("agent_summary") or execution_stats.get(
            "tokens_by_agent"
        )
        if total_calls <= 0 and not stage_summary and not agent_summary:
            return

        tot_in = int(execution_stats.get("total_input_tokens") or 0)
        tot_out = int(execution_stats.get("total_output_tokens") or 0)
        tot_think = int(execution_stats.get("total_thinking_tokens") or 0)
        tot_all = int(execution_stats.get("total_tokens") or 0)
        tot_model_dur = float(execution_stats.get("total_model_duration_seconds") or 0.0)
        tot_wall_dur = float(execution_stats.get("total_wall_duration_seconds") or tot_model_dur)
        tot_runs = int(execution_stats.get("total_agent_runs") or 0)

        if self.is_summarized:
            self.console.print(
                f"[dim]Totals: {tot_wall_dur:.2f}s wall | {total_calls} LLM call(s) | "
                f"{tot_all:,} token(s)[/dim]"
            )
            return

        if isinstance(stage_summary, dict) and stage_summary:
            stage_table = Table(title="Stage Execution Summary")
            stage_table.add_column("Stage", style="cyan")
            stage_table.add_column("Wall Time", style="yellow")
            stage_table.add_column("LLM Calls", style="white")
            stage_table.add_column("Attempts", style="magenta")
            stage_table.add_column("Tokens (In/Out/Think/Total)", style="green")
            total_attempts = 0
            for s_info in stage_summary.values():
                if not isinstance(s_info, dict):
                    continue
                label = str(s_info.get("label") or s_info.get("stage") or "unknown")
                wall_s = float(s_info.get("wall_duration_seconds") or 0.0)
                calls = int(s_info.get("model_calls") or 0)
                attempts = len(s_info.get("attempts") or [])
                total_attempts += attempts
                in_t = int(s_info.get("input_tokens") or 0)
                out_t = int(s_info.get("output_tokens") or 0)
                think_t = int(s_info.get("thinking_tokens") or 0)
                tot_t = int(s_info.get("total_tokens") or 0)
                stage_table.add_row(
                    label,
                    f"{wall_s:.2f}s",
                    str(calls),
                    str(attempts),
                    f"{in_t:,} / {out_t:,} / {think_t:,} / {tot_t:,}",
                )
            stage_table.add_row(
                "[bold]GRAND TOTAL[/bold]",
                f"[bold]{tot_wall_dur:.2f}s[/bold]",
                f"[bold]{total_calls}[/bold]",
                f"[bold]{total_attempts}[/bold]",
                f"[bold]{tot_in:,} / {tot_out:,} / {tot_think:,} / {tot_all:,}[/bold]",
            )
            self.console.print(stage_table)

        if isinstance(agent_summary, dict) and agent_summary:
            agent_table = Table(title="Agent Token & Timing Summary")
            agent_table.add_column("Agent", style="cyan")
            agent_table.add_column("Runs", style="blue")
            agent_table.add_column("LLM Calls", style="white")
            agent_table.add_column("Input", style="green")
            agent_table.add_column("Output", style="green")
            agent_table.add_column("Thinking", style="magenta")
            agent_table.add_column("Total Tokens", style="bold green")
            agent_table.add_column("Duration", style="yellow")
            sum_runs = 0
            for ag_name, ag_info in agent_summary.items():
                if not isinstance(ag_info, dict):
                    continue
                llm_calls = int(ag_info.get("llm_calls") or ag_info.get("calls") or 0)
                runs = int(ag_info.get("runs") or llm_calls)
                sum_runs += runs
                agent_table.add_row(
                    str(ag_name),
                    str(runs),
                    str(llm_calls),
                    f"{int(ag_info.get('input_tokens') or 0):,}",
                    f"{int(ag_info.get('output_tokens') or 0):,}",
                    f"{int(ag_info.get('thinking_tokens') or 0):,}",
                    f"{int(ag_info.get('total_tokens') or 0):,}",
                    f"{float(ag_info.get('duration_seconds') or 0.0):.2f}s",
                )
            agent_table.add_row(
                "[bold]GRAND TOTAL[/bold]",
                f"[bold]{tot_runs or sum_runs}[/bold]",
                f"[bold]{total_calls}[/bold]",
                f"[bold]{tot_in:,}[/bold]",
                f"[bold]{tot_out:,}[/bold]",
                f"[bold]{tot_think:,}[/bold]",
                f"[bold]{tot_all:,}[/bold]",
                f"[bold]{tot_model_dur:.2f}s[/bold]",
            )
            self.console.print(agent_table)

    def show_task_failed(self, reason: str) -> None:
        self.console.print(
            Panel(
                f"[bold red]{reason}[/bold red]",
                border_style="red",
            )
        )

    def show_task_completed(self, is_dry_run: bool = False):
        if is_dry_run:
            self.console.print(
                Panel(
                    "[bold yellow]Swainiti completed the run, but did not write to disk due to sandbox permissions.[/bold yellow]",
                    border_style="yellow",
                )
            )
        else:
            self.console.print(
                Panel(
                    "[bold green]Coding Task Completed successfully![/bold green]",
                    border_style="green",
                )
            )

    def show_task_interrupted(
        self,
        *,
        task_id: Optional[str],
        task_name: str,
        task_description: str,
        stage: str,
        plan_path: Optional[str] = None,
        spec_path: Optional[str] = None,
        staged_count: int = 0,
    ) -> None:
        lines = [
            f"[bold white]Task:[/bold white] {task_description}",
            f"[bold white]Task ID:[/bold white] {task_id or 'pending'} | [bold white]Stage:[/bold white] {stage} | [bold white]Staged Files:[/bold white] {staged_count}",
        ]
        if plan_path:
            lines.append(f"[bold white]Plan File:[/bold white] {plan_path}")
        if spec_path:
            lines.append(f"[bold white]Spec File:[/bold white] {spec_path}")
        lines.append(
            "\n[cyan]Options:[/cyan] [bold green]refine[/bold green] (update plan/spec or give instructions) | "
            "[bold yellow]continue[/bold yellow] (resume as-is) | [bold red]stop[/bold red] (pause or discard WIP)"
        )
        self.console.print(
            Panel(
                "\n".join(lines),
                title="[bold yellow]Task Execution Paused (Interrupted)[/bold yellow]",
                border_style="yellow",
            )
        )

    def show_refinement_analysis(
        self,
        analysis: Any,
        *,
        plan_diff_stats: tuple[int, int] = (0, 0),
        spec_diff_stats: tuple[int, int] = (0, 0),
    ) -> None:
        lines = [
            f"[bold white]Detected Delta:[/bold white] {getattr(analysis, 'change_summary', '')}",
            f"[bold white]Understood Intent:[/bold white] {getattr(analysis, 'inferred_intent', '')}",
            f"[bold white]Scope:[/bold white] [bold cyan]{getattr(analysis, 'change_scope', 'SPEC_UPDATE')}[/bold cyan] | "
            f"[bold white]Resume From:[/bold white] [bold green]{getattr(analysis, 'restart_from', 'coder')}[/bold green] | "
            f"[bold white]Confidence:[/bold white] {getattr(analysis, 'confidence', 'MEDIUM')}",
        ]
        diff_parts = []
        if plan_diff_stats != (0, 0):
            diff_parts.append(f"plan.md (+{plan_diff_stats[0]}/-{plan_diff_stats[1]})")
        if spec_diff_stats != (0, 0):
            diff_parts.append(f"spec.md (+{spec_diff_stats[0]}/-{spec_diff_stats[1]})")
        if diff_parts:
            lines.append("[bold white]Artifact Diffs:[/bold white] " + ", ".join(diff_parts))
        affected = list(getattr(analysis, "affected_files", []) or [])
        if affected:
            lines.append("[bold white]Affected Files:[/bold white] " + ", ".join(affected[:8]))
        obsolete = list(getattr(analysis, "obsolete_files", []) or [])
        if obsolete:
            lines.append(
                "[bold red]Obsolete Staged Files to Remove:[/bold red] " + ", ".join(obsolete[:8])
            )
        questions = list(getattr(analysis, "clarifying_questions", []) or [])
        if questions:
            lines.append("\n[bold yellow]Double-Check Questions:[/bold yellow]")
            for idx, q in enumerate(questions, start=1):
                lines.append(f"  {idx}. {q}")
        self.console.print(
            Panel(
                "\n".join(lines),
                title="[bold cyan]Refinement Delta & Intent Analysis[/bold cyan]",
                border_style="cyan",
            )
        )

    def show_resume_hint(
        self,
        resume_command: str,
        *,
        task_id: Optional[str] = None,
        reason: str = "Task paused",
    ) -> None:
        id_line = f"[bold white]Task ID:[/bold white] {task_id}\n" if task_id else ""
        self.console.print(
            Panel(
                f"[bold yellow]{reason}.[/bold yellow]\n"
                f"{id_line}"
                f"[bold white]Resume Command:[/bold white] [bold green]{resume_command}[/bold green]",
                title="[bold cyan]Resume Later[/bold cyan]",
                border_style="cyan",
            )
        )

    def show_wip_cleaned(self, task_name: str, removed_path: Optional[str] = None) -> None:
        detail = f" ({removed_path})" if removed_path else ""
        self.console.print(
            Panel(
                f"[bold green]Task stopped and WIP cleaned up for '{task_name}'{detail}.[/bold green]",
                title="[bold yellow]WIP Cleaned Up[/bold yellow]",
                border_style="yellow",
            )
        )

    def show_brownfield_localization(self, localization: Dict[str, Any]) -> None:
        """Render discovered brownfield target modules, files, references, and tests."""
        if not isinstance(localization, dict) or not localization:
            return
        if self.is_summarized:
            target_n = len(localization.get("target_files") or [])
            test_n = len(localization.get("related_test_files") or [])
            self.console.print(
                f"[bold cyan]Localized:[/bold cyan] {target_n} target file(s), {test_n} related test(s)"
            )
            return
        lines: List[str] = []
        intent = str(localization.get("understood_intent") or "").strip()
        if intent:
            lines.append(f"[bold white]Understood Intent:[/bold white] {intent}")
        modules = list(localization.get("target_modules") or [])
        if modules:
            lines.append(f"[bold white]Target Modules:[/bold white] {', '.join(modules[:6])}")
        targets = list(localization.get("target_files") or [])
        if targets:
            lines.append(
                f"[bold green]Target Files ([MODIFY]):[/bold green] {', '.join(targets[:8])}"
            )
        new_files = list(localization.get("new_files") or [])
        if new_files:
            lines.append(
                f"[bold cyan]Proposed New Files ([NEW]):[/bold cyan] {', '.join(new_files[:6])}"
            )
        refs = list(localization.get("reference_files") or [])
        if refs:
            lines.append(f"[bold yellow]Reference / Callers:[/bold yellow] {', '.join(refs[:6])}")
        tests = list(localization.get("related_test_files") or [])
        if tests:
            lines.append(
                f"[bold magenta]Related Existing Tests:[/bold magenta] {', '.join(tests[:6])}"
            )
        if lines:
            self.console.print(
                Panel(
                    "\n".join(lines),
                    title="[bold cyan]Brownfield Codebase Localization[/bold cyan]",
                    border_style="cyan",
                )
            )
