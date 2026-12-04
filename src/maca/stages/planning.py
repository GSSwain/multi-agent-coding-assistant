import os
from typing import Any, Dict, List, Optional, Tuple, cast

from maca.agents.clarifier import ClarifierAgent
from maca.agents.planner import PlannerAgent
from maca.agents.researcher import ResearcherAgent
from maca.agents.spec import SpecAgent
from maca.context import TaskContext
from maca.model_knowledge import evaluate_model_tech_coverage, get_client_model_info
from maca.repo_summarizer import build_repo_map
from maca.research_trace import A2AResearchTrace, record_research_trace
from maca.rich_compat import Console, Prompt
from maca.stages.common import (
    _get_orch_attr,
    _is_mock,
    build_tech_context_from_bootstrap,
    format_bootstrap_task_description,
    record_step_progress,
)

console = Console()


class PlanningStage:
    """Manages task classification, implementation planning, and technical specification

    generation including interactive human approval checkpoints.
    """

    def __init__(self, orchestrator: Any):
        self.orch = orchestrator

    def classify_task(self, task_description: str, task_context: TaskContext) -> str:
        with console.status("[bold yellow]Evaluating task complexity...", spinner="dots"):
            evaluator = self.orch.evaluator
            complexity = evaluator.evaluate(task_description)

        task_context.complexity = complexity
        task_context.update_agent(
            "task_classifier",
            completed=True,
            summary=f"Complexity evaluated as {complexity}",
            details={"complexity": complexity},
        )
        self.orch.display.show_complexity(complexity)
        return str(complexity)

    def clarify_task(
        self,
        task_description: str,
        task_context: TaskContext,
        client: Any = None,
        model_name: Optional[str] = None,
        interactive: bool = True,
    ) -> Optional[Dict[str, str]]:
        prompt_cls = _get_orch_attr("Prompt", Prompt)
        prompt_ask_fn = getattr(prompt_cls, "ask", None) if interactive else None

        clarifier_client = client or getattr(
            getattr(self.orch, "evaluator", None), "gemma_client", None
        )
        if not clarifier_client or not hasattr(clarifier_client, "generate"):
            from maca.models.local_gemma import LocalGemmaClient

            clarifier_client = LocalGemmaClient()

        clarifier_cls = _get_orch_attr("ClarifierAgent", ClarifierAgent)
        clarifier_agent = clarifier_cls(clarifier_client, repo_path=self.orch.repo_path)

        bootstrap_config = clarifier_agent.clarify(
            task_description=task_description,
            prompt_ask_fn=prompt_ask_fn,
            interactive=interactive,
            task_name=task_context.task_name,
        )

        if bootstrap_config:
            framework = bootstrap_config.get("framework", "Framework")
            self.orch.display.show_step_header(
                "Step 0.5: Framework Bootstrap Clarification",
                f"Configuring architectural choices for {framework}",
            )
            task_context.bootstrap_config = bootstrap_config

            bootstrap_research = getattr(clarifier_agent, "last_bootstrap_research", None)
            if not isinstance(bootstrap_research, dict):
                bootstrap_research = None
            tech_context = build_tech_context_from_bootstrap(
                bootstrap_config, bootstrap_research=bootstrap_research
            )
            task_context.tech_context = tech_context

            # Feed user-selected versions & prior choices back to ResearcherAgent to:
            # 1) Check whether the active model was trained on the chosen version(s)
            # 2) Verify compatibility across all choices and determine compatible build tool versions
            #    (via the model directly if trained on those versions, or via official web research if post-cutoff)
            target_client = client or clarifier_client
            clarifier_is_mocked = _is_mock(clarifier_cls) or _is_mock(clarifier_agent)
            researcher = (
                getattr(clarifier_agent, "_researcher_agent", None)
                if not clarifier_is_mocked
                else None
            )
            if researcher is None or not hasattr(researcher, "validate_bootstrap_compatibility"):
                researcher = ResearcherAgent(
                    target_client,
                    repo_path=self.orch.repo_path,
                    allowed_directory=self.orch.allowed_directory,
                )

            compat_report: Optional[Dict[str, Any]] = None
            if not clarifier_is_mocked:
                try:
                    compat_report = researcher.validate_bootstrap_compatibility(
                        bootstrap_config=bootstrap_config,
                        tech_context=tech_context,
                        model_client=target_client,
                        task_name=task_context.task_name,
                        interactive=False if not interactive else None,
                    )
                except Exception:
                    compat_report = None

            if isinstance(compat_report, dict):
                compat_build_ver = str(
                    compat_report.get("compatible_build_tool_version") or ""
                ).strip()
                if compat_build_ver:
                    tech_context["build_tool_version"] = compat_build_ver
                    bt_l = str(bootstrap_config.get("build_tool") or "").lower()
                    if "gradle" in bt_l:
                        bootstrap_config["gradle_version"] = compat_build_ver
                    elif "maven" in bt_l:
                        bootstrap_config["maven_version"] = compat_build_ver

                issues = compat_report.get("issues") or []
                adjustments = compat_report.get("recommended_adjustments") or {}
                if issues and adjustments and interactive and prompt_ask_fn:
                    adj_desc = ", ".join(f"{k}={v}" for k, v in adjustments.items())
                    issue_desc = "; ".join(str(i) for i in issues)
                    try:
                        apply_ans = prompt_ask_fn(
                            f"\n[bold yellow]Compatibility warning:[/bold yellow] {issue_desc}\n"
                            f"[cyan]Apply recommended compatible adjustment ({adj_desc})? (y/n)[/cyan]",
                            choices=["y", "n"],
                            default="y",
                        )
                        if str(apply_ans or "").strip().lower() in ("y", "yes"):
                            bootstrap_config.update(
                                {str(k): str(v) for k, v in adjustments.items()}
                            )
                            compat_report["compatible"] = True
                            compat_report["applied_adjustments"] = dict(adjustments)
                    except Exception:
                        pass

                merged_research = dict(bootstrap_research or {})
                if compat_report.get("chosen_versions"):
                    merged_research["versions"] = compat_report["chosen_versions"]
                tech_context = build_tech_context_from_bootstrap(
                    bootstrap_config, bootstrap_research=merged_research
                )
                if compat_build_ver and not tech_context.get("build_tool_version"):
                    tech_context["build_tool_version"] = compat_build_ver
                tech_context["compatibility"] = {
                    "compatible": compat_report.get("compatible", True),
                    "checked_via": compat_report.get("checked_via", "model"),
                    "compatible_build_tool_version": compat_build_ver,
                    "issues": list(issues),
                    "recommended_adjustments": dict(adjustments),
                    "notes": list(compat_report.get("notes") or []),
                }
                task_context.bootstrap_config = bootstrap_config
                task_context.tech_context = tech_context
                coverage_dict = dict(compat_report.get("model_coverage") or {})
            else:
                model_id, model_cutoff, is_local = get_client_model_info(target_client)
                versions_map = tech_context.get("versions") or {}
                coverage = evaluate_model_tech_coverage(
                    model_id=model_id,
                    model_cutoff=model_cutoff,
                    tech_versions=versions_map,
                    is_local_model=is_local,
                )
                coverage_dict = coverage.to_dict()

            coverage_dict["examples_injected"] = False

            if coverage_dict.get("needs_examples") and not clarifier_is_mocked:
                techs_needing_examples = list(
                    dict.fromkeys(
                        list(coverage_dict.get("post_cutoff_technologies") or [])
                        + list(coverage_dict.get("uncertain_technologies") or [])
                    )
                )
                target_versions_map = {
                    k: str(v.get("version", ""))
                    for k, v in (tech_context.get("versions") or {}).items()
                    if isinstance(v, dict) and v.get("version")
                }
                try:
                    examples = researcher.get_version_examples(
                        techs_needing_examples,
                        interactive=False if not interactive else None,
                        target_versions=target_versions_map,
                    )
                    if examples:
                        task_context.version_examples = examples
                        coverage_dict["examples_injected"] = True
                        _, _, is_local_flag = get_client_model_info(target_client)
                        record_research_trace(
                            self.orch.repo_path,
                            task_context.task_name,
                            A2AResearchTrace.create(
                                caller_agent="PlanningStage",
                                stage="cutoff_example_injection",
                                model_backend="local" if is_local_flag else "cloud",
                                query=(
                                    f"Model cutoff gap check ({coverage_dict.get('model_id')}, "
                                    f"cutoff={coverage_dict.get('model_knowledge_cutoff')}) for: "
                                    f"{', '.join(techs_needing_examples)}"
                                ),
                                tech_stack=target_versions_map,
                                sources=list(tech_context.get("official_sources") or []),
                                feedback=str(coverage_dict.get("reason") or ""),
                            ),
                        )
                except Exception:
                    pass

            task_context.model_coverage = coverage_dict

            record_step_progress(
                self.orch,
                task_context,
                "clarifier",
                "clarification",
                "COMPLETED",
                f"Resolved {framework} bootstrap configuration",
                details={
                    **bootstrap_config,
                    "model_coverage": coverage_dict,
                },
            )
            if hasattr(self.orch.display, "show_bootstrap_config"):
                self.orch.display.show_bootstrap_config(bootstrap_config)

        return cast(Optional[Dict[str, str]], bootstrap_config)

    def _get_effective_task_description(
        self, task_description: str, task_context: TaskContext, *, role: str = "general"
    ) -> str:
        return format_bootstrap_task_description(
            task_description,
            task_context.bootstrap_config,
            include_root_layout=True,
            task_context=task_context,
            role=role,
        )

    def plan_task(
        self,
        task_description: str,
        task_context: TaskContext,
        client: Any,
        model_name: str,
    ) -> Tuple[str, List[str]]:
        effective_task = self._get_effective_task_description(
            task_description, task_context, role="plan"
        )
        planner_cls = _get_orch_attr("PlannerAgent", PlannerAgent)
        planner = planner_cls(
            client, repo_path=self.orch.repo_path, allowed_directory=self.orch.allowed_directory
        )
        if _is_mock(planner.list_files):
            repo_files = planner.list_files(self.orch.repo_path)
        elif task_context.bootstrap_config:
            repo_files = []
        else:
            repo_files = self.orch.workspace.list_files()

        repo_map = ""
        if (
            repo_files
            and not _is_mock(planner_cls)
            and not _is_mock(planner.run)
            and not _is_mock(self.orch.workspace)
            and not _is_mock(self.orch.workspace.read_file)
        ):
            repo_map = build_repo_map(repo_files, self.orch.workspace.read_file)

        self.orch.display.show_step_header("Step 1: Planner Agent starting...")
        with console.status(
            "[bold yellow]Planner Agent is generating the implementation plan...[/bold yellow]",
            spinner="dots",
        ):
            if _is_mock(planner_cls) or _is_mock(planner.run):
                plan = planner.run(
                    effective_task,
                    repo_files,
                    history=self.orch.conversation_history,
                    task_name=task_context.task_name,
                )
            else:
                plan = planner.run(
                    effective_task,
                    repo_files,
                    history=self.orch.conversation_history,
                    task_name=task_context.task_name,
                    repo_map=repo_map,
                )

        plan_rel_path = os.path.join(".maca", task_context.task_name, "plan.md")
        self.orch.workspace.write_file(plan_rel_path, plan)
        self.orch.display.show_plan(plan, os.path.join(self.orch.repo_path, plan_rel_path))

        task_context.plan = plan
        record_step_progress(
            self.orch,
            task_context,
            "planner",
            "planning",
            "COMPLETED",
            "Generated structured implementation plan",
            details={"plan_file": plan_rel_path},
            file_path=plan_rel_path,
        )
        return plan, repo_files

    def generate_spec(
        self,
        task_description: str,
        plan: str,
        complexity: str,
        client: Any,
        model_name: str,
        task_context: TaskContext,
    ) -> Tuple[str, str]:
        """Generate technical specification for MEDIUM+ tasks without blocking on HITL."""
        effective_task = self._get_effective_task_description(
            task_description, task_context, role="spec"
        )
        spec_cls = _get_orch_attr("SpecAgent", SpecAgent)
        self.orch.display.show_step_header("Step 1.5: Spec Agent starting...")
        with console.status(
            "[bold yellow]Spec Agent is generating the technical specification...[/bold yellow]",
            spinner="dots",
        ):
            spec_agent = spec_cls(
                client,
                repo_path=self.orch.repo_path,
                allowed_directory=self.orch.allowed_directory,
            )
            spec = spec_agent.run(
                effective_task,
                plan,
                history=self.orch.conversation_history,
                task_name=task_context.task_name,
            )

        spec_rel_path = os.path.join(".maca", task_context.task_name, "spec.md")
        self.orch.workspace.write_file(spec_rel_path, spec)
        self.orch.display.show_spec(spec, os.path.join(self.orch.repo_path, spec_rel_path))

        task_context.spec = spec
        record_step_progress(
            self.orch,
            task_context,
            "spec",
            "specification",
            "COMPLETED",
            "Generated technical specification",
            details={"spec_file": spec_rel_path},
            file_path=spec_rel_path,
        )
        return str(spec), spec_rel_path

    def reload_approved_spec(
        self,
        spec_rel_path: str,
        task_context: TaskContext,
        client: Any = None,
    ) -> Optional[str]:
        """Reload spec from disk after human review/edits during the ADK HITL pause."""
        spec_cls = _get_orch_attr("SpecAgent", SpecAgent)
        if _is_mock(spec_cls):
            reloaded = spec_cls(client, repo_path=self.orch.repo_path).read_file(
                os.path.join(self.orch.repo_path, spec_rel_path)
            )
            return str(reloaded) if reloaded is not None else task_context.spec
        reloaded = self.orch.workspace.read_file(spec_rel_path)
        if reloaded and not str(reloaded).startswith("Error"):
            return str(reloaded)
        return task_context.spec

    def spec_task(
        self,
        task_description: str,
        plan: str,
        complexity: str,
        client: Any,
        model_name: str,
        task_context: TaskContext,
    ) -> Optional[str]:
        plan_rel_path = os.path.join(".maca", task_context.task_name, "plan.md")
        if complexity == "SIMPLE":
            self.orch.display.show_step_header("Step 1.5: Spec Agent skipped for SIMPLE task...")
            task_context.spec = plan
            record_step_progress(
                self.orch,
                task_context,
                "spec",
                "specification",
                "SKIPPED_FOR_SIMPLE",
                "Skipped for SIMPLE task",
                file_path=plan_rel_path,
            )
            return plan

        _, spec_rel_path = self.generate_spec(
            task_description, plan, complexity, client, model_name, task_context
        )

        prompt_cls = _get_orch_attr("Prompt", Prompt)
        user_input = prompt_cls.ask(
            f"\n[bold yellow]Spec is ready for review at {spec_rel_path}[/bold yellow]\n[cyan]Modify it if needed. Press Enter to approve and continue, or type '/cancel' to abort[/cyan]"
        )
        if user_input.strip().lower() == "/cancel":
            console.print("[bold red]Task cancelled by user.[/bold red]")
            record_step_progress(
                self.orch,
                task_context,
                "spec",
                "specification",
                "CANCELLED_BY_USER",
                "Cancelled by user",
            )
            return None

        spec = self.reload_approved_spec(spec_rel_path, task_context, client=client)

        record_step_progress(
            self.orch,
            task_context,
            "spec",
            "specification",
            "APPROVED",
            "Approved by user",
            file_path=spec_rel_path,
        )
        return str(spec) if spec is not None else None
