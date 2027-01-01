import os
from typing import Any, Dict, List, Optional, Tuple, cast

from swainiti.agents.clarifier import ClarifierAgent
from swainiti.agents.codebase_explorer import CodebaseExplorerAgent, format_localization_context
from swainiti.agents.planner import PlannerAgent
from swainiti.agents.researcher import ResearcherAgent
from swainiti.agents.spec import SpecAgent
from swainiti.context import TaskContext
from swainiti.model_knowledge import (
    evaluate_model_tech_coverage,
    get_client_model_info,
    resolve_model_backend_and_name,
)
from swainiti.repo_summarizer import build_repo_map
from swainiti.research_trace import A2AResearchTrace, record_research_trace
from swainiti.rich_compat import Console, Prompt
from swainiti.stages.common import (
    _get_orch_attr,
    _is_mock,
    build_tech_context_from_bootstrap,
    format_bootstrap_task_description,
    record_step_progress,
)
from swainiti.tech_discovery import load_or_discover_repo_tech_stack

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

    def _resolve_clarifier_client(self, client: Any) -> Any:
        clarifier_client = client or getattr(
            getattr(self.orch, "evaluator", None), "gemma_client", None
        )
        if clarifier_client and hasattr(clarifier_client, "generate"):
            return clarifier_client
        from swainiti.models.local_llm import LocalOllamaClient

        return LocalOllamaClient()

    def _apply_compatibility_report(
        self,
        bootstrap_config: Dict[str, str],
        bootstrap_research: Optional[Dict[str, Any]],
        tech_context: Dict[str, Any],
        compat_report: Dict[str, Any],
        *,
        interactive: bool,
        prompt_ask_fn: Any,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        compat_build_ver = str(compat_report.get("compatible_build_tool_version") or "").strip()
        if compat_build_ver:
            tech_context["build_tool_version"] = compat_build_ver
            bt_lower = str(bootstrap_config.get("build_tool") or "").lower()
            if "gradle" in bt_lower:
                bootstrap_config["gradle_version"] = compat_build_ver
            elif "maven" in bt_lower:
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
                    bootstrap_config.update({str(k): str(v) for k, v in adjustments.items()})
                    compat_report["compatible"] = True
                    compat_report["applied_adjustments"] = dict(adjustments)
            except Exception:
                pass

        merged_research = dict(bootstrap_research or {})
        if compat_report.get("chosen_versions"):
            merged_research["versions"] = compat_report["chosen_versions"]
        updated_tech_context = build_tech_context_from_bootstrap(
            bootstrap_config, bootstrap_research=merged_research
        )
        if compat_build_ver and not updated_tech_context.get("build_tool_version"):
            updated_tech_context["build_tool_version"] = compat_build_ver
        updated_tech_context["compatibility"] = {
            "compatible": compat_report.get("compatible", True),
            "checked_via": compat_report.get("checked_via", "model"),
            "compatible_build_tool_version": compat_build_ver,
            "issues": list(issues),
            "recommended_adjustments": dict(adjustments),
            "notes": list(compat_report.get("notes") or []),
        }
        return updated_tech_context, dict(compat_report.get("model_coverage") or {})

    def _inject_cutoff_examples(
        self,
        researcher: Any,
        target_client: Any,
        tech_context: Dict[str, Any],
        coverage_dict: Dict[str, Any],
        task_context: TaskContext,
        *,
        interactive: bool,
    ) -> None:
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
            if not examples:
                return
            task_context.version_examples = examples
            coverage_dict["examples_injected"] = True
            cutoff_backend, cutoff_model = resolve_model_backend_and_name(target_client)
            record_research_trace(
                self.orch.repo_path,
                task_context.task_name,
                A2AResearchTrace.create(
                    caller_agent="PlanningStage",
                    stage="cutoff_example_injection",
                    model_backend=cutoff_backend,
                    model=cutoff_model,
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

    def discover_brownfield_context(
        self,
        task_context: TaskContext,
        *,
        client: Any,
        discovered: Optional[Dict[str, Any]] = None,
        interactive: bool = True,
        researcher: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Populate brownfield ``TaskContext.tech_context`` and evaluate model training coverage."""
        target_client = client or self._resolve_clarifier_client(client)
        tech_context = (
            dict(discovered)
            if isinstance(discovered, dict) and discovered
            else load_or_discover_repo_tech_stack(
                self.orch.repo_path,
                allowed_directory=self.orch.allowed_directory,
                client=target_client,
            )
        )
        if not tech_context:
            return {}

        task_context.tech_context = tech_context
        active_researcher = researcher or ResearcherAgent(
            target_client,
            repo_path=self.orch.repo_path,
            allowed_directory=self.orch.allowed_directory,
        )

        report: Optional[Dict[str, Any]] = None
        if hasattr(active_researcher, "evaluate_brownfield_coverage"):
            try:
                report = active_researcher.evaluate_brownfield_coverage(
                    tech_context,
                    model_client=target_client,
                    task_name=task_context.task_name,
                    interactive=False if not interactive else None,
                )
            except Exception:
                report = None

        if isinstance(report, dict):
            if isinstance(report.get("versions"), dict):
                tech_context["versions"] = report["versions"]
            if report.get("official_sources"):
                tech_context["official_sources"] = list(report["official_sources"])
            if report.get("cache_hits"):
                tech_context["knowledge_cache_hits"] = list(report["cache_hits"])
            if report.get("refreshed"):
                tech_context["knowledge_refreshed"] = list(report["refreshed"])
            coverage_dict = dict(report.get("model_coverage") or {})
        else:
            model_id, model_cutoff, is_local = get_client_model_info(target_client)
            coverage = evaluate_model_tech_coverage(
                model_id=model_id,
                model_cutoff=model_cutoff,
                tech_versions=tech_context.get("versions") or {},
                is_local_model=is_local,
            )
            coverage_dict = coverage.to_dict()

        coverage_dict["examples_injected"] = False
        if coverage_dict.get("needs_examples"):
            self._inject_cutoff_examples(
                active_researcher,
                target_client,
                tech_context,
                coverage_dict,
                task_context,
                interactive=interactive,
            )

        task_context.tech_context = tech_context
        task_context.model_coverage = coverage_dict

        lang_label = tech_context.get("language") or "existing repository"
        fw_label = f" ({tech_context['framework']})" if tech_context.get("framework") else ""
        record_step_progress(
            self.orch,
            task_context,
            "brownfield_discovery",
            "brownfield_discovery",
            "COMPLETED",
            f"Discovered brownfield stack: {lang_label}{fw_label}",
            details={
                "language": tech_context.get("language", ""),
                "framework": tech_context.get("framework", ""),
                "source_manifests": tech_context.get("source_manifests", []),
                "model_coverage": coverage_dict,
            },
        )
        return tech_context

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
        clarifier_client = self._resolve_clarifier_client(client)

        clarifier_cls = _get_orch_attr("ClarifierAgent", ClarifierAgent)
        clarifier_agent = clarifier_cls(clarifier_client, repo_path=self.orch.repo_path)
        clarifier_is_mocked = _is_mock(clarifier_cls) or _is_mock(clarifier_agent)

        discovered_brownfield: Dict[str, Any] = {}
        if not clarifier_is_mocked:
            discovered_brownfield = load_or_discover_repo_tech_stack(
                self.orch.repo_path,
                allowed_directory=self.orch.allowed_directory,
                client=client or clarifier_client,
            )
            if discovered_brownfield:
                task_context.tech_context = dict(discovered_brownfield)

        clarify_kwargs: Dict[str, Any] = {
            "task_description": task_description,
            "prompt_ask_fn": prompt_ask_fn,
            "interactive": interactive,
            "task_name": task_context.task_name,
        }
        if not clarifier_is_mocked and discovered_brownfield:
            clarify_kwargs["existing_tech_context"] = discovered_brownfield

        bootstrap_config = clarifier_agent.clarify(**clarify_kwargs)
        if not bootstrap_config:
            if discovered_brownfield:
                self.discover_brownfield_context(
                    task_context,
                    client=client or clarifier_client,
                    discovered=discovered_brownfield,
                    interactive=interactive,
                )
            return None

        framework = bootstrap_config.get("framework", "Framework")
        self.orch.display.show_step_header(
            "Step 0.5: Framework Bootstrap Clarification",
            f"Configuring architectural choices for {framework}",
        )
        task_context.bootstrap_config = bootstrap_config

        raw_research = getattr(clarifier_agent, "last_bootstrap_research", None)
        bootstrap_research = raw_research if isinstance(raw_research, dict) else None
        tech_context = build_tech_context_from_bootstrap(
            bootstrap_config, bootstrap_research=bootstrap_research
        )
        task_context.tech_context = tech_context

        target_client = client or clarifier_client
        researcher = (
            getattr(clarifier_agent, "_researcher_agent", None) if not clarifier_is_mocked else None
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
            tech_context, coverage_dict = self._apply_compatibility_report(
                bootstrap_config,
                bootstrap_research,
                tech_context,
                compat_report,
                interactive=interactive,
                prompt_ask_fn=prompt_ask_fn,
            )
            task_context.bootstrap_config = bootstrap_config
            task_context.tech_context = tech_context
        else:
            model_id, model_cutoff, is_local = get_client_model_info(target_client)
            coverage = evaluate_model_tech_coverage(
                model_id=model_id,
                model_cutoff=model_cutoff,
                tech_versions=tech_context.get("versions") or {},
                is_local_model=is_local,
            )
            coverage_dict = coverage.to_dict()

        coverage_dict["examples_injected"] = False
        if coverage_dict.get("needs_examples") and not clarifier_is_mocked:
            self._inject_cutoff_examples(
                researcher,
                target_client,
                tech_context,
                coverage_dict,
                task_context,
                interactive=interactive,
            )

        task_context.model_coverage = coverage_dict
        record_step_progress(
            self.orch,
            task_context,
            "clarifier",
            "clarification",
            "COMPLETED",
            f"Resolved {framework} bootstrap configuration",
            details={**bootstrap_config, "model_coverage": coverage_dict},
        )
        if hasattr(self.orch.display, "show_bootstrap_config"):
            self.orch.display.show_bootstrap_config(bootstrap_config)

        return cast(Optional[Dict[str, str]], bootstrap_config)

    def explore_brownfield_codebase(
        self,
        task_description: str,
        task_context: TaskContext,
        *,
        client: Any = None,
        interactive: bool = True,
    ) -> Dict[str, Any]:
        """Explore an existing brownfield repository to localize target files, callers, and tests."""
        if task_context.bootstrap_config:
            return {}
        if _is_mock(self.orch.workspace) or _is_mock(self.orch.workspace.list_files):
            return {}
        repo_files = self.orch.workspace.list_files()
        if not repo_files:
            return {}

        target_client = client or self._resolve_clarifier_client(client)
        explorer_cls = _get_orch_attr("CodebaseExplorerAgent", CodebaseExplorerAgent)
        explorer = explorer_cls(
            target_client,
            repo_path=self.orch.repo_path,
            allowed_directory=self.orch.allowed_directory,
        )
        self.orch.display.show_step_header(
            "Step 0.75: Exploring Brownfield Codebase...",
            f"Scanning {len(repo_files)} repository file(s) to localize where the change belongs",
        )
        with console.status(
            "[bold yellow]Codebase Explorer is locating target modules, files, and tests...",
            spinner="dots",
        ):
            loc_output = explorer.explore(
                task_description=task_description,
                repo_files=repo_files,
                tech_context=task_context.tech_context or None,
            )

        localization: Dict[str, Any] = (
            loc_output.model_dump() if hasattr(loc_output, "model_dump") else dict(loc_output or {})
        )
        if hasattr(self.orch.display, "show_brownfield_localization"):
            self.orch.display.show_brownfield_localization(localization)

        # HITL ambiguity clarification before planning when explorer flags genuine ambiguity
        questions = list(localization.get("clarifying_questions") or [])
        if localization.get("ambiguous") and questions and interactive:
            prompt_cls = _get_orch_attr("Prompt", Prompt)
            prompt_ask_fn = getattr(prompt_cls, "ask", None)
            if callable(prompt_ask_fn):
                clarifications: List[Dict[str, str]] = []
                console.print(
                    "[bold yellow]A few quick clarifications before drafting the brownfield plan:[/bold yellow]"
                )
                for idx, question in enumerate(questions[:3], start=1):
                    try:
                        ans = str(
                            prompt_ask_fn(f"[bold cyan]Q{idx}: {question}[/bold cyan]", default="")
                        ).strip()
                    except KeyboardInterrupt:
                        raise
                    except EOFError:
                        ans = ""
                    except Exception:
                        ans = ""
                    if ans:
                        clarifications.append({"question": str(question), "answer": ans})
                if clarifications:
                    localization["user_clarifications"] = clarifications
                    localization["ambiguous"] = False

        task_context.brownfield_localization = localization
        record_step_progress(
            self.orch,
            task_context,
            "codebase_explorer",
            "codebase_exploration",
            "COMPLETED",
            (
                f"Localized {len(localization.get('target_files') or [])} target file(s) and "
                f"{len(localization.get('related_test_files') or [])} related test file(s)"
            ),
            details={
                "target_modules": list(localization.get("target_modules") or []),
                "target_files": list(localization.get("target_files") or []),
                "reference_files": list(localization.get("reference_files") or []),
                "related_test_files": list(localization.get("related_test_files") or []),
            },
        )
        return localization

    def clarify_functional_requirements(
        self,
        task_description: str,
        task_context: TaskContext,
        *,
        client: Any = None,
        interactive: bool = True,
    ) -> Dict[str, Any]:
        """Run a lightweight functional requirements & contract ambiguity check."""
        clarifier_cls = _get_orch_attr("ClarifierAgent", ClarifierAgent)
        if _is_mock(clarifier_cls):
            return {}

        clarifier_client = self._resolve_clarifier_client(client)
        clarifier_agent = clarifier_cls(clarifier_client, repo_path=self.orch.repo_path)
        if _is_mock(clarifier_agent) or not hasattr(clarifier_agent, "clarify_requirements"):
            return {}

        code_excerpts = ""
        if (
            task_context.brownfield_localization
            and not _is_mock(self.orch.workspace)
            and not _is_mock(self.orch.workspace.read_file)
        ):
            code_excerpts = format_localization_context(
                task_context.brownfield_localization,
                workspace=self.orch.workspace,
                include_excerpts=True,
                max_excerpt_chars=2400,
            )

        prompt_cls = _get_orch_attr("Prompt", Prompt)
        prompt_ask_fn = getattr(prompt_cls, "ask", None) if interactive else None
        result = clarifier_agent.clarify_requirements(
            task_description=task_description,
            prompt_ask_fn=prompt_ask_fn,
            interactive=interactive,
            task_name=task_context.task_name,
            existing_tech_context=task_context.tech_context or None,
            brownfield_localization=task_context.brownfield_localization or None,
            code_excerpts=code_excerpts,
        )
        if not isinstance(result, dict) or not result:
            return {}

        task_context.clarified_requirements = result
        req_count = len(result.get("resolved_requirements") or [])
        assump_count = len(result.get("assumptions") or [])
        contract_count = len(result.get("preserved_contracts") or [])
        record_step_progress(
            self.orch,
            task_context,
            "requirements_clarifier",
            "requirements_clarification",
            "COMPLETED",
            (
                f"Recorded {req_count} requirement decision(s), "
                f"{assump_count} assumption(s), and {contract_count} preserved contract(s)"
            ),
            details=result,
        )
        return result

    def _get_effective_task_description(
        self, task_description: str, task_context: TaskContext, *, role: str = "general"
    ) -> str:
        formatted = format_bootstrap_task_description(
            task_description,
            task_context.bootstrap_config,
            include_root_layout=True,
            task_context=task_context,
            role=role,
        )
        if task_context.brownfield_localization and not task_context.bootstrap_config:
            loc_block = format_localization_context(
                task_context.brownfield_localization,
                workspace=self.orch.workspace if role in ("plan", "spec") else None,
                include_excerpts=(role in ("plan", "spec")),
            )
            if loc_block:
                formatted = f"{formatted}\n\n{loc_block}"
        return formatted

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
            loc = task_context.brownfield_localization or {}
            priority_files: List[str] = (
                list(loc.get("target_files") or [])
                + list(loc.get("reference_files") or [])
                + list(loc.get("related_test_files") or [])
            )
            repo_map = build_repo_map(
                repo_files,
                self.orch.workspace.read_file,
                priority_files=priority_files or None,
            )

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

        plan_rel_path = os.path.join(".swainiti", task_context.task_name, "plan.md")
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

        if not _is_mock(spec_cls) and "automated testing specification" not in str(spec).lower():
            qa_stage = getattr(getattr(self.orch, "pipeline", None), "qa_stage", None)
            if qa_stage is not None:
                spec = qa_stage.enrich_spec_with_test_plan(
                    task_description=task_description,
                    plan=plan,
                    spec=str(spec),
                    client=client,
                    task_context=task_context,
                )

        spec_rel_path = os.path.join(".swainiti", task_context.task_name, "spec.md")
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
        plan_rel_path = os.path.join(".swainiti", task_context.task_name, "plan.md")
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
