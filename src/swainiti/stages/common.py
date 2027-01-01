import os
import sys
from typing import Any, Dict, List, Optional, Union

from swainiti.context import TaskContext
from swainiti.history_compactor import compact_conversation_history
from swainiti.knowledge_store import normalize_tech_key
from swainiti.model_knowledge import get_build_system_requirements
from swainiti.test_runner import truncate_head_tail

_ROOT_LAYOUT_INSTRUCTION = (
    "\n- Project Root Layout: Place all project files (e.g. pom.xml, build.gradle.kts, "
    "gradlew, package.json, pyproject.toml, src/...) directly at the root of the workspace "
    "(do NOT nest inside existing unrelated subdirectories)."
)


def _format_bootstrap_config_section(
    bootstrap_config: Dict[str, str], *, include_root_layout: bool = False
) -> str:
    """Format key/value bootstrap choices into a prompt section."""
    config_lines = "\n".join(
        f"- {k.replace('_', ' ').title()}: {v}" for k, v in bootstrap_config.items() if v
    )
    block = f"[Framework Bootstrap Configuration]:\n{config_lines}"
    if include_root_layout:
        block += _ROOT_LAYOUT_INSTRUCTION
    return block


def resolve_task_artifact_path(
    task_record: Any, task_name: str, record_key: str, filename: str
) -> str:
    """Resolve a relative .swainiti/<task>/<filename> path, honoring an explicit task_record entry."""
    if isinstance(task_record, dict) and task_record.get(record_key):
        return str(task_record[record_key])
    return os.path.join(".swainiti", task_name, filename)


def build_verify_task_description(task_context: TaskContext, fallback_task: str) -> str:
    """Build the verification task prompt, attaching tech/version/requirement context when present."""
    if (
        task_context.tech_context
        or task_context.version_examples
        or task_context.clarified_requirements
    ):
        return format_bootstrap_task_description(
            task_context.task,
            task_context.bootstrap_config,
            task_context=task_context,
            role="verify",
        )
    return fallback_task


def format_clarified_requirements_block(
    clarified_requirements: Optional[Dict[str, Any]],
) -> str:
    """Render clarified functional requirements, assumptions, and preserved contracts."""
    if not isinstance(clarified_requirements, dict) or not clarified_requirements:
        return ""

    lines: List[str] = []
    for item in clarified_requirements.get("resolved_requirements") or []:
        if not isinstance(item, dict):
            continue
        question = str(item.get("question") or item.get("key") or "Requirement").strip()
        decision = str(item.get("decision") or "").strip()
        if not decision:
            continue
        src = "confirmed by user" if item.get("source") == "user" else "default assumption"
        lines.append(f"- {question} -> {decision} [{src}]")

    for assumption in clarified_requirements.get("assumptions") or []:
        text = str(assumption).strip()
        if text:
            lines.append(f"- Assumption: {text}")

    for contract in clarified_requirements.get("preserved_contracts") or []:
        text = str(contract).strip()
        if text:
            lines.append(f"- Preserve Existing Contract: {text}")

    if not lines:
        return ""
    return "[Clarified Functional Requirements & Contracts]:\n" + "\n".join(lines)


def build_missing_steps_nudge(feedback: str) -> str:
    """Build the nudge prompt asking the Coder to finish missing planned steps."""
    return (
        "You have not completed all the steps in the plan. "
        f"Here is the feedback on what is missing:\n\n{feedback}\n\n"
        "Please continue implementing the missing parts and output the complete updated files."
    )


def build_review_revision_nudge(reviewer_response: str) -> str:
    """Build the nudge prompt asking the Coder to address Reviewer findings (or rebut wrong ones)."""
    return (
        "The Reviewer has audited your code and raised issues / corrections. "
        f"Here is the Reviewer's report:\n\n{reviewer_response}\n\n"
        "Please address all valid issues and output the complete updated `[FILE: path]` blocks.\n"
        "If you believe a specific Reviewer finding is factually wrong (contradicted by official "
        "documentation or passing compiler/QA tests), do NOT break working code to satisfy it — "
        "still fix all valid findings and append a structured rebuttal block for each disputed finding:\n"
        "[REBUTTAL: <file or topic>]\n"
        "Finding: <exact Reviewer finding being disputed>\n"
        "Reason: <concise technical explanation>\n"
        "Evidence: <official documentation URL(s) and/or passing build/test proof>\n"
        "[/REBUTTAL]"
    )


def build_qa_code_fix_nudge(diagnosis: Dict[str, Any], test_output: str = "") -> str:
    """Build the nudge prompt asking the Coder to fix compile/build/test or testability issues."""
    root_cause = str(diagnosis.get("root_cause") or "Build or automated tests failed.")
    fix_instructions = str(diagnosis.get("fix_instructions") or "").strip()
    output_block = (
        f"\n\nBuild / Test Execution Output:\n{truncate_head_tail(test_output.strip(), 3200)}"
        if test_output.strip()
        else ""
    )
    return (
        "The QA Engineer ran compile, build, and automated tests (or reviewed testability) and "
        "found issues in the production source code that MUST be fixed before code review.\n\n"
        f"Root Cause: {root_cause}\n\n"
        f"Required Fixes:\n{fix_instructions}"
        f"{output_block}\n\n"
        "STRICT FIX RULES:\n"
        "1. ONLY output `[FILE: path]` blocks for the specific production source file(s) that need fixing.\n"
        "2. Do NOT output or modify automated test files (`tests/...`, `src/test/...`, `*_test.*`, `*Test.*`) — QA owns tests.\n"
        "3. Do NOT rewrite unrelated passing modules, rename existing public methods/classes, "
        "or remove default parameter values that existing passing tests depend on.\n"
        "4. Preserve all passing behavior and output complete, valid file contents for each edited source file."
    )


def _is_mock(obj: Any) -> bool:
    """Helper to detect if a class or function has been patched with unittest.mock."""
    return (
        hasattr(obj, "_mock_return_value")
        or hasattr(obj, "mock_calls")
        or hasattr(obj, "return_value")
        or "mock" in type(obj).__name__.lower()
    )


def _get_orch_attr(attr_name: str, fallback: Any) -> Any:
    """Retrieves an attribute from swainiti.orchestrator module (respecting mock.patch),

    falling back to standard import if not patched.
    """
    orch_mod = sys.modules.get("swainiti.orchestrator")
    if orch_mod and hasattr(orch_mod, attr_name):
        return getattr(orch_mod, attr_name)
    return fallback


def build_tech_context_from_bootstrap(
    bootstrap_config: Optional[Dict[str, str]],
    bootstrap_research: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a normalized, structured ``tech_context`` dictionary from bootstrap choices and research."""
    if not bootstrap_config:
        return {}

    framework = str(bootstrap_config.get("framework") or "").strip()
    language = str(bootstrap_config.get("language") or "").strip()
    build_tool = str(bootstrap_config.get("build_tool") or "").strip()
    bundler = str(bootstrap_config.get("bundler") or "").strip()
    package_manager = str(bootstrap_config.get("package_manager") or "").strip()
    test_framework = str(bootstrap_config.get("test_framework") or "").strip()

    language_version = str(
        bootstrap_config.get("language_version")
        or bootstrap_config.get("java_version")
        or bootstrap_config.get("python_version")
        or bootstrap_config.get("node_version")
        or ""
    ).strip()
    framework_version = str(
        bootstrap_config.get("framework_version")
        or bootstrap_config.get("spring_boot_version")
        or ""
    ).strip()

    research_versions: Dict[str, Dict[str, str]] = {}
    if isinstance(bootstrap_research, dict) and isinstance(
        bootstrap_research.get("versions"), dict
    ):
        for k, v in bootstrap_research["versions"].items():
            if isinstance(v, dict):
                research_versions[normalize_tech_key(str(k))] = {
                    str(mk): str(mv) for mk, mv in v.items() if mv
                }

    # Merge explicit bootstrap versions into tracked versions map (preserving release dates if known)
    fw_key = normalize_tech_key(framework)
    if fw_key and framework_version:
        existing = dict(research_versions.get(fw_key, {}))
        existing["version"] = framework_version
        research_versions[fw_key] = existing

    lang_key = normalize_tech_key(language)
    if lang_key and language_version:
        existing = dict(research_versions.get(lang_key, {}))
        existing["version"] = language_version
        research_versions[lang_key] = existing

    build_key = (
        "gradle"
        if "gradle" in build_tool.lower()
        else "maven"
        if "maven" in build_tool.lower()
        else normalize_tech_key(build_tool)
    )
    build_tool_version = str(
        bootstrap_config.get(f"{build_key}_version")
        or (research_versions.get(build_key, {}).get("version") if build_key else "")
        or ""
    ).strip()

    build_spec = get_build_system_requirements(
        build_tool=build_tool,
        language=language,
        framework=framework,
        package_manager=package_manager,
        bundler=bundler,
        build_tool_version=build_tool_version,
    )

    tech_ctx: Dict[str, Any] = {
        "is_greenfield": True,
        "language": language,
        "language_version": language_version,
        "framework": framework,
        "framework_version": framework_version,
        "build_tool": build_tool or build_spec.get("build_system", ""),
        "build_tool_version": build_tool_version,
        "build_wrapper": str(bootstrap_config.get("build_wrapper") or "").strip(),
        "package_manager": package_manager,
        "bundler": bundler,
        "test_framework": test_framework,
        "required_build_files": list(build_spec.get("required_files", [])),
        "build_commands": list(build_spec.get("build_commands", [])),
        "build_requirements": list(build_spec.get("requirements", [])),
        "versions": research_versions,
        "bootstrap_config": dict(bootstrap_config),
    }

    if isinstance(bootstrap_research, dict):
        if bootstrap_research.get("official_sources"):
            tech_ctx["official_sources"] = list(bootstrap_research["official_sources"])
        if bootstrap_research.get("cache_hits"):
            tech_ctx["knowledge_cache_hits"] = list(bootstrap_research["cache_hits"])
        if bootstrap_research.get("refreshed"):
            tech_ctx["knowledge_refreshed"] = list(bootstrap_research["refreshed"])

    return tech_ctx


def format_tech_context_block(
    context: Union[TaskContext, Dict[str, Any], None],
    *,
    role: str = "general",
    include_root_layout: bool = False,
) -> str:
    """Render structured tech-stack, build-wrapper, and post-cutoff example blocks for an agent."""
    if context is None:
        return ""
    if isinstance(context, TaskContext):
        bootstrap_config = context.bootstrap_config
        tech_context = context.tech_context
        model_coverage = context.model_coverage
        version_examples = context.version_examples
    elif isinstance(context, dict):
        bootstrap_config = context.get("bootstrap_config") or {}
        tech_context = context.get("tech_context") or {}
        model_coverage = context.get("model_coverage") or {}
        version_examples = context.get("version_examples") or {}
    else:
        return ""

    if not bootstrap_config and not tech_context and not version_examples:
        return ""

    sections: List[str] = []

    if bootstrap_config:
        sections.append(
            _format_bootstrap_config_section(
                bootstrap_config, include_root_layout=include_root_layout
            )
        )

    if tech_context:
        tc_lines: List[str] = []
        for label, key in (
            ("Project Mode", "is_greenfield"),
            ("Language", "language"),
            ("Language Version", "language_version"),
            ("Framework", "framework"),
            ("Framework Version", "framework_version"),
            ("Build Tool", "build_tool"),
            ("Build Tool Version", "build_tool_version"),
            ("Build Wrapper", "build_wrapper"),
            ("Package Manager", "package_manager"),
            ("Bundler", "bundler"),
            ("Test Framework", "test_framework"),
        ):
            val = tech_context.get(key)
            if key == "is_greenfield":
                if val is not None:
                    tc_lines.append(f"- {label}: {'greenfield' if val else 'existing repository'}")
            elif isinstance(val, str) and val.strip():
                tc_lines.append(f"- {label}: {val.strip()}")

        for list_label, list_key, cap in (
            ("Languages", "languages", 6),
            ("Frameworks", "frameworks", 6),
            ("Test Frameworks", "test_frameworks", 6),
            ("Linters / Type-Checkers", "linters", 6),
            ("Repo Conventions", "conventions", 6),
            ("Monorepo Packages", "monorepo_packages", 8),
            ("Run / Test Commands", "run_commands", 6),
            ("Source Manifests", "source_manifests", 8),
        ):
            vals = tech_context.get(list_key)
            if isinstance(vals, list) and vals:
                if list_key in ("languages", "frameworks", "test_frameworks") and len(vals) <= 1:
                    continue
                tc_lines.append(f"- {list_label}: " + ", ".join(str(x) for x in vals[:cap]))

        versions_map = tech_context.get("versions")
        if (
            isinstance(versions_map, dict)
            and versions_map
            and tech_context.get("is_greenfield") is False
        ):
            ver_parts = []
            for slug, meta in list(versions_map.items())[:10]:
                if not isinstance(meta, dict):
                    continue
                v_str = str(meta.get("version") or meta.get("declared") or "").strip()
                if not v_str:
                    continue
                src = str(meta.get("source") or "").strip()
                suffix = f" ({src})" if src and meta.get("pinned") == "true" else ""
                ver_parts.append(f"{slug}={v_str}{suffix}")
            if ver_parts:
                tc_lines.append("- Pinned / Detected Versions: " + ", ".join(ver_parts))
            tc_lines.append(
                "- Strict Version Fidelity: Preserve the repository's existing detected/pinned "
                "versions and conventions; do NOT upgrade dependencies or switch frameworks/build "
                "tools unless explicitly requested."
            )

        req_files = tech_context.get("required_build_files") or []
        if req_files:
            tc_lines.append(
                "- Required Build & Wrapper Files: " + ", ".join(str(f) for f in req_files)
            )
        build_cmds = tech_context.get("build_commands") or []
        if build_cmds:
            tc_lines.append("- Build & Test Commands: " + " && ".join(str(c) for c in build_cmds))
        build_reqs = tech_context.get("build_requirements") or []
        for req in build_reqs:
            tc_lines.append(f"- Build Requirement: {req}")

        compat = tech_context.get("compatibility")
        if isinstance(compat, dict):
            checked_via = compat.get("checked_via")
            if checked_via:
                tc_lines.append(
                    f"- Compatibility Check: {'COMPATIBLE' if compat.get('compatible', True) else 'ADJUSTMENT RECOMMENDED'} "
                    f"(verified via {checked_via})"
                )
            for issue in compat.get("issues") or []:
                tc_lines.append(f"- Compatibility Warning: {issue}")
            for note in (compat.get("notes") or [])[:3]:
                tc_lines.append(f"- Compatibility Note: {note}")

        if tc_lines:
            sections.append("[Technology & Build Context]:\n" + "\n".join(tc_lines))

    # Inject version-specific official examples when the active model's training cutoff
    # predates (or cannot verify coverage of) the target technology version(s).
    needs_examples = (
        bool(model_coverage.get("needs_examples")) if isinstance(model_coverage, dict) else False
    )
    if needs_examples and isinstance(version_examples, dict) and version_examples:
        role_key = role.strip().lower()
        role_chain = {
            "plan": ("plan", "build", "spec", "general"),
            "spec": ("spec", "build", "tests", "general"),
            "code": ("code", "build", "tests", "general"),
            "tests": ("tests", "code", "build", "general"),
            "verify": ("verify", "build", "review", "general"),
            "review": ("review", "tests", "build", "general"),
        }.get(role_key, ("general", "code", "build"))

        chosen_parts: List[str] = []
        seen_text: set = set()
        for k in role_chain:
            text = str(version_examples.get(k) or "").strip()
            if text and text not in seen_text:
                seen_text.add(text)
                chosen_parts.append(f"({k}) {text}")
        if chosen_parts:
            cutoff_reason = str(model_coverage.get("reason") or "").strip()
            header = "[Version-Specific Reference Examples (Model Training Cutoff Gap)]:"
            if cutoff_reason:
                header += f"\nReason: {cutoff_reason}"
            sections.append(header + "\n" + "\n".join(chosen_parts))

    return "\n\n".join(sections)


def build_agent_payload(
    orch: Any, task_context: TaskContext, model_name: str, **kwargs: Any
) -> Dict[str, Any]:
    """Constructs a canonical structured payload for agent execution via orchestrator.

    When ``plan``, ``spec``, or ``plan_or_spec`` are explicitly provided in
    ``kwargs``, ``task_context.to_compact_dict(...)`` is used so large plan or
    spec bodies are not duplicated inside ``payload["context"]``.
    """
    raw_history = getattr(orch, "conversation_history", [])
    history_payload: Any
    if isinstance(raw_history, (list, tuple)):
        compacted_history, summary = compact_conversation_history(raw_history)
        if summary:
            task_context.history_summary = summary
        history_payload = compacted_history
    else:
        history_payload = raw_history

    has_plan_or_spec = bool(kwargs.get("plan_or_spec"))
    omit_plan = bool(kwargs.get("plan")) or has_plan_or_spec
    omit_spec = bool(kwargs.get("spec")) or has_plan_or_spec
    context_dict = task_context.to_compact_dict(omit_plan=omit_plan, omit_spec=omit_spec)
    payload: Dict[str, Any] = {
        "task_name": task_context.task_name,
        "task_description": task_context.task,
        "history": history_payload,
        "model_name": model_name,
        "repo_path": orch.repo_path,
        "allowed_directory": orch.allowed_directory,
        "context": context_dict,
    }
    payload.update(kwargs)
    return payload


def format_bootstrap_task_description(
    task_description: str,
    bootstrap_config: Optional[Dict[str, str]],
    *,
    include_root_layout: bool = False,
    task_context: Optional[TaskContext] = None,
    role: str = "general",
) -> str:
    """Append resolved technology/bootstrap configuration, build requirements, version examples, and brownfield localization."""
    result = task_description
    if task_context is not None and (
        task_context.tech_context or task_context.bootstrap_config or task_context.version_examples
    ):
        eff_root_layout = include_root_layout and (
            task_context.tech_context.get("is_greenfield", True)
            if isinstance(task_context.tech_context, dict)
            else True
        )
        block = format_tech_context_block(
            task_context,
            role=role,
            include_root_layout=eff_root_layout,
        )
        if block:
            result = f"{task_description}\n\n{block}"
    elif bootstrap_config:
        bootstrap_block = _format_bootstrap_config_section(
            bootstrap_config, include_root_layout=include_root_layout
        )
        formatted = f"{task_description}\n\n{bootstrap_block}"
        build_spec = get_build_system_requirements(
            build_tool=str(bootstrap_config.get("build_tool") or ""),
            language=str(bootstrap_config.get("language") or ""),
            framework=str(bootstrap_config.get("framework") or ""),
            package_manager=str(bootstrap_config.get("package_manager") or ""),
            bundler=str(bootstrap_config.get("bundler") or ""),
        )
        req_files = build_spec.get("required_files") or []
        reqs = build_spec.get("requirements") or []
        if req_files or reqs:
            extra_lines = []
            if req_files:
                extra_lines.append("- Required Build & Wrapper Files: " + ", ".join(req_files))
            for req in reqs:
                extra_lines.append(f"- Build Requirement: {req}")
            formatted += "\n\n[Technology & Build Context]:\n" + "\n".join(extra_lines)
        result = formatted

    if (
        task_context is not None
        and task_context.clarified_requirements
        and "[Clarified Functional Requirements & Contracts]:" not in result
    ):
        req_block = format_clarified_requirements_block(task_context.clarified_requirements)
        if req_block:
            result = f"{result}\n\n{req_block}"

    if (
        task_context is not None
        and task_context.brownfield_localization
        and not task_context.bootstrap_config
        and "[Codebase Localization & Brownfield Scope]:" not in result
        and role in ("code", "tests", "verify", "review")
    ):
        from swainiti.agents.codebase_explorer import format_localization_context

        loc_block = format_localization_context(
            task_context.brownfield_localization, include_excerpts=False
        )
        if loc_block:
            result = f"{result}\n\n{loc_block}"

    return result


def record_step_progress(
    orch: Any,
    task_context: TaskContext,
    agent_name: str,
    stage: str,
    status: str,
    summary: str,
    details: Optional[Dict[str, Any]] = None,
    file_path: Optional[str] = None,
) -> None:
    """Synchronizes step completion with task_context and workspace metadata."""
    task_context.refresh_todo_status()
    task_context.update_agent(
        agent_name,
        completed=(status in ("COMPLETED", "APPROVED", "SKIPPED_FOR_SIMPLE")),
        summary=summary,
        details=details or {},
    )
    progress_data: Dict[str, Any] = {"status": status, "context": task_context.to_dict()}
    if file_path:
        progress_data["file"] = file_path
    if details:
        progress_data.update(details)
    orch.workspace.record_task_progress(
        task_context.task_name,
        stage,
        progress_data,
        task_description=task_context.task,
    )
