"""Architecture Clarifier Agent backed by global researched knowledge and LLM elicitation."""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from swainiti.agents.base import BaseAgent, apply_grounding_policy
from swainiti.agents.research_registry import _extract_json_block
from swainiti.clarifier import FrameworkBootstrapClarifier
from swainiti.knowledge_store import normalize_tech_key
from swainiti.todo import read_todo_file, write_todo_file

_RUNTIME_CANDIDATES = (
    "java",
    "python",
    "nodejs",
    "go",
    "rust",
    "dotnet",
    "ruby",
    "php",
    "elixir",
    "kotlin",
    "swift",
    "dart",
    "scala",
    "bun",
    "deno",
)

_KEY_ALIASES = {
    "build_system": "build_tool",
    "build_utility": "build_tool",
    "java": "java_version",
    "jdk": "java_version",
    "jdk_version": "java_version",
    "boot_version": "spring_boot_version",
    "spring_version": "spring_boot_version",
}

_VERSION_PREFIX_ALIASES = {
    "jdk": "java",
    "jvm": "java",
    "csharp": "dotnet",
    "aspnet": "dotnet",
    "boot": "spring-boot",
}

_BOOTSTRAP_SIGNALS = (
    "bootstrap",
    "scaffold",
    "initialize",
    "new project",
    "new app",
    "new service",
    "microservice",
    "web app",
    "rest api",
    "graphql api",
    "backend",
    "frontend",
)

_EXPLICIT_NEW_PROJECT_RE = re.compile(
    r"\b(?:bootstrap|scaffold)\b"
    r"|\b(?:initialize|init)\s+(?:a\s+|an\s+)?new\s+(?:[a-z0-9.#+\-]+\s+){0,3}"
    r"(?:project|app|application|microservice|sub-?project|repo|repository)\b"
    r"|\bnew\s+(?:[a-z0-9.#+\-]+\s+){0,2}(?:sub-?project|microservice|project)\b",
    re.IGNORECASE,
)

_CODE_ARTIFACT_RE = re.compile(
    r"\b(?:class|function|method|endpoint|route|controller|handler|script|module|file|"
    r"component|hook|model|schema|migration|middleware|util|utility|helper|tests?|"
    r"unit\s+tests?|service\s+class|api\s+endpoint|api\s+route|rest\s+endpoint)\b",
    re.IGNORECASE,
)

_AMBIGUOUS_NEW_PROJECT_RE = re.compile(
    r"\b(?:create|build|start|setup|set\s+up|add)\s+(?:a\s+|an\s+)?new\s+"
    r"(?:[a-z0-9.#+\-]+\s+){0,3}(?:app|application|service|api|backend|frontend|portal|website|webapp|cli)\b"
    r"|\bnew\s+(?:[a-z0-9.#+\-]+\s+){0,2}(?:app|application|service|rest\s+api|graphql\s+api|api|backend|frontend)\b",
    re.IGNORECASE,
)


def classify_brownfield_prompt_intent(task_description: str) -> str:
    """Classify a prompt inside a non-empty (brownfield) repository.

    Returns:
    - ``"new_project"``: unambiguously requesting a new project/sub-project scaffold.
    - ``"ambiguous"``: could mean adding to the existing project OR creating a new project/app/API.
    - ``"existing_project"``: clearly adding/modifying code (class, endpoint, script, bugfix, etc.)
      inside the existing repository.
    """
    text = (task_description or "").strip()
    if not text:
        return "existing_project"
    if _EXPLICIT_NEW_PROJECT_RE.search(text):
        return "new_project"
    if _CODE_ARTIFACT_RE.search(text):
        return "existing_project"
    if _AMBIGUOUS_NEW_PROJECT_RE.search(text):
        return "ambiguous"
    return "existing_project"


class ClarifierAgent(BaseAgent):
    """Architecture Clarifier Agent.

    Uses global researched knowledge (``~/.swainiti/knowledge/``, lazily refreshed via
    ``ResearcherAgent``) plus an LLM to analyze user tasks for greenfield project
    bootstrapping, recommend current stable/LTS versions and complete build/wrapper
    tooling, and dynamically formulate clarifying questions.
    """

    def __init__(
        self,
        model_client: Any,
        repo_path: str = ".",
        allowed_directory: Optional[str] = None,
        researcher_agent: Optional[Any] = None,
    ):
        super().__init__(
            "Clarifier",
            model_client,
            repo_path=repo_path,
            allowed_directory=allowed_directory,
            researcher_agent=researcher_agent,
        )
        self.last_bootstrap_research: Optional[Dict[str, Any]] = None

    def _build_system_instruction(self, *args: Any, **kwargs: Any) -> str:
        return apply_grounding_policy(
            "You are an expert Software Architecture Clarifier Agent in a multi-agent coding system.\n"
            "Your job is to analyze the user's task to determine if it involves bootstrapping, "
            "scaffolding, or initializing a new project or application framework "
            "(e.g., Spring Boot, Spring Framework, Next.js, React, FastAPI, Django, Express, "
            "NestJS, Go Gin, Rust Axum/Actix, etc.).\n\n"
            "INSTRUCTIONS:\n"
            "1. If the task is NOT bootstrapping a new framework/project (e.g. bug fixes, simple scripts, "
            "utility functions, algorithms, documentation, modifying existing code), return:\n"
            '   {"is_bootstrap": false, "framework": null, "questions": []}\n\n'
            "2. If the task DOES involve bootstrapping a framework/project:\n"
            "   a. Identify the framework name (e.g. 'Spring Boot', 'Next.js', 'React', 'FastAPI').\n"
            "   b. Extract any parameters ALREADY specified in the user's prompt into 'resolved_params' "
            "(e.g. build_tool, language, runtime/framework versions, package_manager).\n"
            "   c. Whenever [Researched Global Knowledge] is supplied below, ALWAYS use its latest "
            "verified stable/LTS versions as the '(Recommended)' choice and default — do NOT guess older versions.\n"
            "   d. For remaining ambiguous, decisive architectural choices (1 to 4 questions), "
            "formulate clear multiple-choice questions covering language, runtime/framework version, "
            "and build system/wrapper tooling (e.g., Gradle with gradlew, Maven with mvnw, uv/poetry/pip, pnpm/npm). "
            "Mark the modern LTS industry standard choice with '(Recommended)'.\n"
            "   e. Use lowercase snake_case for all keys (e.g., 'build_tool', 'java_version', 'language', 'package_manager', 'router').\n\n"
            "RESPONSE FORMAT:\n"
            "You MUST respond ONLY with a valid JSON object matching this schema:\n"
            "{\n"
            '  "is_bootstrap": true,\n'
            '  "framework": "Framework Name",\n'
            '  "resolved_params": {\n'
            '    "param_name": "value"\n'
            "  },\n"
            '  "questions": [\n'
            "    {\n"
            '      "key": "param_name",\n'
            '      "question": "Question text",\n'
            '      "choices": ["Option 1 (Recommended)", "Option 2"],\n'
            '      "default": "Option 1"\n'
            "    }\n"
            "  ]\n"
            "}\n"
            "Do NOT include conversational markdown prose outside the JSON."
        )

    @staticmethod
    def _format_researched_knowledge_block(
        researched_knowledge: Optional[Dict[str, Any]],
    ) -> str:
        if not isinstance(researched_knowledge, dict):
            return ""
        versions = researched_knowledge.get("versions")
        rec_defaults = researched_knowledge.get("recommended_defaults") or {}
        summary = str(researched_knowledge.get("summary") or "").strip()
        sources = researched_knowledge.get("official_sources") or []
        lines: List[str] = []
        if isinstance(versions, dict):
            for tech, meta in versions.items():
                if not isinstance(meta, dict):
                    continue
                parts = []
                if meta.get("lts_version"):
                    parts.append(f"LTS={meta['lts_version']} (Recommended)")
                if meta.get("version"):
                    tag = " (Recommended)" if not meta.get("lts_version") else ""
                    parts.append(f"latest={meta['version']}{tag}")
                if meta.get("release_date"):
                    parts.append(f"released={meta['release_date']}")
                tech_def = rec_defaults.get(tech) if isinstance(rec_defaults, dict) else None
                if isinstance(tech_def, dict) and tech_def.get("supported_versions"):
                    sup = ", ".join(str(v) for v in tech_def["supported_versions"][:4])
                    parts.append(f"supported=[{sup}]")
                if parts:
                    lines.append(f"- {tech}: {', '.join(parts)}")
        if not lines and summary:
            lines.append(summary)
        urls = [str(s.get("url", "")) for s in sources[:4] if isinstance(s, dict) and s.get("url")]
        if urls:
            lines.append(f"Official Sources: {', '.join(urls)}")
        if not lines:
            return ""
        return "\n\n[Researched Global Knowledge (~/.swainiti/knowledge)]:\n" + "\n".join(lines)

    @staticmethod
    def _lookup_researched_version_for_key(
        key: str,
        framework: str,
        researched_knowledge: Optional[Dict[str, Any]],
    ) -> Tuple[Optional[str], List[str], bool]:
        """Dynamically resolve ``(recommended_version, supported_versions, is_lts)`` for ANY tech version key."""
        if not isinstance(researched_knowledge, dict):
            return None, [], False
        versions = researched_knowledge.get("versions")
        if not isinstance(versions, dict) or not versions:
            return None, [], False

        norm_key = (key or "").strip().lower()
        tech_slug: Optional[str] = None
        if norm_key in ("framework_version", "version"):
            tech_slug = normalize_tech_key(framework)
        elif norm_key in ("language_version", "runtime_version", "sdk_version"):
            tech_slug = next((r for r in _RUNTIME_CANDIDATES if r in versions), None)
        elif norm_key.endswith("_version"):
            prefix = norm_key[: -len("_version")]
            tech_slug = normalize_tech_key(prefix)
            if tech_slug not in versions:
                tech_slug = _VERSION_PREFIX_ALIASES.get(prefix, tech_slug)
        else:
            return None, [], False

        if not tech_slug or tech_slug not in versions:
            return None, [], False
        meta = versions.get(tech_slug)
        if not isinstance(meta, dict):
            return None, [], False

        is_lts = bool(meta.get("lts_version"))
        rec_ver = str(meta["lts_version"] if is_lts else (meta.get("version") or "")).strip()
        if not rec_ver:
            return None, [], False

        rec_defaults = researched_knowledge.get("recommended_defaults")
        supported: List[str] = []
        if isinstance(rec_defaults, dict):
            tech_def = rec_defaults.get(tech_slug)
            if isinstance(tech_def, dict) and isinstance(tech_def.get("supported_versions"), list):
                supported = [
                    str(v).strip() for v in tech_def["supported_versions"] if str(v).strip()
                ]
        if rec_ver not in supported:
            supported = [rec_ver] + supported
        return rec_ver, supported[:3], is_lts

    @classmethod
    def _reconcile_version_question_with_research(
        cls,
        key: str,
        framework: str,
        raw_choices: List[str],
        default_val: str,
        researched_knowledge: Optional[Dict[str, Any]],
    ) -> Tuple[List[str], str]:
        """Ensure researched latest/LTS versions take precedence over stale LLM pretraining defaults."""
        rec_ver, supported, is_lts = cls._lookup_researched_version_for_key(
            key, framework, researched_knowledge
        )
        if not rec_ver or rec_ver in cls._clean_choice_value(default_val):
            return raw_choices, default_val

        prefix = "Java " if key == "java_version" else ""
        lts_suffix = " LTS" if is_lts else ""
        rebuilt: List[str] = []
        seen_vals: set = set()
        for idx, ver in enumerate(supported):
            if ver in seen_vals:
                continue
            seen_vals.add(ver)
            label = f"{prefix}{ver}{lts_suffix}" + (" (Recommended)" if idx == 0 else "")
            rebuilt.append(label)

        for choice in raw_choices:
            clean_c = cls._clean_choice_value(choice)
            if clean_c and not any(v in clean_c for v in seen_vals) and len(rebuilt) < 3:
                rebuilt.append(clean_c)

        return rebuilt, rec_ver

    def _build_prompt(
        self,
        task_description: str,
        researched_knowledge: Optional[Dict[str, Any]] = None,
        *args: Any,
        **kwargs: Any,
    ) -> str:
        research_block = self._format_researched_knowledge_block(researched_knowledge)
        return (
            f"User Task: {task_description}{research_block}\n\n"
            "Analyze whether this task requires framework bootstrapping. If so, identify the "
            "framework, extract pre-specified parameters, use the researched latest/LTS versions "
            "above for recommended defaults, and formulate necessary architectural clarification "
            "questions. Output strictly valid JSON."
        )

    def _parse_llm_json(self, response_text: str) -> Optional[Dict[str, Any]]:
        """Extract and parse JSON object from LLM response text."""
        parsed = _extract_json_block(response_text, expect_list=False)
        if isinstance(parsed, dict) and "is_bootstrap" in parsed:
            return parsed
        return None

    @staticmethod
    def _normalize_key(key: str, framework: Optional[str] = None) -> str:
        """Convert camelCase/PascalCase/spaced keys to lowercase snake_case and map aliases."""
        s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", key)
        s2 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1)
        norm = re.sub(r"[\s\-]+", "_", s2).lower().strip("_")
        mapped = _KEY_ALIASES.get(norm, norm)
        if framework and "spring" in framework.lower() and mapped == "runtime_version":
            return "java_version"
        return mapped

    @staticmethod
    def _is_version_key(key: str) -> bool:
        """Return True when a clarifier parameter key represents a version selection."""
        norm = (key or "").strip().lower()
        return norm == "version" or norm.endswith("_version")

    @staticmethod
    def _normalize_user_version_input(key: str, raw_value: str) -> str:
        """Clean free-form user version input (e.g. 'Java 21 LTS' -> '21', 'v3.4.5' -> '3.4.5')."""
        cleaned = ClarifierAgent._clean_choice_value(raw_value)
        cleaned = re.sub(r"\s+lts\b", "", cleaned, flags=re.IGNORECASE).strip()
        if key == "java_version":
            cleaned = re.sub(r"^(?:java|jdk)\s*", "", cleaned, flags=re.IGNORECASE).strip()
        elif key.endswith("_version"):
            prefix = key[: -len("_version")].replace("_", r"[\s\-]*")
            cleaned = re.sub(rf"^{prefix}\s*", "", cleaned, flags=re.IGNORECASE).strip()
        if re.match(r"^v\d", cleaned, flags=re.IGNORECASE):
            cleaned = cleaned[1:].strip()
        return cleaned

    @staticmethod
    def _clean_choice_value(val: str) -> str:
        """Strip numbering prefixes (e.g. '1: ', '1) ', '1. ') and '(Recommended)' tags without stripping semver."""
        cleaned = re.sub(r"\s*\(Recommended\)\s*", "", val, flags=re.IGNORECASE).strip()
        return re.sub(r"^\d+(?:[:\)]\s*|\.\s+)", "", cleaned).strip()

    @staticmethod
    def _is_likely_bootstrap_task(task_description: str) -> bool:
        """Fast heuristic to detect new project/framework bootstrapping across any ecosystem."""
        if FrameworkBootstrapClarifier.detect_framework(task_description):
            return True
        desc_l = (task_description or "").lower()
        if re.search(
            r"\b(?:bootstrap|scaffold|initialize|init|start|setup|set up|create|build)\s+(?:a\s+|an\s+)?(?:new\s+)?[a-z0-9.#+\-\s]{0,40}\b(?:app|application|project|service|microservice|api|backend|frontend|portal|site|website|server|cli)\b",
            desc_l,
        ):
            return True
        return any(sig in desc_l for sig in _BOOTSTRAP_SIGNALS)

    def _gather_bootstrap_research(
        self,
        task_description: str,
        task_name: Optional[str] = None,
        interactive: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """Look up global ``~/.swainiti/knowledge/`` first and refresh stale/missing entries via Researcher."""
        if not self._is_likely_bootstrap_task(task_description):
            return None
        try:
            is_mock_client = (
                self._researcher_agent is None
                and self.model_client is not None
                and (
                    hasattr(self.model_client, "mock_calls")
                    or "mock" in type(self.model_client).__name__.lower()
                )
            )
            peer = self._get_researcher_peer()
            if not hasattr(peer, "research_for_bootstrap"):
                return None
            res = peer.research_for_bootstrap(
                task_description=task_description,
                task_name=task_name,
                caller_agent=self.name,
                web_enabled=False if is_mock_client else None,
                interactive=False if not interactive else None,
            )
            return res if isinstance(res, dict) else None
        except Exception:
            return None

    def _reconcile_resolved_params(
        self,
        resolved_params: Dict[str, str],
        framework: str,
        task_description: str,
        researched_knowledge: Optional[Dict[str, Any]],
    ) -> None:
        """Replace stale LLM-guessed versions with researched versions unless explicitly requested."""
        for param_key in list(resolved_params.keys()):
            rec_ver, _, _ = self._lookup_researched_version_for_key(
                param_key, framework, researched_knowledge
            )
            if not rec_ver:
                continue
            current_val = self._clean_choice_value(resolved_params[param_key])
            nums = re.findall(r"\d+(?:\.\d+)?", current_val)
            explicitly_requested = any(
                re.search(r"(?<![0-9.])" + re.escape(n) + r"(?![0-9.])", task_description)
                for n in nums
            )
            if not explicitly_requested and rec_ver not in current_val:
                resolved_params[param_key] = rec_ver

    def _resolve_question_answer(
        self,
        question: Dict[str, Any],
        key: str,
        framework: str,
        researched_knowledge: Optional[Dict[str, Any]],
        *,
        interactive: bool,
        prompt_ask_fn: Optional[Callable[..., str]],
    ) -> str:
        q_text = str(question.get("question", key.replace("_", " ").title()))
        raw_choices = [str(c) for c in question.get("choices", [])]
        default_val = str(question.get("default", raw_choices[0] if raw_choices else ""))
        raw_choices, default_val = self._reconcile_version_question_with_research(
            key, framework, raw_choices, default_val, researched_knowledge
        )
        clean_default = self._clean_choice_value(default_val)
        is_ver_q = self._is_version_key(key)

        if not (interactive and prompt_ask_fn and raw_choices):
            return (
                self._normalize_user_version_input(key, clean_default)
                if is_ver_q
                else clean_default
            )

        formatted_choices = [
            f"{i + 1}: {self._clean_choice_value(c)}" for i, c in enumerate(raw_choices)
        ]
        if is_ver_q:
            prompt_label = (
                f"\n[bold cyan]{q_text}[/bold cyan] "
                f"({', '.join(formatted_choices)} — or enter a custom version)"
            )
            valid_choices: Optional[List[str]] = None
        else:
            prompt_label = f"\n[bold cyan]{q_text}[/bold cyan] ({', '.join(formatted_choices)})"
            valid_choices = [str(i + 1) for i in range(len(raw_choices))] + raw_choices

        try:
            ans = prompt_ask_fn(
                prompt_label,
                choices=valid_choices,
                default=clean_default if is_ver_q else raw_choices[0],
            )
            ans_str = str(ans or "").strip()
            if ans_str in [str(i + 1) for i in range(len(raw_choices))]:
                chosen = raw_choices[int(ans_str) - 1]
            elif is_ver_q and ans_str.lower() == "custom":
                custom_ans = prompt_ask_fn(
                    f"[bold cyan]Enter custom {q_text}[/bold cyan]",
                    choices=None,
                    default=clean_default,
                )
                chosen = str(custom_ans or "").strip() or default_val
            else:
                chosen = ans_str or default_val

            cleaned_val = (
                self._normalize_user_version_input(key, chosen)
                if is_ver_q
                else self._clean_choice_value(chosen)
            )
            return cleaned_val or clean_default
        except Exception:
            return clean_default

    def _build_llm_bootstrap_config(
        self,
        llm_data: Dict[str, Any],
        task_description: str,
        researched_knowledge: Optional[Dict[str, Any]],
        *,
        interactive: bool,
        prompt_ask_fn: Optional[Callable[..., str]],
    ) -> Dict[str, str]:
        framework = str(llm_data.get("framework") or "Unknown Framework")
        resolved_params: Dict[str, str] = {
            self._normalize_key(str(k), framework): str(v)
            for k, v in llm_data.get("resolved_params", {}).items()
        }
        self._reconcile_resolved_params(
            resolved_params, framework, task_description, researched_knowledge
        )

        bootstrap_config: Dict[str, str] = {"framework": framework, **resolved_params}
        for q in llm_data.get("questions", []):
            key = self._normalize_key(str(q.get("key", "")), framework)
            if not key or key in bootstrap_config:
                continue
            bootstrap_config[key] = self._resolve_question_answer(
                q,
                key,
                framework,
                researched_knowledge,
                interactive=interactive,
                prompt_ask_fn=prompt_ask_fn,
            )

        build_tool_l = bootstrap_config.get("build_tool", "").lower()
        if "build_wrapper" not in bootstrap_config:
            if "gradle" in build_tool_l:
                bootstrap_config["build_wrapper"] = "gradlew / gradlew.bat"
            elif "maven" in build_tool_l:
                bootstrap_config["build_wrapper"] = "mvnw / mvnw.cmd"
        return bootstrap_config

    def clarify(
        self,
        task_description: str,
        prompt_ask_fn: Optional[Callable[..., str]] = None,
        interactive: bool = True,
        task_name: Optional[str] = None,
        researched_knowledge: Optional[Dict[str, Any]] = None,
        existing_tech_context: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, str]]:
        """Clarify architectural choices using global knowledge + ResearcherAgent + LLM fallback."""
        self._record_agent_run()
        if existing_tech_context and existing_tech_context.get("is_greenfield") is False:
            intent = classify_brownfield_prompt_intent(task_description)
            if intent == "existing_project":
                self.last_bootstrap_research = None
                return None
            if intent == "ambiguous":
                if not (interactive and prompt_ask_fn):
                    self.last_bootstrap_research = None
                    return None
                stack_label = (
                    existing_tech_context.get("framework")
                    or existing_tech_context.get("language")
                    or "existing"
                )
                try:
                    ans = prompt_ask_fn(
                        f"\n[bold yellow]Existing {stack_label} project detected in this directory.[/bold yellow]\n"
                        "[cyan]Are you adding to this existing project or creating a new project? "
                        "(1: Existing project (Recommended), 2: New project)[/cyan]",
                        choices=["1", "2", "existing", "new"],
                        default="1",
                    )
                    if str(ans or "").strip().lower() not in ("2", "new"):
                        self.last_bootstrap_research = None
                        return None
                except Exception:
                    self.last_bootstrap_research = None
                    return None

        effective_research = (
            researched_knowledge
            if researched_knowledge is not None
            else self._gather_bootstrap_research(
                task_description=task_description,
                task_name=task_name,
                interactive=interactive,
            )
        )
        self.last_bootstrap_research = effective_research

        llm_data: Optional[Dict[str, Any]] = None
        try:
            raw_response = self.run(task_description, researched_knowledge=effective_research)
            llm_data = self._parse_llm_json(raw_response)
        except Exception:
            llm_data = None

        if llm_data is not None:
            if not llm_data.get("is_bootstrap"):
                return None
            bootstrap_config = self._build_llm_bootstrap_config(
                llm_data,
                task_description,
                effective_research,
                interactive=interactive,
                prompt_ask_fn=prompt_ask_fn,
            )
            if task_name:
                self._record_todo(
                    task_name, bootstrap_config.get("framework", "Framework"), bootstrap_config
                )
            return bootstrap_config

        fallback_config = FrameworkBootstrapClarifier.clarify(
            task_description=task_description,
            prompt_ask_fn=prompt_ask_fn,
            interactive=interactive,
            researched_knowledge=effective_research,
        )
        if fallback_config and task_name:
            self._record_todo(
                task_name,
                fallback_config.get("framework", "Framework"),
                fallback_config,
            )
        return fallback_config

    def _record_todo(self, task_name: str, framework: str, config_dict: Dict[str, str]) -> None:
        items = "\n".join(f"- [x] {k}: {v}" for k, v in config_dict.items())
        todo_text = (
            f"# Todo Progress for task: {task_name} (clarifier)\n"
            f"- [x] Analyzed task for framework bootstrapping\n"
            f"- [x] Configured {framework} architectural choices:\n"
            f"{items}\n"
        )
        write_todo_file(self.repo_path, task_name, "clarifier", todo_text)

    def _build_requirements_system_instruction(self) -> str:
        return apply_grounding_policy(
            "You are a lightweight Functional Requirements & Architecture Clarifier Agent in a "
            "multi-agent coding system.\n"
            "Your job is to inspect the user task and any provided existing repository context or "
            "code excerpts to detect ONLY genuine functional or behavioral ambiguities that could "
            "cause mismatches between implementation and automated QA tests.\n\n"
            "WHAT TO CHECK:\n"
            "- Precision and rounding rules (e.g., preserving existing `round(..., 2)` or `Decimal`)\n"
            "- Boundary conditions (inclusive vs. exclusive thresholds, empty/zero/negative/null handling)\n"
            "- Invalid-input error handling (exception type, HTTP status code, fallback value)\n"
            "- Out-of-scope modules or public contract changes (function signatures, return types, exports)\n\n"
            "INSTRUCTIONS:\n"
            "1. If the prompt and existing code contracts are already unambiguous, return:\n"
            '   {"ambiguous": false, "questions": [], "assumptions": [], "preserved_contracts": [...]}\n'
            "   Do NOT invent unnecessary questions.\n"
            "2. If genuine ambiguities exist, formulate AT MOST 3 (1 to 3) concise, high-signal "
            "multiple-choice questions. For each question, provide 2 to 3 concrete choices and mark "
            "the safest default grounded in existing repository contracts with '(Recommended)'.\n"
            "3. Record observed existing code contracts that downstream agents MUST preserve "
            "(e.g., return types, rounding/precision, signatures, exports) in 'preserved_contracts'.\n"
            "4. Record any explicit non-question assumptions in 'assumptions'.\n"
            "5. Use lowercase snake_case for all question keys.\n\n"
            "RESPONSE FORMAT:\n"
            "Respond ONLY with a valid JSON object matching this schema:\n"
            "{\n"
            '  "ambiguous": true,\n'
            '  "questions": [\n'
            "    {\n"
            '      "key": "rounding_policy",\n'
            '      "question": "Short question text",\n'
            '      "choices": ["Safe repo-grounded option (Recommended)", "Alternative option"],\n'
            '      "default": "Safe repo-grounded option"\n'
            "    }\n"
            "  ],\n"
            '  "assumptions": ["Concise assumption"],\n'
            '  "preserved_contracts": ["Existing function signature or rounding contract to preserve"]\n'
            "}\n"
            "Do NOT include markdown prose outside the JSON."
        )

    def _build_requirements_prompt(
        self,
        task_description: str,
        existing_tech_context: Optional[Dict[str, Any]] = None,
        brownfield_localization: Optional[Dict[str, Any]] = None,
        code_excerpts: str = "",
    ) -> str:
        is_brownfield = bool(
            (existing_tech_context and existing_tech_context.get("is_greenfield") is False)
            or brownfield_localization
        )
        mode = "brownfield" if is_brownfield else "greenfield"
        sections = [f"User Task: {task_description}", f"Repository Mode: {mode}"]

        if isinstance(existing_tech_context, dict) and existing_tech_context:
            stack_parts = [
                f"{k}={existing_tech_context[k]}"
                for k in ("language", "language_version", "framework", "framework_version")
                if existing_tech_context.get(k)
            ]
            if stack_parts:
                sections.append("Detected Stack: " + ", ".join(stack_parts))

        if isinstance(brownfield_localization, dict) and brownfield_localization:
            targets = list(brownfield_localization.get("target_files") or [])[:6]
            refs = list(brownfield_localization.get("reference_files") or [])[:6]
            conventions = list(brownfield_localization.get("conventions_observed") or [])[:6]
            loc_lines = []
            if targets:
                loc_lines.append("Target Files: " + ", ".join(str(p) for p in targets))
            if refs:
                loc_lines.append("Reference Files: " + ", ".join(str(p) for p in refs))
            if conventions:
                loc_lines.append("Observed Conventions: " + "; ".join(str(c) for c in conventions))
            if loc_lines:
                sections.append("Brownfield Localization:\n" + "\n".join(loc_lines))

        if code_excerpts and code_excerpts.strip():
            sections.append("Relevant Code Excerpts:\n" + code_excerpts.strip())

        sections.append(
            "Check for genuine functional ambiguities (precision/rounding, boundary conditions, "
            "invalid-input handling, out-of-scope modules/contracts). Output strictly valid JSON."
        )
        return "\n\n".join(sections)

    def _record_requirements_todo(
        self,
        task_name: str,
        payload: Dict[str, Any],
    ) -> None:
        lines: List[str] = [
            f"- [x] Checked functional requirements ({payload.get('mode', 'general')} mode)"
        ]
        for item in payload.get("resolved_requirements") or []:
            source_label = "user" if item.get("source") == "user" else "default"
            lines.append(
                f"- [x] {item.get('key', 'requirement')}: {item.get('decision', '')} ({source_label})"
            )
        for assumption in payload.get("assumptions") or []:
            lines.append(f"- [x] Assumption: {assumption}")
        for contract in payload.get("preserved_contracts") or []:
            lines.append(f"- [x] Preserve contract: {contract}")
        section = "\n".join(lines) + "\n"

        existing = read_todo_file(self.repo_path, task_name, "clarifier")
        if existing and existing.strip():
            combined = existing.rstrip() + "\n" + section
        else:
            combined = f"# Todo Progress for task: {task_name} (clarifier)\n{section}"
        write_todo_file(self.repo_path, task_name, "clarifier", combined)

    def clarify_requirements(
        self,
        task_description: str,
        *,
        prompt_ask_fn: Optional[Callable[..., str]] = None,
        interactive: bool = True,
        task_name: Optional[str] = None,
        existing_tech_context: Optional[Dict[str, Any]] = None,
        brownfield_localization: Optional[Dict[str, Any]] = None,
        code_excerpts: str = "",
    ) -> Dict[str, Any]:
        """Run a concise functional requirements & contract ambiguity check (0–3 questions)."""
        if not (task_description or "").strip():
            return {}

        is_brownfield = bool(
            (existing_tech_context and existing_tech_context.get("is_greenfield") is False)
            or brownfield_localization
        )
        mode = "brownfield" if is_brownfield else "greenfield"

        self._record_agent_run()
        system_instruction = self._build_requirements_system_instruction()
        prompt = self._build_requirements_prompt(
            task_description,
            existing_tech_context=existing_tech_context,
            brownfield_localization=brownfield_localization,
            code_excerpts=code_excerpts,
        )
        try:
            raw_response = self._generate(
                prompt,
                system_instruction,
                phase="requirements_clarify",
            )
            parsed = _extract_json_block(raw_response, expect_list=False)
        except Exception:
            return {}

        expected_keys = ("ambiguous", "questions", "assumptions", "preserved_contracts")
        if not isinstance(parsed, dict) or not any(k in parsed for k in expected_keys):
            return {}

        assumptions = [str(a).strip() for a in (parsed.get("assumptions") or []) if str(a).strip()]
        preserved_contracts = [
            str(c).strip() for c in (parsed.get("preserved_contracts") or []) if str(c).strip()
        ]
        raw_questions = [q for q in (parsed.get("questions") or []) if isinstance(q, dict)][:3]
        ambiguous = bool(parsed.get("ambiguous")) and bool(raw_questions)

        if not ambiguous:
            if not assumptions and not preserved_contracts:
                return {}
            result: Dict[str, Any] = {
                "mode": mode,
                "ambiguous": False,
                "resolved_requirements": [],
                "assumptions": assumptions,
                "preserved_contracts": preserved_contracts,
            }
            if task_name:
                self._record_requirements_todo(task_name, result)
            return result

        resolved: List[Dict[str, str]] = []
        for idx, q in enumerate(raw_questions, start=1):
            raw_key = str(q.get("key") or f"requirement_{idx}")
            norm_key = self._normalize_key(raw_key)
            q_text = str(q.get("question") or norm_key.replace("_", " ").title()).strip()
            raw_choices = [str(c).strip() for c in (q.get("choices") or []) if str(c).strip()]
            default_raw = str(q.get("default") or (raw_choices[0] if raw_choices else "")).strip()
            clean_default = self._clean_choice_value(default_raw)

            decision = clean_default
            source = "default"
            if interactive and callable(prompt_ask_fn):
                if raw_choices:
                    formatted_choices = [
                        f"{i + 1}: {self._clean_choice_value(c)}" for i, c in enumerate(raw_choices)
                    ]
                    prompt_label = (
                        f"\n[bold cyan]{q_text}[/bold cyan] ({', '.join(formatted_choices)})"
                    )
                else:
                    prompt_label = f"\n[bold cyan]{q_text}[/bold cyan]"
                try:
                    ans = prompt_ask_fn(
                        prompt_label,
                        choices=None,
                        default=clean_default,
                    )
                    ans_str = str(ans or "").strip()
                    if ans_str:
                        if raw_choices and ans_str in [str(i + 1) for i in range(len(raw_choices))]:
                            decision = self._clean_choice_value(raw_choices[int(ans_str) - 1])
                        else:
                            decision = self._clean_choice_value(ans_str)
                        source = "user"
                except KeyboardInterrupt:
                    raise
                except EOFError:
                    decision = clean_default
                    source = "default"
                except Exception:
                    decision = clean_default
                    source = "default"

            if decision:
                resolved.append(
                    {
                        "key": norm_key,
                        "question": q_text,
                        "decision": decision,
                        "source": source,
                    }
                )

        result = {
            "mode": mode,
            "ambiguous": True,
            "resolved_requirements": resolved,
            "assumptions": assumptions,
            "preserved_contracts": preserved_contracts,
        }
        if task_name:
            self._record_requirements_todo(task_name, result)
        return result
