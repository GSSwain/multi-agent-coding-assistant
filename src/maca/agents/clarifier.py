import json
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from maca.agents.base import BaseAgent
from maca.clarifier import FrameworkBootstrapClarifier
from maca.todo import write_todo_file


class ClarifierAgent(BaseAgent):
    """Architecture Clarifier Agent.

    Uses global researched knowledge (``~/.maca/knowledge/``, lazily refreshed via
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
        return (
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
        if isinstance(versions, dict) and versions:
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
        if sources:
            urls = [
                str(s.get("url", "")) for s in sources[:4] if isinstance(s, dict) and s.get("url")
            ]
            if urls:
                lines.append(f"Official Sources: {', '.join(urls)}")
        if not lines:
            return ""
        return "\n\n[Researched Global Knowledge (~/.maca/knowledge)]:\n" + "\n".join(lines)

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
        rec_defaults = researched_knowledge.get("recommended_defaults") or {}

        from maca.knowledge_store import normalize_tech_key

        norm_key = (key or "").strip().lower()
        tech_slug: Optional[str] = None
        if norm_key in ("framework_version", "version"):
            tech_slug = normalize_tech_key(framework)
        elif norm_key in ("language_version", "runtime_version", "sdk_version"):
            runtime_candidates = (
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
            tech_slug = next((r for r in runtime_candidates if r in versions), None)
        elif norm_key.endswith("_version"):
            prefix = norm_key[: -len("_version")]
            tech_slug = normalize_tech_key(prefix)
            if tech_slug not in versions and prefix in ("jdk", "jvm"):
                tech_slug = "java"
            elif tech_slug not in versions and prefix in ("csharp", "aspnet"):
                tech_slug = "dotnet"
            elif tech_slug not in versions and prefix in ("boot",):
                tech_slug = "spring-boot"
        else:
            return None, [], False

        if not tech_slug or tech_slug not in versions:
            return None, [], False
        meta = versions.get(tech_slug)
        if not isinstance(meta, dict):
            return None, [], False

        # Prefer LTS whenever the official release source publishes an LTS track (e.g., Java, Node, .NET)
        is_lts = bool(meta.get("lts_version"))
        rec_ver = str(meta["lts_version"] if is_lts else (meta.get("version") or "")).strip()
        if not rec_ver:
            return None, [], False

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
        if not rec_ver:
            return raw_choices, default_val

        # Check if the researched version is already the primary default
        cleaned_default = cls._clean_choice_value(default_val)
        if rec_ver in cleaned_default:
            return raw_choices, default_val

        prefix = "Java " if key == "java_version" else ""
        lts_suffix = " LTS" if is_lts else ""
        rebuilt: List[str] = []
        seen_vals: set = set()
        for idx, ver in enumerate(supported):
            if ver in seen_vals:
                continue
            seen_vals.add(ver)
            label = f"{prefix}{ver}{lts_suffix}"
            if idx == 0:
                label += " (Recommended)"
            rebuilt.append(label)

        # Preserve any distinct LLM-proposed alternatives after the researched options (up to 3 total)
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
        cleaned = response_text.strip()
        if "```" in cleaned:
            matches = re.findall(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL)
            if matches:
                cleaned = matches[0].strip()

        try:
            data = json.loads(cleaned)
            if isinstance(data, dict) and "is_bootstrap" in data:
                return data
        except Exception:
            pass

        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                if isinstance(data, dict) and "is_bootstrap" in data:
                    return data
            except Exception:
                pass

        return None

    @staticmethod
    def _normalize_key(key: str, framework: Optional[str] = None) -> str:
        """Convert camelCase/PascalCase/spaced keys to lowercase snake_case and map aliases."""
        s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", key)
        s2 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1)
        s3 = re.sub(r"[\s\-]+", "_", s2)
        norm = s3.lower().strip("_")

        aliases = {
            "build_system": "build_tool",
            "build_utility": "build_tool",
            "java": "java_version",
            "jdk": "java_version",
            "jdk_version": "java_version",
            "boot_version": "spring_boot_version",
            "spring_version": "spring_boot_version",
        }
        mapped = aliases.get(norm, norm)
        if framework and "spring" in framework.lower() and mapped == "runtime_version":
            mapped = "java_version"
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
        cleaned = re.sub(r"^\d+(?:[:\)]\s*|\.\s+)", "", cleaned).strip()
        return cleaned

    @staticmethod
    def _is_likely_bootstrap_task(task_description: str) -> bool:
        """Fast heuristic to detect new project/framework bootstrapping across any ecosystem."""
        if FrameworkBootstrapClarifier.detect_framework(task_description):
            return True
        desc_l = (task_description or "").lower()
        # General greenfield project intent (language/framework agnostic)
        if re.search(
            r"\b(?:bootstrap|scaffold|initialize|init|start|setup|set up|create|build)\s+(?:a\s+|an\s+)?(?:new\s+)?[a-z0-9.#+\-\s]{0,40}\b(?:app|application|project|service|microservice|api|backend|frontend|portal|site|website|server|cli)\b",
            desc_l,
        ):
            return True
        bootstrap_signals = (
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
        return any(sig in desc_l for sig in bootstrap_signals)

    def _gather_bootstrap_research(
        self,
        task_description: str,
        task_name: Optional[str] = None,
        interactive: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """Look up global ``~/.maca/knowledge/`` first and refresh stale/missing entries via Researcher."""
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
            if hasattr(peer, "research_for_bootstrap"):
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
        return None

    def clarify(
        self,
        task_description: str,
        prompt_ask_fn: Optional[Callable[..., str]] = None,
        interactive: bool = True,
        task_name: Optional[str] = None,
        researched_knowledge: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, str]]:
        """Clarify architectural choices using global knowledge + ResearcherAgent + LLM fallback."""
        effective_research = researched_knowledge
        if effective_research is None:
            effective_research = self._gather_bootstrap_research(
                task_description=task_description,
                task_name=task_name,
                interactive=interactive,
            )
        self.last_bootstrap_research = effective_research

        llm_data: Optional[Dict[str, Any]] = None

        # 1. Attempt LLM generation grounded in researched global knowledge
        try:
            raw_response = self.run(task_description, researched_knowledge=effective_research)
            llm_data = self._parse_llm_json(raw_response)
        except Exception:
            llm_data = None

        # 2. If LLM provided valid structured output
        if llm_data is not None:
            if not llm_data.get("is_bootstrap"):
                return None

            framework = str(llm_data.get("framework") or "Unknown Framework")
            resolved_params: Dict[str, str] = {
                self._normalize_key(str(k), framework): str(v)
                for k, v in llm_data.get("resolved_params", {}).items()
            }
            # Reconcile stale LLM-hallucinated versions in resolved_params when the user did NOT
            # explicitly mention that version in the prompt and fresh research exists.
            for param_key in list(resolved_params.keys()):
                rec_ver, _, _ = self._lookup_researched_version_for_key(
                    param_key, framework, effective_research
                )
                if rec_ver:
                    current_val = self._clean_choice_value(resolved_params[param_key])
                    nums = re.findall(r"\d+(?:\.\d+)?", current_val)
                    explicitly_requested = any(
                        re.search(r"(?<![0-9.])" + re.escape(n) + r"(?![0-9.])", task_description)
                        for n in nums
                    )
                    if not explicitly_requested and rec_ver not in current_val:
                        resolved_params[param_key] = rec_ver

            questions: List[Dict[str, Any]] = llm_data.get("questions", [])

            bootstrap_config: Dict[str, str] = {"framework": framework}
            bootstrap_config.update(resolved_params)

            for q in questions:
                raw_key = str(q.get("key", ""))
                key = self._normalize_key(raw_key, framework)
                if not key or key in bootstrap_config:
                    continue

                q_text = str(q.get("question", key.replace("_", " ").title()))
                raw_choices = [str(c) for c in q.get("choices", [])]
                default_val = str(q.get("default", raw_choices[0] if raw_choices else ""))
                raw_choices, default_val = self._reconcile_version_question_with_research(
                    key, framework, raw_choices, default_val, effective_research
                )
                clean_default = self._clean_choice_value(default_val)

                if interactive and prompt_ask_fn and raw_choices:
                    is_ver_q = self._is_version_key(key)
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
                        prompt_label = (
                            f"\n[bold cyan]{q_text}[/bold cyan] ({', '.join(formatted_choices)})"
                        )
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
                        elif ans_str:
                            chosen = ans_str
                        else:
                            chosen = default_val

                        cleaned_val = (
                            self._normalize_user_version_input(key, chosen)
                            if is_ver_q
                            else self._clean_choice_value(chosen)
                        )
                        bootstrap_config[key] = cleaned_val or clean_default
                    except Exception:
                        bootstrap_config[key] = clean_default
                else:
                    bootstrap_config[key] = (
                        self._normalize_user_version_input(key, clean_default)
                        if self._is_version_key(key)
                        else clean_default
                    )

            # Ensure build wrapper metadata is recorded when build tool is resolved
            build_tool_l = bootstrap_config.get("build_tool", "").lower()
            if "gradle" in build_tool_l and "build_wrapper" not in bootstrap_config:
                bootstrap_config["build_wrapper"] = "gradlew / gradlew.bat"
            elif "maven" in build_tool_l and "build_wrapper" not in bootstrap_config:
                bootstrap_config["build_wrapper"] = "mvnw / mvnw.cmd"

            if task_name:
                self._record_todo(task_name, framework, bootstrap_config)

            return bootstrap_config

        # 3. Fallback: Use deterministic FrameworkBootstrapClarifier fed with researched knowledge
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


if __name__ == "__main__":
    import sys

    from maca.models.factory import get_model_client

    payload = json.loads(sys.stdin.read())
    args = payload.get("args", {})
    context = args.get("context", {})
    client = get_model_client(
        args.get("model_name"), complexity=args.get("complexity") or context.get("complexity")
    )
    repo_path = args.get("repo_path") or context.get("repo_path", ".")
    task_name = args.get("task_name") or context.get("task_name", "")
    task_desc = args.get("task_description") or context.get("task", "")
    allowed_dir = args.get("allowed_directory") or context.get("allowed_directory") or "."
    interactive = args.get("interactive", False)

    agent = ClarifierAgent(client, repo_path=repo_path, allowed_directory=allowed_dir)
    result = agent.clarify(
        task_description=task_desc,
        prompt_ask_fn=None,
        interactive=interactive,
        task_name=task_name,
    )
    json.dump(
        {
            "result": result,
            "agent": "clarifier",
            "completed": True,
            "update": {
                "bootstrap_config": result,
                "bootstrap_research": agent.last_bootstrap_research,
            },
        },
        sys.stdout,
    )
