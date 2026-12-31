"""Framework bootstrap clarification and requirements elicitation.

Derives recommended versions and defaults dynamically from researched global
knowledge (``~/.swainiti/knowledge/`` refreshed lazily via ``ResearcherAgent``) or
explicit user prompt specifications rather than hardcoding stale versions.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Tuple


def _extract_version_from_prompt(task_description: str, patterns: Tuple[str, ...]) -> Optional[str]:
    """Extract an explicitly requested version token from ``task_description``."""
    for pat in patterns:
        match = re.search(pat, task_description, flags=re.IGNORECASE)
        if match:
            val = match.group(1).strip()
            if val:
                return val
    return None


def _get_researched_version(
    researched_knowledge: Optional[Dict[str, Any]],
    tech_key: str,
    *,
    prefer_lts: bool = False,
) -> Optional[str]:
    """Read a researched latest or LTS version for ``tech_key`` from bootstrap research output."""
    if not isinstance(researched_knowledge, dict):
        return None
    for section_key, version_field in (("versions", "version"), ("entries", "latest_version")):
        section = researched_knowledge.get(section_key)
        if not isinstance(section, dict):
            continue
        meta = section.get(tech_key)
        if not isinstance(meta, dict):
            continue
        if prefer_lts and meta.get("lts_version"):
            return str(meta["lts_version"]).strip()
        if meta.get(version_field):
            return str(meta[version_field]).strip()
    return None


def _get_researched_supported_versions(
    researched_knowledge: Optional[Dict[str, Any]],
    tech_key: str,
) -> List[str]:
    """Read supported versions list (if provided by official metadata) for ``tech_key``."""
    if not isinstance(researched_knowledge, dict):
        return []
    defaults = researched_knowledge.get("recommended_defaults")
    if isinstance(defaults, dict):
        tech_def = defaults.get(tech_key)
        if isinstance(tech_def, dict) and isinstance(tech_def.get("supported_versions"), list):
            return [str(v).strip() for v in tech_def["supported_versions"] if str(v).strip()]
    entries = researched_knowledge.get("entries")
    if isinstance(entries, dict):
        entry = entries.get(tech_key)
        if isinstance(entry, dict):
            rec = entry.get("recommended_defaults")
            if isinstance(rec, dict) and isinstance(rec.get("supported_versions"), list):
                return [str(v).strip() for v in rec["supported_versions"] if str(v).strip()]
    return []


def _ask_choice(
    prompt_ask_fn: Optional[Callable[..., str]],
    interactive: bool,
    *,
    prompt: str,
    choices: List[str],
    default_choice: str,
    default_value: str,
    answer_map: Dict[str, str],
) -> str:
    """Ask a multiple-choice prompt when interactive, mapping normalized responses to values."""
    if not (interactive and prompt_ask_fn):
        return default_value
    try:
        ans = prompt_ask_fn(prompt, choices=choices, default=default_choice)
        ans_str = str(ans or "").strip().lower()
        return answer_map.get(ans_str, default_value)
    except Exception:
        return default_value


def _resolve_version_choice(
    task_description: str,
    prompt_ask_fn: Optional[Callable[..., str]],
    interactive: bool,
    researched_knowledge: Optional[Dict[str, Any]],
    *,
    tech_key: str,
    prompt_patterns: Tuple[str, ...],
    label: str,
    fallback_default: str,
    prefer_lts: bool = False,
    option_prefix: str = "",
    strip_prefix_pattern: Optional[str] = None,
) -> str:
    """Resolve a runtime or framework version from prompt text, interactive input, or research."""
    researched = _get_researched_version(researched_knowledge, tech_key, prefer_lts=prefer_lts)
    supported = _get_researched_supported_versions(researched_knowledge, tech_key)

    explicit = _extract_version_from_prompt(task_description, prompt_patterns)
    if explicit:
        # When the user names a major-only version (e.g. "Spring Boot 3") for a dotted-version
        # framework, pin to the latest matching major.minor release if researched, else "<major>.x".
        known_versions = ([researched] if researched else []) + supported
        if (
            explicit.isdigit()
            and not any(v == explicit for v in known_versions)
            and any("." in v for v in known_versions)
        ):
            for candidate in known_versions:
                if candidate.startswith(f"{explicit}."):
                    return candidate
            return f"{explicit}.x"
        return explicit

    default_ver = researched or (supported[0] if supported else fallback_default)

    if not (interactive and prompt_ask_fn):
        return default_ver

    options = list(dict.fromkeys([default_ver] + [v for v in supported if v != default_ver]))[:3]
    formatted = ", ".join(f"{i + 1}: {option_prefix}{opt}" for i, opt in enumerate(options))
    try:
        ans = prompt_ask_fn(
            f"[bold cyan]{label}[/bold cyan] ({formatted} — or enter custom version)",
            choices=None,
            default=default_ver,
        )
        ans_str = str(ans or "").strip()
        if ans_str.isdigit() and 1 <= int(ans_str) <= len(options):
            return options[int(ans_str) - 1]
        if not ans_str:
            return default_ver
        if strip_prefix_pattern:
            cleaned = re.sub(strip_prefix_pattern, "", ans_str, flags=re.IGNORECASE).strip()
            return cleaned or default_ver
        return ans_str.lstrip("vV").strip() or default_ver
    except Exception:
        return default_ver


def _detect_js_package_manager(desc_lower: str) -> str:
    if "pnpm" in desc_lower:
        return "pnpm"
    if "yarn" in desc_lower:
        return "yarn"
    return "npm"


def _resolve_js_language(
    desc_lower: str,
    prompt_ask_fn: Optional[Callable[..., str]],
    interactive: bool,
    *,
    prompt_header: str,
) -> str:
    tokens = desc_lower.split()
    if "javascript" in desc_lower or "js" in tokens:
        return "JavaScript"
    if "typescript" in desc_lower or "ts" in tokens:
        return "TypeScript"
    return _ask_choice(
        prompt_ask_fn,
        interactive,
        prompt=f"{prompt_header} (1: TypeScript, 2: JavaScript)",
        choices=["1", "2", "TypeScript", "JavaScript"],
        default_choice="TypeScript",
        default_value="TypeScript",
        answer_map={"2": "JavaScript", "javascript": "JavaScript"},
    )


def _jvm_build_wrapper(build_tool: str) -> str:
    return "gradlew / gradlew.bat" if "gradle" in build_tool.lower() else "mvnw / mvnw.cmd"


class FrameworkBootstrapClarifier:
    """Detects greenfield framework bootstrap tasks and elicits ambiguous
    architectural parameters (build tool, runtime version, language, etc.)
    using researched knowledge instead of hardcoded versions.
    """

    @staticmethod
    def _is_code_level_artifact_without_project(desc_lower: str) -> bool:
        """Return True when the prompt targets a code artifact (class/endpoint/script) rather than a project."""
        has_code_artifact = bool(
            re.search(
                r"\b(?:class|function|method|endpoint|route|controller|handler|script|module|"
                r"component|hook|model|schema|migration|middleware|tests?|service\s+class|"
                r"api\s+endpoint|api\s+route)\b",
                desc_lower,
            )
        )
        if not has_code_artifact:
            return False
        has_project_noun = bool(
            re.search(
                r"\b(?:bootstrap|scaffold|initialize|project|app|application|microservice|"
                r"portal|starter|sub-?project|create-react-app|create-next-app)\b",
                desc_lower,
            )
        )
        return not has_project_noun

    @staticmethod
    def detect_framework(task_description: str) -> Optional[str]:
        """Detect if the task describes bootstrapping a known framework project."""
        desc_lower = task_description.lower()
        if FrameworkBootstrapClarifier._is_code_level_artifact_without_project(desc_lower):
            return None
        if any(
            kw in desc_lower
            for kw in ("spring boot", "springboot", "spring-boot", "spring microservice")
        ):
            return "spring_boot"
        if any(
            kw in desc_lower
            for kw in (
                "spring framework",
                "spring mvc",
                "spring context",
                "spring xml",
                "spring bean",
            )
        ) or ("spring" in desc_lower.split() and "boot" not in desc_lower):
            return "spring_framework"
        if any(kw in desc_lower for kw in ("nextjs", "next.js", "create-next-app")):
            return "nextjs"
        if any(kw in desc_lower for kw in ("create-react-app", "react app", "react spa")):
            return "react"
        if any(
            kw in desc_lower
            for kw in ("fastapi app", "fastapi service", "fastapi microservice", "fastapi project")
        ):
            return "fastapi"
        return None

    @classmethod
    def clarify(
        cls,
        task_description: str,
        prompt_ask_fn: Optional[Callable[..., str]] = None,
        interactive: bool = True,
        researched_knowledge: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, str]]:
        """Clarify architectural bootstrap parameters for the detected framework."""
        framework = cls.detect_framework(task_description)
        handlers = {
            "spring_boot": cls._clarify_spring_boot,
            "spring_framework": cls._clarify_spring_framework,
            "nextjs": cls._clarify_nextjs,
            "react": cls._clarify_react,
            "fastapi": cls._clarify_fastapi,
        }
        handler = handlers.get(framework or "")
        if handler is None:
            return None
        return handler(task_description, prompt_ask_fn, interactive, researched_knowledge)

    @classmethod
    def _clarify_spring_boot(
        cls,
        task_description: str,
        prompt_ask_fn: Optional[Callable[..., str]],
        interactive: bool,
        researched_knowledge: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        desc_lower = task_description.lower()

        if "gradle" in desc_lower:
            build_tool = "Gradle (Kotlin DSL)"
        elif "maven" in desc_lower or "pom.xml" in desc_lower:
            build_tool = "Maven"
        else:
            build_tool = _ask_choice(
                prompt_ask_fn,
                interactive,
                prompt="\n[bold cyan]Spring Boot Build Tool[/bold cyan] (1: Maven, 2: Gradle)",
                choices=["1", "2", "Maven", "Gradle"],
                default_choice="Maven",
                default_value="Maven",
                answer_map={"2": "Gradle (Kotlin DSL)", "gradle": "Gradle (Kotlin DSL)"},
            )

        java_version = _resolve_version_choice(
            task_description,
            prompt_ask_fn,
            interactive,
            researched_knowledge,
            tech_key="java",
            prompt_patterns=(r"\bjava\s+(\d+)\b", r"\bjdk\s*(\d+)\b"),
            label="Java Version",
            fallback_default="latest LTS",
            prefer_lts=True,
            option_prefix="Java ",
            strip_prefix_pattern=r"^(?:java|jdk)\s*",
        )

        spring_boot_version = _resolve_version_choice(
            task_description,
            prompt_ask_fn,
            interactive,
            researched_knowledge,
            tech_key="spring-boot",
            prompt_patterns=(r"\bspring[\s-]*boot\s+v?(\d+(?:\.\d+(?:\.\d+|\.x)?|\.x)?)\b",),
            label="Spring Boot Version",
            fallback_default="latest",
        )

        if "kotlin" in desc_lower:
            language = "Kotlin"
        elif "java" in desc_lower:
            language = "Java"
        else:
            language = _ask_choice(
                prompt_ask_fn,
                interactive,
                prompt="[bold cyan]Language[/bold cyan] (1: Java, 2: Kotlin)",
                choices=["1", "2", "Java", "Kotlin"],
                default_choice="Java",
                default_value="Java",
                answer_map={"2": "Kotlin", "kotlin": "Kotlin"},
            )

        result: Dict[str, str] = {
            "framework": "Spring Boot",
            "build_tool": build_tool,
            "java_version": java_version,
            "spring_boot_version": spring_boot_version,
            "language": language,
            "build_wrapper": _jvm_build_wrapper(build_tool),
        }
        build_key = "gradle" if "gradle" in build_tool.lower() else "maven"
        researched_build_ver = _get_researched_version(researched_knowledge, build_key)
        if researched_build_ver:
            result[f"{build_key}_version"] = researched_build_ver
        return result

    @classmethod
    def _clarify_spring_framework(
        cls,
        task_description: str,
        prompt_ask_fn: Optional[Callable[..., str]],
        interactive: bool,
        researched_knowledge: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        desc_lower = task_description.lower()

        has_explicit_classic = any(
            kw in desc_lower
            for kw in ("classic", "spring framework", "spring-framework", "spring mvc", "xml")
        )
        if interactive and prompt_ask_fn and not has_explicit_classic:
            chosen_flavor = _ask_choice(
                prompt_ask_fn,
                interactive,
                prompt="\n[bold cyan]Spring Flavor[/bold cyan] (1: Spring Boot [Embedded Server, Starters], 2: Classic Spring Framework [WAR / IoC / MVC])",
                choices=[
                    "1",
                    "2",
                    "Spring Boot",
                    "Classic Spring Framework",
                    "Spring Framework",
                ],
                default_choice="Spring Boot",
                default_value="classic",
                answer_map={"1": "boot", "spring boot": "boot", "boot": "boot"},
            )
            if chosen_flavor == "boot":
                return cls._clarify_spring_boot(
                    task_description, prompt_ask_fn, interactive, researched_knowledge
                )

        words = desc_lower.split()
        if "war" in words:
            packaging = "WAR (Servlet Container deployment)"
        elif "jar" in words:
            packaging = "JAR (Standalone Spring Context)"
        else:
            packaging = _ask_choice(
                prompt_ask_fn,
                interactive,
                prompt="[bold cyan]Packaging[/bold cyan] (1: WAR [Tomcat/Jetty deployment], 2: JAR [Standalone IoC])",
                choices=["1", "2", "WAR", "JAR"],
                default_choice="WAR",
                default_value="WAR (Servlet Container deployment)",
                answer_map={
                    "2": "JAR (Standalone Spring Context)",
                    "jar": "JAR (Standalone Spring Context)",
                },
            )

        if "xml" in desc_lower:
            config_style = "XML (applicationContext.xml)"
        elif "java" in desc_lower or "@configuration" in desc_lower:
            config_style = "Java Config (@Configuration)"
        else:
            config_style = _ask_choice(
                prompt_ask_fn,
                interactive,
                prompt="[bold cyan]Configuration Style[/bold cyan] (1: Java Config [@Configuration], 2: XML [applicationContext.xml])",
                choices=["1", "2", "Java Config", "XML"],
                default_choice="Java Config",
                default_value="Java Config (@Configuration)",
                answer_map={
                    "2": "XML (applicationContext.xml)",
                    "xml": "XML (applicationContext.xml)",
                },
            )

        if "gradle" in desc_lower:
            build_tool = "Gradle"
        elif "maven" in desc_lower or "pom.xml" in desc_lower:
            build_tool = "Maven"
        else:
            build_tool = _ask_choice(
                prompt_ask_fn,
                interactive,
                prompt="[bold cyan]Build Tool[/bold cyan] (1: Maven, 2: Gradle)",
                choices=["1", "2", "Maven", "Gradle"],
                default_choice="Maven",
                default_value="Maven",
                answer_map={"2": "Gradle", "gradle": "Gradle"},
            )

        result: Dict[str, str] = {
            "framework": "Spring Framework (Classic)",
            "packaging": packaging,
            "configuration": config_style,
            "build_tool": build_tool,
            "language": "Java",
            "build_wrapper": _jvm_build_wrapper(build_tool),
        }
        researched_spring = _get_researched_version(researched_knowledge, "spring-framework")
        if researched_spring:
            result["framework_version"] = researched_spring
        researched_java = _get_researched_version(researched_knowledge, "java", prefer_lts=True)
        if researched_java:
            result["java_version"] = researched_java
        return result

    @classmethod
    def _clarify_nextjs(
        cls,
        task_description: str,
        prompt_ask_fn: Optional[Callable[..., str]],
        interactive: bool,
        researched_knowledge: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        desc_lower = task_description.lower()
        language = _resolve_js_language(
            desc_lower,
            prompt_ask_fn,
            interactive,
            prompt_header="\n[bold cyan]Next.js Language[/bold cyan]",
        )

        if "pages" in desc_lower:
            router = "Pages Router"
        elif "app router" in desc_lower or "app" in desc_lower:
            router = "App Router"
        else:
            router = _ask_choice(
                prompt_ask_fn,
                interactive,
                prompt="[bold cyan]Next.js Routing[/bold cyan] (1: App Router, 2: Pages Router)",
                choices=["1", "2", "App Router", "Pages Router"],
                default_choice="App Router",
                default_value="App Router",
                answer_map={"2": "Pages Router", "pages router": "Pages Router"},
            )

        result: Dict[str, str] = {
            "framework": "Next.js",
            "language": language,
            "router": router,
            "package_manager": _detect_js_package_manager(desc_lower),
        }
        next_ver = _get_researched_version(researched_knowledge, "nextjs")
        if next_ver:
            result["framework_version"] = next_ver
        node_ver = _get_researched_version(researched_knowledge, "nodejs", prefer_lts=True)
        if node_ver:
            result["node_version"] = node_ver
        return result

    @classmethod
    def _clarify_react(
        cls,
        task_description: str,
        prompt_ask_fn: Optional[Callable[..., str]],
        interactive: bool,
        researched_knowledge: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        desc_lower = task_description.lower()

        if "vite" in desc_lower:
            bundler = "Vite"
        elif "create-react-app" in desc_lower or "cra" in desc_lower.split():
            bundler = "Create React App (CRA)"
        else:
            bundler = _ask_choice(
                prompt_ask_fn,
                interactive,
                prompt="\n[bold cyan]React Tooling / Bundler[/bold cyan] (1: Vite [Recommended], 2: Create React App [Legacy])",
                choices=["1", "2", "Vite", "CRA", "Create React App"],
                default_choice="Vite",
                default_value="Vite",
                answer_map={
                    "2": "Create React App (CRA)",
                    "cra": "Create React App (CRA)",
                    "create react app": "Create React App (CRA)",
                },
            )

        language = _resolve_js_language(
            desc_lower,
            prompt_ask_fn,
            interactive,
            prompt_header="[bold cyan]React Language[/bold cyan]",
        )

        result: Dict[str, str] = {
            "framework": "React",
            "bundler": bundler,
            "language": language,
            "package_manager": _detect_js_package_manager(desc_lower),
        }
        react_ver = _get_researched_version(researched_knowledge, "react")
        if react_ver:
            result["framework_version"] = react_ver
        vite_ver = _get_researched_version(researched_knowledge, "vite")
        if vite_ver and bundler == "Vite":
            result["bundler_version"] = vite_ver
        return result

    @classmethod
    def _clarify_fastapi(
        cls,
        task_description: str,
        prompt_ask_fn: Optional[Callable[..., str]],
        interactive: bool,
        researched_knowledge: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        desc_lower = task_description.lower()
        words = desc_lower.split()
        if "poetry" in desc_lower:
            pm = "poetry"
        elif "pip" in words:
            pm = "pip"
        elif "uv" in words:
            pm = "uv"
        else:
            pm = _ask_choice(
                prompt_ask_fn,
                interactive,
                prompt="\n[bold cyan]Python Package Manager[/bold cyan] (1: uv [Recommended], 2: Poetry, 3: pip)",
                choices=["1", "2", "3", "uv", "Poetry", "pip"],
                default_choice="uv",
                default_value="uv",
                answer_map={"2": "poetry", "poetry": "poetry", "3": "pip", "pip": "pip"},
            )

        result: Dict[str, str] = {
            "framework": "FastAPI",
            "language": "Python",
            "package_manager": pm,
            "build_tool": "pyproject.toml",
            "test_framework": "pytest",
        }
        fastapi_ver = _get_researched_version(researched_knowledge, "fastapi")
        if fastapi_ver:
            result["framework_version"] = fastapi_ver
        return result
