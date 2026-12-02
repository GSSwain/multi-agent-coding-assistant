"""Framework bootstrap clarification and requirements elicitation.

Derives recommended versions and defaults dynamically from researched global
knowledge (``~/.maca/knowledge/`` refreshed lazily via ``ResearcherAgent``) or
explicit user prompt specifications rather than hardcoding stale versions.
"""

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
    versions = researched_knowledge.get("versions")
    if isinstance(versions, dict):
        meta = versions.get(tech_key)
        if isinstance(meta, dict):
            if prefer_lts and meta.get("lts_version"):
                return str(meta["lts_version"]).strip()
            if meta.get("version"):
                return str(meta["version"]).strip()
    entries = researched_knowledge.get("entries")
    if isinstance(entries, dict):
        entry = entries.get(tech_key)
        if isinstance(entry, dict):
            if prefer_lts and entry.get("lts_version"):
                return str(entry["lts_version"]).strip()
            if entry.get("latest_version"):
                return str(entry["latest_version"]).strip()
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
        if isinstance(tech_def, dict):
            sup = tech_def.get("supported_versions")
            if isinstance(sup, list):
                return [str(v).strip() for v in sup if str(v).strip()]
    entries = researched_knowledge.get("entries")
    if isinstance(entries, dict):
        entry = entries.get(tech_key)
        if isinstance(entry, dict):
            rec = entry.get("recommended_defaults")
            if isinstance(rec, dict) and isinstance(rec.get("supported_versions"), list):
                return [str(v).strip() for v in rec["supported_versions"] if str(v).strip()]
    return []


class FrameworkBootstrapClarifier:
    """Detects greenfield framework bootstrap tasks and elicits ambiguous
    architectural parameters (build tool, runtime version, language, etc.)
    using researched knowledge instead of hardcoded versions.
    """

    @staticmethod
    def detect_framework(task_description: str) -> Optional[str]:
        """Detect if the task describes bootstrapping a known framework project."""
        desc_lower = task_description.lower()
        if any(
            kw in desc_lower
            for kw in ["spring boot", "springboot", "spring-boot", "spring microservice"]
        ):
            return "spring_boot"
        if any(
            kw in desc_lower
            for kw in [
                "spring framework",
                "spring mvc",
                "spring context",
                "spring xml",
                "spring bean",
            ]
        ) or ("spring" in desc_lower.split() and "boot" not in desc_lower):
            return "spring_framework"
        if any(kw in desc_lower for kw in ["nextjs", "next.js", "create-next-app"]):
            return "nextjs"
        if any(kw in desc_lower for kw in ["create-react-app", "react app", "react spa"]):
            return "react"
        if any(
            kw in desc_lower
            for kw in ["fastapi app", "fastapi service", "fastapi microservice", "fastapi project"]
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
        if not framework:
            return None

        if framework == "spring_boot":
            return cls._clarify_spring_boot(
                task_description, prompt_ask_fn, interactive, researched_knowledge
            )
        if framework == "spring_framework":
            return cls._clarify_spring_framework(
                task_description, prompt_ask_fn, interactive, researched_knowledge
            )
        if framework == "nextjs":
            return cls._clarify_nextjs(
                task_description, prompt_ask_fn, interactive, researched_knowledge
            )
        if framework == "react":
            return cls._clarify_react(
                task_description, prompt_ask_fn, interactive, researched_knowledge
            )
        if framework == "fastapi":
            return cls._clarify_fastapi(
                task_description, prompt_ask_fn, interactive, researched_knowledge
            )
        return None

    @classmethod
    def _clarify_spring_boot(
        cls,
        task_description: str,
        prompt_ask_fn: Optional[Callable[..., str]],
        interactive: bool,
        researched_knowledge: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        desc_lower = task_description.lower()

        # 1. Build tool
        if "gradle" in desc_lower:
            build_tool = "Gradle (Kotlin DSL)"
        elif "maven" in desc_lower or "pom.xml" in desc_lower:
            build_tool = "Maven"
        elif interactive and prompt_ask_fn:
            try:
                ans = prompt_ask_fn(
                    "\n[bold cyan]Spring Boot Build Tool[/bold cyan] (1: Maven, 2: Gradle)",
                    choices=["1", "2", "Maven", "Gradle"],
                    default="Maven",
                )
                ans_str = str(ans or "").strip().lower()
                build_tool = "Gradle (Kotlin DSL)" if ans_str in ("2", "gradle") else "Maven"
            except Exception:
                build_tool = "Maven"
        else:
            build_tool = "Maven"

        # 2. Java version (extracted from prompt, researched knowledge, or "latest LTS")
        explicit_java = _extract_version_from_prompt(
            task_description,
            (
                r"\bjava\s+(\d+)\b",
                r"\bjdk\s*(\d+)\b",
            ),
        )
        researched_java = _get_researched_version(researched_knowledge, "java", prefer_lts=True)
        supported_java = _get_researched_supported_versions(researched_knowledge, "java")
        default_java = researched_java or (supported_java[0] if supported_java else "latest LTS")

        if explicit_java:
            java_version = explicit_java
        elif interactive and prompt_ask_fn:
            java_options = list(
                dict.fromkeys([default_java] + [v for v in supported_java if v != default_java])
            )[:3]
            formatted = ", ".join(f"{i + 1}: Java {opt}" for i, opt in enumerate(java_options))
            try:
                ans = prompt_ask_fn(
                    f"[bold cyan]Java Version[/bold cyan] ({formatted} — or enter custom version)",
                    choices=None,
                    default=default_java,
                )
                ans_str = str(ans or "").strip()
                if ans_str.isdigit() and 1 <= int(ans_str) <= len(java_options):
                    java_version = java_options[int(ans_str) - 1]
                elif ans_str:
                    cleaned_ans = re.sub(
                        r"^(?:java|jdk)\s*", "", ans_str, flags=re.IGNORECASE
                    ).strip()
                    java_version = cleaned_ans or default_java
                else:
                    java_version = default_java
            except Exception:
                java_version = default_java
        else:
            java_version = default_java

        # 3. Spring Boot version (extracted from prompt, researched knowledge, or "latest")
        explicit_boot = _extract_version_from_prompt(
            task_description,
            (r"\bspring[\s-]*boot\s+v?(\d+\.\d+(?:\.\d+|\.x)?)\b",),
        )
        researched_boot = _get_researched_version(researched_knowledge, "spring-boot")
        supported_boot = _get_researched_supported_versions(researched_knowledge, "spring-boot")
        default_boot = researched_boot or (supported_boot[0] if supported_boot else "latest")

        if explicit_boot:
            spring_boot_version = explicit_boot
        elif interactive and prompt_ask_fn:
            boot_options = list(
                dict.fromkeys([default_boot] + [v for v in supported_boot if v != default_boot])
            )[:3]
            formatted = ", ".join(f"{i + 1}: {opt}" for i, opt in enumerate(boot_options))
            try:
                ans = prompt_ask_fn(
                    f"[bold cyan]Spring Boot Version[/bold cyan] ({formatted} — or enter custom version)",
                    choices=None,
                    default=default_boot,
                )
                ans_str = str(ans or "").strip()
                if ans_str.isdigit() and 1 <= int(ans_str) <= len(boot_options):
                    spring_boot_version = boot_options[int(ans_str) - 1]
                elif ans_str:
                    spring_boot_version = ans_str.lstrip("vV").strip() or default_boot
                else:
                    spring_boot_version = default_boot
            except Exception:
                spring_boot_version = default_boot
        else:
            spring_boot_version = default_boot

        # 4. Language
        if "kotlin" in desc_lower:
            language = "Kotlin"
        elif "java" in desc_lower:
            language = "Java"
        elif interactive and prompt_ask_fn:
            try:
                ans = prompt_ask_fn(
                    "[bold cyan]Language[/bold cyan] (1: Java, 2: Kotlin)",
                    choices=["1", "2", "Java", "Kotlin"],
                    default="Java",
                )
                ans_str = str(ans or "").strip().lower()
                language = "Kotlin" if ans_str in ("2", "kotlin") else "Java"
            except Exception:
                language = "Java"
        else:
            language = "Java"

        result: Dict[str, str] = {
            "framework": "Spring Boot",
            "build_tool": build_tool,
            "java_version": java_version,
            "spring_boot_version": spring_boot_version,
            "language": language,
            "build_wrapper": "gradlew / gradlew.bat"
            if "gradle" in build_tool.lower()
            else "mvnw / mvnw.cmd",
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
            for kw in ["classic", "spring framework", "spring-framework", "spring mvc", "xml"]
        )
        if interactive and prompt_ask_fn and not has_explicit_classic:
            try:
                ans = prompt_ask_fn(
                    "\n[bold cyan]Spring Flavor[/bold cyan] (1: Spring Boot [Embedded Server, Starters], 2: Classic Spring Framework [WAR / IoC / MVC])",
                    choices=[
                        "1",
                        "2",
                        "Spring Boot",
                        "Classic Spring Framework",
                        "Spring Framework",
                    ],
                    default="Spring Boot",
                )
                ans_str = str(ans or "").strip().lower()
                if ans_str in ("1", "spring boot", "boot"):
                    return cls._clarify_spring_boot(
                        task_description, prompt_ask_fn, interactive, researched_knowledge
                    )
            except Exception:
                pass

        # 1. Packaging: WAR vs JAR
        if "war" in desc_lower.split():
            packaging = "WAR (Servlet Container deployment)"
        elif "jar" in desc_lower.split():
            packaging = "JAR (Standalone Spring Context)"
        elif interactive and prompt_ask_fn:
            try:
                ans = prompt_ask_fn(
                    "[bold cyan]Packaging[/bold cyan] (1: WAR [Tomcat/Jetty deployment], 2: JAR [Standalone IoC])",
                    choices=["1", "2", "WAR", "JAR"],
                    default="WAR",
                )
                ans_str = str(ans or "").strip().lower()
                packaging = (
                    "JAR (Standalone Spring Context)"
                    if ans_str in ("2", "jar")
                    else "WAR (Servlet Container deployment)"
                )
            except Exception:
                packaging = "WAR (Servlet Container deployment)"
        else:
            packaging = "WAR (Servlet Container deployment)"

        # 2. Configuration Style: Java @Configuration vs XML
        if "xml" in desc_lower:
            config_style = "XML (applicationContext.xml)"
        elif "java" in desc_lower or "@configuration" in desc_lower:
            config_style = "Java Config (@Configuration)"
        elif interactive and prompt_ask_fn:
            try:
                ans = prompt_ask_fn(
                    "[bold cyan]Configuration Style[/bold cyan] (1: Java Config [@Configuration], 2: XML [applicationContext.xml])",
                    choices=["1", "2", "Java Config", "XML"],
                    default="Java Config",
                )
                ans_str = str(ans or "").strip().lower()
                config_style = (
                    "XML (applicationContext.xml)"
                    if ans_str in ("2", "xml")
                    else "Java Config (@Configuration)"
                )
            except Exception:
                config_style = "Java Config (@Configuration)"
        else:
            config_style = "Java Config (@Configuration)"

        # 3. Build Tool: Maven vs Gradle
        if "gradle" in desc_lower:
            build_tool = "Gradle"
        elif "maven" in desc_lower or "pom.xml" in desc_lower:
            build_tool = "Maven"
        elif interactive and prompt_ask_fn:
            try:
                ans = prompt_ask_fn(
                    "[bold cyan]Build Tool[/bold cyan] (1: Maven, 2: Gradle)",
                    choices=["1", "2", "Maven", "Gradle"],
                    default="Maven",
                )
                ans_str = str(ans or "").strip().lower()
                build_tool = "Gradle" if ans_str in ("2", "gradle") else "Maven"
            except Exception:
                build_tool = "Maven"
        else:
            build_tool = "Maven"

        result: Dict[str, str] = {
            "framework": "Spring Framework (Classic)",
            "packaging": packaging,
            "configuration": config_style,
            "build_tool": build_tool,
            "language": "Java",
            "build_wrapper": "gradlew / gradlew.bat"
            if "gradle" in build_tool.lower()
            else "mvnw / mvnw.cmd",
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

        tokens = desc_lower.split()
        if "javascript" in desc_lower or "js" in tokens:
            language = "JavaScript"
        elif "typescript" in desc_lower or "ts" in tokens:
            language = "TypeScript"
        elif interactive and prompt_ask_fn:
            try:
                ans = prompt_ask_fn(
                    "\n[bold cyan]Next.js Language[/bold cyan] (1: TypeScript, 2: JavaScript)",
                    choices=["1", "2", "TypeScript", "JavaScript"],
                    default="TypeScript",
                )
                ans_str = str(ans or "").strip().lower()
                language = "JavaScript" if ans_str in ("2", "javascript") else "TypeScript"
            except Exception:
                language = "TypeScript"
        else:
            language = "TypeScript"

        if "pages" in desc_lower:
            router = "Pages Router"
        elif "app router" in desc_lower or "app" in desc_lower:
            router = "App Router"
        elif interactive and prompt_ask_fn:
            try:
                ans = prompt_ask_fn(
                    "[bold cyan]Next.js Routing[/bold cyan] (1: App Router, 2: Pages Router)",
                    choices=["1", "2", "App Router", "Pages Router"],
                    default="App Router",
                )
                ans_str = str(ans or "").strip().lower()
                router = "Pages Router" if ans_str in ("2", "pages router") else "App Router"
            except Exception:
                router = "App Router"
        else:
            router = "App Router"

        result: Dict[str, str] = {
            "framework": "Next.js",
            "language": language,
            "router": router,
            "package_manager": "pnpm"
            if "pnpm" in desc_lower
            else "yarn"
            if "yarn" in desc_lower
            else "npm",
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
        elif interactive and prompt_ask_fn:
            try:
                ans = prompt_ask_fn(
                    "\n[bold cyan]React Tooling / Bundler[/bold cyan] (1: Vite [Recommended], 2: Create React App [Legacy])",
                    choices=["1", "2", "Vite", "CRA", "Create React App"],
                    default="Vite",
                )
                ans_str = str(ans or "").strip().lower()
                bundler = (
                    "Create React App (CRA)"
                    if ans_str in ("2", "cra", "create react app")
                    else "Vite"
                )
            except Exception:
                bundler = "Vite"
        else:
            bundler = "Vite"

        tokens = desc_lower.split()
        if "javascript" in desc_lower or "js" in tokens:
            language = "JavaScript"
        elif "typescript" in desc_lower or "ts" in tokens:
            language = "TypeScript"
        elif interactive and prompt_ask_fn:
            try:
                ans = prompt_ask_fn(
                    "[bold cyan]React Language[/bold cyan] (1: TypeScript, 2: JavaScript)",
                    choices=["1", "2", "TypeScript", "JavaScript"],
                    default="TypeScript",
                )
                ans_str = str(ans or "").strip().lower()
                language = "JavaScript" if ans_str in ("2", "javascript") else "TypeScript"
            except Exception:
                language = "TypeScript"
        else:
            language = "TypeScript"

        result: Dict[str, str] = {
            "framework": "React",
            "bundler": bundler,
            "language": language,
            "package_manager": "pnpm"
            if "pnpm" in desc_lower
            else "yarn"
            if "yarn" in desc_lower
            else "npm",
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
        if "poetry" in desc_lower:
            pm = "poetry"
        elif "pip" in desc_lower.split():
            pm = "pip"
        elif "uv" in desc_lower.split():
            pm = "uv"
        elif interactive and prompt_ask_fn:
            try:
                ans = prompt_ask_fn(
                    "\n[bold cyan]Python Package Manager[/bold cyan] (1: uv [Recommended], 2: Poetry, 3: pip)",
                    choices=["1", "2", "3", "uv", "Poetry", "pip"],
                    default="uv",
                )
                ans_str = str(ans or "").strip().lower()
                pm = (
                    "poetry"
                    if ans_str in ("2", "poetry")
                    else "pip"
                    if ans_str in ("3", "pip")
                    else "uv"
                )
            except Exception:
                pm = "uv"
        else:
            pm = "uv"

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
