"""Researcher Agent for authoritative web research and workspace tech-stack analysis.

Any pipeline agent can consult ``ResearcherAgent`` directly point-to-point via
``BaseAgent.consult_researcher(...)`` without routing through the Orchestrator.
Web lookups are restricted strictly to official and authoritative domains.
"""

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Tuple

from maca import maca_config as config
from maca.agents.base import BaseAgent
from maca.permissions import ensure_website_permission
from maca.research_trace import A2AResearchTrace, record_research_trace

# Strict allowlist of official vendor documentation and primary package registries.
AUTHORITATIVE_DOMAINS: FrozenSet[str] = frozenset(
    {
        # Python ecosystem
        "docs.python.org",
        "peps.python.org",
        "pypi.org",
        "packaging.python.org",
        "fastapi.tiangolo.com",
        "docs.djangoproject.com",
        "flask.palletsprojects.com",
        "docs.pydantic.dev",
        "docs.pytest.org",
        # Java / JVM ecosystem
        "spring.io",
        "docs.spring.io",
        "start.spring.io",
        "docs.oracle.com",
        "openjdk.org",
        "gradle.org",
        "docs.gradle.org",
        "maven.apache.org",
        "search.maven.org",
        "kotlinlang.org",
        # JavaScript / TypeScript / Web
        "nodejs.org",
        "react.dev",
        "nextjs.org",
        "typescriptlang.org",
        "developer.mozilla.org",
        "registry.npmjs.org",
        "vitejs.dev",
        "angular.dev",
        "vuejs.org",
        # Go / Rust
        "go.dev",
        "pkg.go.dev",
        "doc.rust-lang.org",
        "crates.io",
        # Cloud / Databases / Containers / Official GitHub repos
        "kubernetes.io",
        "docs.docker.com",
        "postgresql.org",
        "www.postgresql.org",
        "redis.io",
        "developer.hashicorp.com",
        "cloud.google.com",
        "docs.aws.amazon.com",
        "learn.microsoft.com",
        "github.com",
    }
)

# Technology keywords -> (registry lookup spec or None, official docs title & URL)
_TECH_CATALOG: Dict[str, Tuple[Optional[Tuple[str, str]], str, str]] = {
    "python": (None, "Python Official Documentation", "https://docs.python.org/3/"),
    "fastapi": (("pypi", "fastapi"), "FastAPI Official Docs", "https://fastapi.tiangolo.com/"),
    "django": (("pypi", "django"), "Django Official Docs", "https://docs.djangoproject.com/"),
    "flask": (("pypi", "flask"), "Flask Official Docs", "https://flask.palletsprojects.com/"),
    "pydantic": (("pypi", "pydantic"), "Pydantic Official Docs", "https://docs.pydantic.dev/"),
    "pytest": (("pypi", "pytest"), "pytest Official Docs", "https://docs.pytest.org/"),
    "react": (("npm", "react"), "React Official Docs", "https://react.dev/"),
    "next.js": (("npm", "next"), "Next.js Official Docs", "https://nextjs.org/docs"),
    "nextjs": (("npm", "next"), "Next.js Official Docs", "https://nextjs.org/docs"),
    "typescript": (
        ("npm", "typescript"),
        "TypeScript Official Docs",
        "https://www.typescriptlang.org/docs/",
    ),
    "node": (None, "Node.js Official Docs", "https://nodejs.org/en/docs"),
    "vite": (("npm", "vite"), "Vite Official Docs", "https://vitejs.dev/guide/"),
    "spring boot": (
        ("maven", "org.springframework.boot:spring-boot-starter-parent"),
        "Spring Boot Official Docs",
        "https://docs.spring.io/spring-boot/",
    ),
    "springboot": (
        ("maven", "org.springframework.boot:spring-boot-starter-parent"),
        "Spring Boot Official Docs",
        "https://docs.spring.io/spring-boot/",
    ),
    "java": (None, "OpenJDK & Oracle Java Docs", "https://docs.oracle.com/en/java/"),
    "gradle": (None, "Gradle Official Docs", "https://docs.gradle.org/"),
    "maven": (None, "Apache Maven Official Docs", "https://maven.apache.org/guides/"),
    "golang": (None, "Go Official Documentation", "https://go.dev/doc/"),
    "rust": (None, "Rust Official Documentation", "https://doc.rust-lang.org/"),
    "docker": (None, "Docker Official Docs", "https://docs.docker.com/"),
    "kubernetes": (None, "Kubernetes Official Docs", "https://kubernetes.io/docs/"),
    "postgres": (None, "PostgreSQL Official Docs", "https://www.postgresql.org/docs/"),
    "redis": (None, "Redis Official Docs", "https://redis.io/docs/"),
}


def is_authoritative_url(url: str) -> bool:
    """Return True strictly when ``url`` is HTTPS and belongs to an allowlisted official domain."""
    if not isinstance(url, str) or not url.strip():
        return False
    try:
        parsed = urllib.parse.urlparse(url.strip())
    except ValueError:
        return False
    if parsed.scheme.lower() != "https":
        return False
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host or host in {"localhost", "127.0.0.1", "::1"}:
        return False
    if host in AUTHORITATIVE_DOMAINS:
        return True
    return any(host.endswith(f".{domain}") for domain in AUTHORITATIVE_DOMAINS)


def _safe_read_manifest(repo_root: Path, rel_name: str, max_bytes: int = 32768) -> Optional[str]:
    candidate = (repo_root / rel_name).resolve()
    try:
        if os.path.commonpath([str(repo_root), str(candidate)]) != str(repo_root):
            return None
    except ValueError:
        return None
    if not candidate.is_file():
        return None
    try:
        return candidate.read_text(encoding="utf-8", errors="replace")[:max_bytes]
    except OSError:
        return None


def detect_repo_tech_stack(repo_path: str) -> Dict[str, str]:
    """Inspect workspace manifests to detect existing languages, frameworks, and versions."""
    repo_root = Path(os.path.realpath(os.path.abspath(repo_path)))
    stack: Dict[str, str] = {}

    pyproject = _safe_read_manifest(repo_root, "pyproject.toml")
    if pyproject:
        stack["python_manifest"] = "pyproject.toml"
        py_ver = re.search(r'requires-python\s*=\s*["\']([^"\']+)["\']', pyproject)
        if py_ver:
            stack["python"] = py_ver.group(1).strip()

    req_txt = _safe_read_manifest(repo_root, "requirements.txt")
    if req_txt:
        pkgs = [
            line.strip()
            for line in req_txt.splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        if pkgs:
            stack["python_requirements"] = ", ".join(pkgs[:8])

    pkg_json = _safe_read_manifest(repo_root, "package.json")
    if pkg_json:
        try:
            data = json.loads(pkg_json)
            if isinstance(data, dict):
                engines = data.get("engines")
                if isinstance(engines, dict) and engines.get("node"):
                    stack["node"] = str(engines["node"])
                deps: Dict[str, Any] = {}
                if isinstance(data.get("dependencies"), dict):
                    deps.update(data["dependencies"])
                if isinstance(data.get("devDependencies"), dict):
                    deps.update(data["devDependencies"])
                for key in ("react", "next", "typescript", "vite", "vue", "@angular/core"):
                    if key in deps:
                        stack[key] = str(deps[key])
                if not stack.get("node") and deps:
                    stack["js_manifest"] = "package.json"
        except ValueError:
            stack["js_manifest"] = "package.json"

    pom_xml = _safe_read_manifest(repo_root, "pom.xml")
    if pom_xml:
        stack["java_build"] = "maven"
        java_ver = re.search(r"<java\.version>\s*([^<\s]+)\s*</java\.version>", pom_xml)
        if java_ver:
            stack["java"] = java_ver.group(1)
        sb_ver = re.search(
            r"spring-boot-starter-parent.*?<version>\s*([^<\s]+)\s*</version>",
            pom_xml,
            re.DOTALL,
        )
        if sb_ver:
            stack["spring_boot"] = sb_ver.group(1)

    for gradle_file in ("build.gradle.kts", "build.gradle"):
        gradle_text = _safe_read_manifest(repo_root, gradle_file)
        if gradle_text:
            stack["java_build"] = f"gradle ({gradle_file})"
            sb_match = re.search(
                r'org\.springframework\.boot["\']?\s*(?:version|\s)\s*["\']([^"\']+)["\']',
                gradle_text,
            )
            if sb_match:
                stack["spring_boot"] = sb_match.group(1)
            break

    go_mod = _safe_read_manifest(repo_root, "go.mod")
    if go_mod:
        go_ver = re.search(r"^go\s+([0-9.]+)", go_mod, re.MULTILINE)
        stack["go"] = go_ver.group(1) if go_ver else "detected"

    cargo_toml = _safe_read_manifest(repo_root, "Cargo.toml")
    if cargo_toml:
        edition = re.search(r'edition\s*=\s*["\']([^"\']+)["\']', cargo_toml)
        stack["rust"] = f"edition {edition.group(1)}" if edition else "detected"

    if not stack:
        stack["project_type"] = "greenfield"
    return stack


def _fetch_official_json(
    url: str,
    timeout: float,
    *,
    permissions_file: Optional[str] = None,
    prompt_fn: Optional[Callable[[str], str]] = None,
) -> Optional[Dict[str, Any]]:
    """Fetch JSON strictly from an authoritative, user-approved HTTPS URL."""
    if not is_authoritative_url(url):
        raise ValueError(f"Blocked non-authoritative URL: {url}")
    if not ensure_website_permission(
        url,
        permissions_file=permissions_file,
        prompt_fn=prompt_fn,
    ):
        return None
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "MACA-ResearcherAgent/1.0",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if getattr(resp, "status", 200) != 200:
                return None
            parsed = json.loads(resp.read().decode("utf-8", errors="replace"))
            return parsed if isinstance(parsed, dict) else None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None


def _lookup_registry_version(
    kind: str,
    package: str,
    timeout: float,
    *,
    permissions_file: Optional[str] = None,
    prompt_fn: Optional[Callable[[str], str]] = None,
) -> Optional[Tuple[str, str]]:
    """Query official package registries (PyPI, npm, Maven Central) for the latest stable version."""
    if kind == "pypi":
        url = f"https://pypi.org/pypi/{urllib.parse.quote(package)}/json"
        data = _fetch_official_json(
            url, timeout=timeout, permissions_file=permissions_file, prompt_fn=prompt_fn
        )
        info = data.get("info") if isinstance(data, dict) else None
        if isinstance(info, dict) and info.get("version"):
            return str(info["version"]), url
    elif kind == "npm":
        url = f"https://registry.npmjs.org/{urllib.parse.quote(package)}/latest"
        data = _fetch_official_json(
            url, timeout=timeout, permissions_file=permissions_file, prompt_fn=prompt_fn
        )
        if isinstance(data, dict) and data.get("version"):
            return str(data["version"]), url
    elif kind == "maven" and ":" in package:
        group_id, artifact_id = package.split(":", 1)
        q = urllib.parse.quote(f'g:"{group_id}" AND a:"{artifact_id}"')
        url = f"https://search.maven.org/solrsearch/select?q={q}&rows=1&wt=json"
        data = _fetch_official_json(
            url, timeout=timeout, permissions_file=permissions_file, prompt_fn=prompt_fn
        )
        docs = (
            data.get("response", {}).get("docs", [])
            if isinstance(data, dict) and isinstance(data.get("response"), dict)
            else []
        )
        if isinstance(docs, list) and docs and isinstance(docs[0], dict):
            latest = docs[0].get("latestVersion") or docs[0].get("v")
            if latest:
                return str(latest), url
    return None


def _identify_technologies(query: str, tech_stack: Dict[str, str]) -> List[str]:
    """Identify technology keys mentioned in ``query`` or ``tech_stack``."""
    haystack = (query + " " + " ".join(f"{k} {v}" for k, v in tech_stack.items())).lower()
    matched: List[str] = []
    for tech_key in _TECH_CATALOG:
        # Use word-boundary match so "go" or "node" doesn't over-trigger
        pattern = r"(?<![a-z0-9])" + re.escape(tech_key) + r"(?![a-z0-9])"
        if re.search(pattern, haystack):
            matched.append(tech_key)
    return matched


def search_authoritative_sources(
    query: str,
    tech_stack: Optional[Dict[str, str]] = None,
    *,
    web_enabled: Optional[bool] = None,
    timeout: Optional[float] = None,
    permissions_file: Optional[str] = None,
    prompt_fn: Optional[Callable[[str], str]] = None,
) -> List[Dict[str, str]]:
    """Gather official documentation links and (when enabled) latest official registry versions.

    Every returned URL is validated against ``is_authoritative_url``, and every live
    web fetch requires website approval via ``ensure_website_permission``.
    """
    use_web = (
        bool(web_enabled)
        if web_enabled is not None
        else (config.RESEARCHER_WEB_ENABLED and not config.MOCK_GEMMA_FALLBACK)
    )
    eff_timeout = (
        float(timeout) if timeout is not None else float(config.RESEARCHER_HTTP_TIMEOUT_SECONDS)
    )
    tech_keys = _identify_technologies(query, tech_stack or {})
    sources: List[Dict[str, str]] = []
    seen_urls: set = set()

    for key in tech_keys[:5]:
        registry_spec, doc_title, doc_url = _TECH_CATALOG[key]
        version_str = ""
        if use_web and registry_spec is not None:
            reg_kind, reg_pkg = registry_spec
            lookup = _lookup_registry_version(
                reg_kind,
                reg_pkg,
                timeout=eff_timeout,
                permissions_file=permissions_file,
                prompt_fn=prompt_fn,
            )
            if lookup is not None:
                version_str, reg_url = lookup
                if is_authoritative_url(reg_url) and reg_url not in seen_urls:
                    seen_urls.add(reg_url)
                    sources.append(
                        {
                            "title": f"{doc_title} ({reg_kind} registry)",
                            "url": reg_url,
                            "domain": urllib.parse.urlparse(reg_url).hostname or "",
                            "version": version_str,
                        }
                    )
        if is_authoritative_url(doc_url) and doc_url not in seen_urls:
            seen_urls.add(doc_url)
            entry: Dict[str, str] = {
                "title": doc_title,
                "url": doc_url,
                "domain": urllib.parse.urlparse(doc_url).hostname or "",
            }
            if version_str:
                entry["version"] = version_str
            sources.append(entry)

    return sources


class ResearcherAgent(BaseAgent):
    """Authoritative research agent consulted directly point-to-point by other agents."""

    def __init__(
        self,
        model_client: Any,
        repo_path: str = ".",
        allowed_directory: Optional[str] = None,
    ):
        super().__init__(
            "Researcher",
            model_client,
            repo_path=repo_path,
            allowed_directory=allowed_directory,
        )

    def _build_system_instruction(self, *args: Any, **kwargs: Any) -> str:
        return (
            "You are a Technical Researcher Agent in MACA. Other agents consult you directly "
            "point-to-point to verify technology versions, APIs, idioms, and best practices.\n\n"
            "STRICT RULES:\n"
            "1. Rely ONLY on official and authoritative sources (official docs, language specs, "
            "and primary registries such as PyPI, npm, Maven Central, crates.io, Go/Oracle/Spring/React docs).\n"
            "2. For greenfield projects, recommend current stable LTS versions and idiomatic layouts.\n"
            "3. For existing repositories, strictly respect the detected tech stack and versions.\n"
            "4. Be concise (5-8 bullet points max) and actionable so the calling agent can immediately apply your guidance."
        )

    def _build_prompt(
        self,
        query: str,
        caller_agent: str = "Agent",
        stage: str = "ad_hoc",
        tech_stack: Optional[Dict[str, str]] = None,
        sources: Optional[List[Dict[str, str]]] = None,
        context_summary: str = "",
    ) -> str:
        stack_str = (
            "\n".join(f"- {k}: {v}" for k, v in (tech_stack or {}).items())
            or "- greenfield (no existing manifests detected)"
        )
        sources_str = ""
        if sources:
            lines = []
            for src in sources:
                ver = f" [latest: {src['version']}]" if src.get("version") else ""
                lines.append(f"- {src.get('title', 'Official')}{ver}: {src.get('url', '')}")
            sources_str = "\n\nAuthoritative Sources & Registry Findings:\n" + "\n".join(lines)
        ctx_str = (
            f"\n\nCaller Context:\n{context_summary.strip()}" if context_summary.strip() else ""
        )
        return (
            f"Calling Agent: {caller_agent} (Stage: {stage})\n"
            f"Research Question / Task:\n{query}\n\n"
            f"Detected Repository Tech Stack:\n{stack_str}"
            f"{sources_str}"
            f"{ctx_str}\n\n"
            "Provide concise, authoritative recommendations (versions, APIs, idioms, pitfalls) "
            "citing only the official sources above."
        )

    def research(
        self,
        query: str,
        *,
        caller_agent: str = "Agent",
        stage: str = "ad_hoc",
        context_summary: str = "",
        task_name: Optional[str] = None,
        model_backend: str = "unknown",
        web_enabled: Optional[bool] = None,
    ) -> A2AResearchTrace:
        """Execute authoritative research, persist A2A trace, and return structured trace."""
        start = time.monotonic()
        tech_stack = detect_repo_tech_stack(self.repo_path)
        sources = search_authoritative_sources(
            query=query,
            tech_stack=tech_stack,
            web_enabled=web_enabled,
        )
        system_instruction = self._build_system_instruction()
        prompt = self._build_prompt(
            query=query,
            caller_agent=caller_agent,
            stage=stage,
            tech_stack=tech_stack,
            sources=sources,
            context_summary=context_summary,
        )
        feedback = self._generate(prompt, system_instruction)
        elapsed_ms = int((time.monotonic() - start) * 1000)

        trace = A2AResearchTrace.create(
            caller_agent=caller_agent,
            stage=stage,
            model_backend=model_backend,
            query=query,
            tech_stack=tech_stack,
            sources=sources,
            feedback=feedback,
            duration_ms=elapsed_ms,
        )
        record_research_trace(self.repo_path, task_name, trace)
        return trace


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
    query = args.get("query") or args.get("task_description") or context.get("task", "")
    allowed_dir = args.get("allowed_directory") or context.get("allowed_directory") or "."

    agent = ResearcherAgent(client, repo_path=repo_path, allowed_directory=allowed_dir)
    trace = agent.research(
        query=query,
        caller_agent=str(args.get("caller_agent", "Orchestrator")),
        stage=str(args.get("stage", "ad_hoc")),
        context_summary=str(args.get("context_summary", "")),
        task_name=task_name,
        model_backend="local" if agent.is_local_model() else "cloud",
    )
    json.dump(
        {
            "result": trace.feedback,
            "trace": trace.to_dict(),
            "agent": "researcher",
            "completed": True,
            "update": {
                "research_feedback": trace.feedback,
                "research_trace_id": trace.trace_id,
                "allowed_directory": allowed_dir,
            },
        },
        sys.stdout,
    )
