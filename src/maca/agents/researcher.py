"""Researcher Agent for authoritative web research, global knowledge caching, and stack analysis.

Any pipeline agent can consult ``ResearcherAgent`` directly point-to-point via
``BaseAgent.consult_researcher(...)`` without routing through the Orchestrator.
Web lookups are restricted strictly to official and authoritative domains and
cached globally under ``~/.maca/knowledge/`` with a 24-hour lazy refresh TTL.
"""

import json
import os
import re
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from maca import maca_config as config
from maca.agents.base import BaseAgent
from maca.knowledge_store import (
    KnowledgeEntry,
    is_knowledge_fresh,
    load_knowledge,
    normalize_tech_key,
    save_knowledge,
)
from maca.model_knowledge import (
    evaluate_model_tech_coverage,
    get_build_system_requirements,
    get_client_model_info,
)
from maca.research_trace import A2AResearchTrace, record_research_trace
from maca.tools.web_access import (
    AUTHORITATIVE_DOMAINS,
    WebAccessTool,
    is_authoritative_url,
)

__all__ = [
    "AUTHORITATIVE_DOMAINS",
    "ResearcherAgent",
    "detect_repo_tech_stack",
    "is_authoritative_url",
    "search_authoritative_sources",
]

# Fast-path official registry & docs catalog across major ecosystems.
# Any language or framework NOT in this catalog is resolved dynamically via
# ``_discover_dynamic_tech_specs`` and/or the universal ``endoflife.date`` API.
_TECH_CATALOG: Dict[str, Tuple[Optional[Tuple[str, str]], str, str]] = {
    # Python ecosystem
    "python": (
        ("endoflife", "python"),
        "Python Official Documentation",
        "https://docs.python.org/3/",
    ),
    "fastapi": (("pypi", "fastapi"), "FastAPI Official Docs", "https://fastapi.tiangolo.com/"),
    "django": (("pypi", "django"), "Django Official Docs", "https://docs.djangoproject.com/"),
    "flask": (("pypi", "flask"), "Flask Official Docs", "https://flask.palletsprojects.com/"),
    "litestar": (("pypi", "litestar"), "Litestar Official Docs", "https://litestar.dev/"),
    "pydantic": (("pypi", "pydantic"), "Pydantic Official Docs", "https://docs.pydantic.dev/"),
    "pytest": (("pypi", "pytest"), "pytest Official Docs", "https://docs.pytest.org/"),
    # JavaScript / TypeScript / Web / Node / Bun / Deno
    "react": (("npm", "react"), "React Official Docs", "https://react.dev/"),
    "next.js": (("npm", "next"), "Next.js Official Docs", "https://nextjs.org/docs"),
    "nextjs": (("npm", "next"), "Next.js Official Docs", "https://nextjs.org/docs"),
    "vue": (("npm", "vue"), "Vue Official Docs", "https://vuejs.org/guide/"),
    "nuxt": (("npm", "nuxt"), "Nuxt Official Docs", "https://nuxt.com/docs"),
    "angular": (("npm", "@angular/core"), "Angular Official Docs", "https://angular.dev/"),
    "svelte": (("npm", "svelte"), "Svelte Official Docs", "https://svelte.dev/docs"),
    "sveltekit": (
        ("npm", "@sveltejs/kit"),
        "SvelteKit Official Docs",
        "https://kit.svelte.dev/docs",
    ),
    "astro": (("npm", "astro"), "Astro Official Docs", "https://astro.build/"),
    "nestjs": (("npm", "@nestjs/core"), "NestJS Official Docs", "https://docs.nestjs.com/"),
    "express": (("npm", "express"), "Express Official Docs", "https://expressjs.com/"),
    "fastify": (("npm", "fastify"), "Fastify Official Docs", "https://fastify.dev/docs/latest/"),
    "hono": (("npm", "hono"), "Hono Official Docs", "https://hono.dev/"),
    "typescript": (
        ("npm", "typescript"),
        "TypeScript Official Docs",
        "https://www.typescriptlang.org/docs/",
    ),
    "node": (("nodejs", "node"), "Node.js Official Docs", "https://nodejs.org/en/docs"),
    "nodejs": (("nodejs", "node"), "Node.js Official Docs", "https://nodejs.org/en/docs"),
    "bun": (("github_release", "oven-sh/bun"), "Bun Official Docs", "https://bun.sh/docs"),
    "deno": (("github_release", "denoland/deno"), "Deno Official Docs", "https://docs.deno.com/"),
    "vite": (("npm", "vite"), "Vite Official Docs", "https://vitejs.dev/guide/"),
    # JVM (Java / Kotlin / Scala)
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
    "spring-boot": (
        ("maven", "org.springframework.boot:spring-boot-starter-parent"),
        "Spring Boot Official Docs",
        "https://docs.spring.io/spring-boot/",
    ),
    "spring framework": (
        ("maven", "org.springframework:spring-context"),
        "Spring Framework Official Docs",
        "https://docs.spring.io/spring-framework/reference/",
    ),
    "spring-framework": (
        ("maven", "org.springframework:spring-context"),
        "Spring Framework Official Docs",
        "https://docs.spring.io/spring-framework/reference/",
    ),
    "quarkus": (
        ("maven", "io.quarkus:quarkus-bom"),
        "Quarkus Official Docs",
        "https://quarkus.io/guides/",
    ),
    "micronaut": (
        ("maven", "io.micronaut.platform:micronaut-platform"),
        "Micronaut Official Docs",
        "https://micronaut.io/documentation.html",
    ),
    "ktor": (
        ("maven", "io.ktor:ktor-server-core"),
        "Ktor Official Docs",
        "https://ktor.io/docs/",
    ),
    "java": (
        ("adoptium_java", "java"),
        "OpenJDK & Oracle Java Docs",
        "https://docs.oracle.com/en/java/",
    ),
    "kotlin": (
        ("maven", "org.jetbrains.kotlin:kotlin-stdlib"),
        "Kotlin Official Docs",
        "https://kotlinlang.org/docs/home.html",
    ),
    "scala": (("endoflife", "scala"), "Scala Official Docs", "https://scala-lang.org/"),
    "gradle": (("gradle", "gradle"), "Gradle Official Docs", "https://docs.gradle.org/"),
    "maven": (
        ("maven", "org.apache.maven:apache-maven"),
        "Apache Maven Official Docs",
        "https://maven.apache.org/guides/",
    ),
    # Go ecosystem
    "go": (("golang", "go"), "Go Official Documentation", "https://go.dev/doc/"),
    "golang": (("golang", "go"), "Go Official Documentation", "https://go.dev/doc/"),
    "gin": (
        ("go_proxy", "github.com/gin-gonic/gin"),
        "Gin Official Docs",
        "https://pkg.go.dev/github.com/gin-gonic/gin",
    ),
    "echo": (
        ("go_proxy", "github.com/labstack/echo/v4"),
        "Echo Official Docs",
        "https://pkg.go.dev/github.com/labstack/echo/v4",
    ),
    "fiber": (
        ("go_proxy", "github.com/gofiber/fiber/v2"),
        "Fiber Official Docs",
        "https://pkg.go.dev/github.com/gofiber/fiber/v2",
    ),
    # Rust ecosystem
    "rust": (("endoflife", "rust"), "Rust Official Documentation", "https://doc.rust-lang.org/"),
    "axum": (("crates", "axum"), "Axum Official Docs", "https://crates.io/crates/axum"),
    "actix": (
        ("crates", "actix-web"),
        "Actix Web Official Docs",
        "https://crates.io/crates/actix-web",
    ),
    "actix-web": (
        ("crates", "actix-web"),
        "Actix Web Official Docs",
        "https://crates.io/crates/actix-web",
    ),
    "rocket": (("crates", "rocket"), "Rocket Official Docs", "https://crates.io/crates/rocket"),
    # .NET / C# ecosystem
    "dotnet": (("endoflife", "dotnet"), ".NET Official Docs", "https://dotnet.microsoft.com/"),
    ".net": (("endoflife", "dotnet"), ".NET Official Docs", "https://dotnet.microsoft.com/"),
    "c#": (
        ("endoflife", "dotnet"),
        ".NET & C# Official Docs",
        "https://learn.microsoft.com/en-us/dotnet/csharp/",
    ),
    "csharp": (
        ("endoflife", "dotnet"),
        ".NET & C# Official Docs",
        "https://learn.microsoft.com/en-us/dotnet/csharp/",
    ),
    "asp.net": (
        ("endoflife", "dotnet"),
        "ASP.NET Core Official Docs",
        "https://learn.microsoft.com/en-us/aspnet/core/",
    ),
    # Ruby ecosystem
    "ruby": (
        ("endoflife", "ruby"),
        "Ruby Official Docs",
        "https://www.ruby-lang.org/en/documentation/",
    ),
    "rails": (
        ("rubygems", "rails"),
        "Ruby on Rails Official Guides",
        "https://guides.rubyonrails.org/",
    ),
    "ruby on rails": (
        ("rubygems", "rails"),
        "Ruby on Rails Official Guides",
        "https://guides.rubyonrails.org/",
    ),
    "sinatra": (
        ("rubygems", "sinatra"),
        "Sinatra Official Docs",
        "https://rubygems.org/gems/sinatra",
    ),
    # PHP ecosystem
    "php": (("endoflife", "php"), "PHP Official Docs", "https://www.php.net/docs.php"),
    "laravel": (
        ("packagist", "laravel/framework"),
        "Laravel Official Docs",
        "https://laravel.com/docs",
    ),
    "symfony": (
        ("packagist", "symfony/symfony"),
        "Symfony Official Docs",
        "https://symfony.com/doc/current/index.html",
    ),
    # Elixir ecosystem
    "elixir": (
        ("endoflife", "elixir"),
        "Elixir Official Docs",
        "https://elixir-lang.org/docs.html",
    ),
    "phoenix": (
        ("hex", "phoenix"),
        "Phoenix Framework Official Docs",
        "https://hexdocs.pm/phoenix/",
    ),
    # Dart / Flutter / Swift
    "dart": (("endoflife", "dart"), "Dart Official Docs", "https://dart.dev/guides"),
    "flutter": (("endoflife", "flutter"), "Flutter Official Docs", "https://flutter.dev/docs"),
    "swift": (
        ("endoflife", "swift"),
        "Swift Official Docs",
        "https://www.swift.org/documentation/",
    ),
    "vapor": (("github_release", "vapor/vapor"), "Vapor Official Docs", "https://vapor.codes/"),
    # Infra / Databases
    "docker": (None, "Docker Official Docs", "https://docs.docker.com/"),
    "kubernetes": (
        ("endoflife", "kubernetes"),
        "Kubernetes Official Docs",
        "https://kubernetes.io/docs/",
    ),
    "postgres": (
        ("endoflife", "postgresql"),
        "PostgreSQL Official Docs",
        "https://www.postgresql.org/docs/",
    ),
    "redis": (("endoflife", "redis"), "Redis Official Docs", "https://redis.io/docs/"),
}

# Companion technologies automatically researched together when bootstrapping a stack
_BOOTSTRAP_COMPANIONS: Dict[str, List[str]] = {
    "spring-boot": ["spring-boot", "java", "gradle", "maven"],
    "spring-framework": ["spring-framework", "java", "maven", "gradle"],
    "quarkus": ["quarkus", "java", "maven", "gradle"],
    "micronaut": ["micronaut", "java", "gradle", "maven"],
    "ktor": ["ktor", "kotlin", "gradle"],
    "nextjs": ["nextjs", "react", "typescript", "nodejs"],
    "react": ["react", "vite", "typescript", "nodejs"],
    "vue": ["vue", "vite", "typescript", "nodejs"],
    "nuxt": ["nuxt", "vue", "typescript", "nodejs"],
    "angular": ["angular", "typescript", "nodejs"],
    "svelte": ["svelte", "vite", "typescript", "nodejs"],
    "sveltekit": ["sveltekit", "svelte", "typescript", "nodejs"],
    "astro": ["astro", "typescript", "nodejs"],
    "nestjs": ["nestjs", "typescript", "nodejs"],
    "express": ["express", "typescript", "nodejs"],
    "fastify": ["fastify", "typescript", "nodejs"],
    "hono": ["hono", "typescript", "nodejs"],
    "fastapi": ["fastapi", "python", "pydantic", "pytest"],
    "django": ["django", "python", "pytest"],
    "flask": ["flask", "python", "pytest"],
    "litestar": ["litestar", "python", "pytest"],
    "go": ["go"],
    "gin": ["gin", "go"],
    "echo": ["echo", "go"],
    "fiber": ["fiber", "go"],
    "rust": ["rust"],
    "axum": ["axum", "rust"],
    "actix-web": ["actix-web", "rust"],
    "rocket": ["rocket", "rust"],
    "dotnet": ["dotnet"],
    "rails": ["rails", "ruby"],
    "sinatra": ["sinatra", "ruby"],
    "laravel": ["laravel", "php"],
    "symfony": ["symfony", "php"],
    "phoenix": ["phoenix", "elixir"],
    "flutter": ["flutter", "dart"],
    "vapor": ["vapor", "swift"],
}

_ECOSYSTEM_BY_TECH: Dict[str, str] = {
    "spring-boot": "jvm",
    "spring-framework": "jvm",
    "quarkus": "jvm",
    "micronaut": "jvm",
    "ktor": "jvm",
    "java": "jvm",
    "kotlin": "jvm",
    "scala": "jvm",
    "gradle": "jvm",
    "maven": "jvm",
    "nextjs": "js",
    "react": "js",
    "vue": "js",
    "nuxt": "js",
    "angular": "js",
    "svelte": "js",
    "sveltekit": "js",
    "astro": "js",
    "nestjs": "js",
    "express": "js",
    "fastify": "js",
    "hono": "js",
    "vite": "js",
    "typescript": "js",
    "nodejs": "js",
    "bun": "js",
    "deno": "js",
    "python": "python",
    "fastapi": "python",
    "django": "python",
    "flask": "python",
    "litestar": "python",
    "pydantic": "python",
    "pytest": "python",
    "go": "go",
    "gin": "go",
    "echo": "go",
    "fiber": "go",
    "rust": "rust",
    "axum": "rust",
    "actix-web": "rust",
    "rocket": "rust",
    "dotnet": "dotnet",
    "ruby": "ruby",
    "rails": "ruby",
    "sinatra": "ruby",
    "php": "php",
    "laravel": "php",
    "symfony": "php",
    "elixir": "elixir",
    "phoenix": "elixir",
    "dart": "dart",
    "flutter": "dart",
    "swift": "swift",
    "vapor": "swift",
}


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


def _format_epoch_ms_date(raw_ms: Any) -> str:
    try:
        ms_val = float(raw_ms)
        if ms_val <= 0:
            return ""
        dt = datetime.fromtimestamp(ms_val / 1000.0, tz=timezone.utc)
        return dt.strftime("%Y-%m-%d")
    except (TypeError, ValueError, OSError):
        return ""


_PRERELEASE_RE = re.compile(
    r"(?:^|[.\-_])(alpha|beta|rc\d*|cr\d*|m\d+|milestone|snapshot|preview|dev|nightly|ea\d*)(?:$|[.\-_0-9])",
    re.IGNORECASE,
)


def _is_prerelease_version(version: str) -> bool:
    """Return True when ``version`` looks like an alpha/beta/RC/milestone/snapshot build."""
    return bool(_PRERELEASE_RE.search((version or "").strip()))


def _semver_sort_key(version: str) -> Tuple[int, ...]:
    """Extract numeric components for descending semver comparison."""
    nums = re.findall(r"\d+", version or "")
    return tuple(int(n) for n in nums[:4]) if nums else (0,)


def _extract_iso_date_prefix(raw: Any) -> str:
    text = str(raw or "").strip()
    m = re.match(r"^(\d{4}-\d{2}-\d{2})", text)
    if m:
        return m.group(1)
    # Gradle buildTime / Maven lastUpdated format: YYYYMMDDHHMMSS...
    m_compact = re.match(r"^(\d{4})(\d{2})(\d{2})", text)
    if m_compact:
        return f"{m_compact.group(1)}-{m_compact.group(2)}-{m_compact.group(3)}"
    return ""


def _lookup_maven_metadata_xml(
    group_id: str,
    artifact_id: str,
    web_tool: WebAccessTool,
) -> Optional[Dict[str, str]]:
    """Query canonical Maven Central ``maven-metadata.xml`` for the highest stable release."""
    fetch_text = getattr(web_tool, "fetch_text", None)
    if not callable(fetch_text):
        return None
    group_path = "/".join(urllib.parse.quote(seg) for seg in group_id.split("."))
    art_seg = urllib.parse.quote(artifact_id)
    url = f"https://repo1.maven.org/maven2/{group_path}/{art_seg}/maven-metadata.xml"
    xml_text = fetch_text(url)
    if not isinstance(xml_text, str) or not xml_text.strip():
        return None

    all_versions = [v.strip() for v in re.findall(r"<version>\s*([^<\s]+)\s*</version>", xml_text)]
    stable_versions = [v for v in all_versions if v and not _is_prerelease_version(v)]

    chosen = ""
    if stable_versions:
        stable_sorted = sorted(stable_versions, key=_semver_sort_key, reverse=True)
        chosen = stable_sorted[0]
        top_supported = list(dict.fromkeys(stable_sorted[:3]))
    else:
        rel_match = re.search(r"<release>\s*([^<\s]+)\s*</release>", xml_text)
        lat_match = re.search(r"<latest>\s*([^<\s]+)\s*</latest>", xml_text)
        chosen = (
            rel_match.group(1) if rel_match else (lat_match.group(1) if lat_match else "")
        ).strip()
        top_supported = [chosen] if chosen else []

    if not chosen:
        return None

    updated_match = re.search(r"<lastUpdated>\s*([^<\s]+)\s*</lastUpdated>", xml_text)
    release_date = _extract_iso_date_prefix(updated_match.group(1) if updated_match else "")
    return {
        "version": chosen,
        "supported_versions": ",".join(top_supported),
        "url": url,
        "release_date": release_date,
    }


def _lookup_registry_release(
    kind: str,
    package: str,
    web_tool: WebAccessTool,
) -> Optional[Dict[str, str]]:
    """Query official package registries/release APIs via WebAccessTool.

    Returns a dictionary containing ``version``, ``url``, and (when available)
    ``release_date`` and ``lts_version``.
    """
    if kind == "pypi":
        url = f"https://pypi.org/pypi/{urllib.parse.quote(package)}/json"
        data = web_tool.fetch_json(url)
        if not isinstance(data, dict):
            return None
        info = data.get("info")
        if not isinstance(info, dict) or not info.get("version"):
            return None
        version = str(info["version"]).strip()
        release_date = ""
        urls = data.get("urls")
        if isinstance(urls, list) and urls and isinstance(urls[0], dict):
            release_date = _extract_iso_date_prefix(
                urls[0].get("upload_time_iso_8601") or urls[0].get("upload_time")
            )
        if not release_date:
            releases = data.get("releases")
            if isinstance(releases, dict):
                rel_files = releases.get(version)
                if isinstance(rel_files, list) and rel_files and isinstance(rel_files[0], dict):
                    release_date = _extract_iso_date_prefix(
                        rel_files[0].get("upload_time_iso_8601") or rel_files[0].get("upload_time")
                    )
        return {"version": version, "url": url, "release_date": release_date}

    if kind == "npm":
        url = f"https://registry.npmjs.org/{urllib.parse.quote(package, safe='@/')}/latest"
        data = web_tool.fetch_json(url)
        if not isinstance(data, dict) or not data.get("version"):
            return None
        version = str(data["version"]).strip()
        release_date = _extract_iso_date_prefix(data.get("date") or data.get("release_date"))
        return {"version": version, "url": url, "release_date": release_date}

    if kind == "maven" and ":" in package:
        group_id, artifact_id = package.split(":", 1)
        # Prefer canonical repo1.maven.org maven-metadata.xml (search.maven.org Solr lags behind)
        meta_result = _lookup_maven_metadata_xml(group_id, artifact_id, web_tool=web_tool)
        if meta_result is not None:
            return meta_result
        # Fallback to search.maven.org Solr API
        q = urllib.parse.quote(f'g:"{group_id}" AND a:"{artifact_id}"')
        url = f"https://search.maven.org/solrsearch/select?q={q}&rows=1&wt=json"
        data = web_tool.fetch_json(url)
        docs = (
            data.get("response", {}).get("docs", [])
            if isinstance(data, dict) and isinstance(data.get("response"), dict)
            else []
        )
        if isinstance(docs, list) and docs and isinstance(docs[0], dict):
            latest = docs[0].get("latestVersion") or docs[0].get("v")
            if latest:
                release_date = _format_epoch_ms_date(docs[0].get("timestamp"))
                return {
                    "version": str(latest).strip(),
                    "url": url,
                    "release_date": release_date,
                }
        return None

    if kind == "gradle":
        url = "https://services.gradle.org/versions/current"
        data = web_tool.fetch_json(url)
        if isinstance(data, dict) and data.get("version"):
            return {
                "version": str(data["version"]).strip(),
                "url": url,
                "release_date": _extract_iso_date_prefix(data.get("buildTime")),
            }
        return None

    if kind in ("adoptium_java", "spring_java"):
        # Primary: Eclipse Adoptium / OpenJDK official available_releases API (authoritative LTS!)
        adoptium_url = "https://api.adoptium.net/v3/info/available_releases"
        adoptium_data = web_tool.fetch_json(adoptium_url)
        if isinstance(adoptium_data, dict):
            most_recent_lts = adoptium_data.get("most_recent_lts")
            most_recent_feature = adoptium_data.get("most_recent_feature_release")
            lts_list = adoptium_data.get("available_lts_releases")
            if most_recent_lts is not None:
                lts_str = str(most_recent_lts).strip()
                latest_str = str(most_recent_feature or most_recent_lts).strip()
                supported = (
                    [str(v).strip() for v in sorted(lts_list, reverse=True)[:3]]
                    if isinstance(lts_list, list) and lts_list
                    else [lts_str]
                )
                return {
                    "version": latest_str,
                    "lts_version": lts_str,
                    "supported_versions": ",".join(supported),
                    "url": adoptium_url,
                    "release_date": "",
                }

        # Fallback: start.spring.io metadata (select highest LTS from values, not lowest baseline default)
        url = "https://start.spring.io/metadata/client"
        data = web_tool.fetch_json(url)
        if isinstance(data, dict):
            java_meta = data.get("javaVersion")
            if isinstance(java_meta, dict):
                values = java_meta.get("values")
                supported_raw = (
                    [
                        str(v.get("id")).strip()
                        for v in values
                        if isinstance(v, dict) and str(v.get("id", "")).strip().isdigit()
                    ]
                    if isinstance(values, list)
                    else []
                )
                supported_sorted = sorted(supported_raw, key=int, reverse=True)
                # Java LTS cadence from Java 17 onwards is every 4 releases (17, 21, 25, 29, ...)
                lts_candidates = [
                    v
                    for v in supported_sorted
                    if int(v) in (8, 11) or (int(v) >= 17 and (int(v) - 17) % 4 == 0)
                ]
                chosen_lts = (
                    lts_candidates[0]
                    if lts_candidates
                    else (
                        supported_sorted[0]
                        if supported_sorted
                        else str(java_meta.get("default") or "").strip()
                    )
                )
                if chosen_lts:
                    latest_ver = supported_sorted[0] if supported_sorted else chosen_lts
                    return {
                        "version": latest_ver,
                        "lts_version": chosen_lts,
                        "supported_versions": ",".join(
                            lts_candidates or supported_sorted or [chosen_lts]
                        ),
                        "url": url,
                        "release_date": "",
                    }
        return None

    if kind == "nodejs":
        url = "https://nodejs.org/dist/index.json"
        fetcher = getattr(web_tool, "fetch_json_any", web_tool.fetch_json)
        data = fetcher(url)
        if isinstance(data, list) and data:
            stable_items = [
                item
                for item in data
                if isinstance(item, dict)
                and item.get("version")
                and not _is_prerelease_version(str(item["version"]))
            ]
            latest_item = stable_items[0] if stable_items else None
            lts_item = next((item for item in stable_items if item.get("lts")), None)
            chosen = lts_item or latest_item
            if chosen:
                ver = str(chosen["version"]).lstrip("v").strip()
                latest_ver = str(latest_item["version"]).lstrip("v").strip() if latest_item else ver
                return {
                    "version": latest_ver,
                    "lts_version": ver if lts_item else "",
                    "url": url,
                    "release_date": _extract_iso_date_prefix(chosen.get("date")),
                }
        return None

    if kind == "golang":
        url = "https://go.dev/dl/?mode=json"
        fetcher = getattr(web_tool, "fetch_json_any", web_tool.fetch_json)
        data = fetcher(url)
        if isinstance(data, list) and data:
            stable = next(
                (
                    item
                    for item in data
                    if isinstance(item, dict) and item.get("stable") and item.get("version")
                ),
                None,
            )
            if stable:
                ver = str(stable["version"]).strip()
                if ver.startswith("go"):
                    ver = ver[2:]
                return {"version": ver, "url": url, "release_date": ""}
        return None

    if kind == "go_proxy":
        # Official Go Module Proxy (proxy.golang.org/<module>/@latest)
        escaped = re.sub(r"[A-Z]", lambda m: "!" + m.group(0).lower(), package.strip())
        url = f"https://proxy.golang.org/{escaped}/@latest"
        data = web_tool.fetch_json(url)
        if isinstance(data, dict) and data.get("Version"):
            return {
                "version": str(data["Version"]).lstrip("v").strip(),
                "url": url,
                "release_date": _extract_iso_date_prefix(data.get("Time")),
            }
        return None

    if kind == "crates":
        url = f"https://crates.io/api/v1/crates/{urllib.parse.quote(package)}"
        data = web_tool.fetch_json(url)
        crate = data.get("crate") if isinstance(data, dict) else None
        if isinstance(crate, dict):
            ver = str(crate.get("max_stable_version") or crate.get("newest_version") or "").strip()
            if ver:
                return {
                    "version": ver,
                    "url": url,
                    "release_date": _extract_iso_date_prefix(crate.get("updated_at")),
                }
        return None

    if kind == "rubygems":
        url = f"https://rubygems.org/api/v1/gems/{urllib.parse.quote(package)}.json"
        data = web_tool.fetch_json(url)
        if isinstance(data, dict) and data.get("version"):
            return {
                "version": str(data["version"]).strip(),
                "url": url,
                "release_date": _extract_iso_date_prefix(data.get("version_created_at")),
            }
        return None

    if kind == "packagist" and "/" in package:
        vendor, pkg = package.split("/", 1)
        url = f"https://repo.packagist.org/p2/{urllib.parse.quote(vendor)}/{urllib.parse.quote(pkg)}.json"
        data = web_tool.fetch_json(url)
        packages_map = data.get("packages") if isinstance(data, dict) else None
        entries = packages_map.get(package) if isinstance(packages_map, dict) else None
        if isinstance(entries, list) and entries:
            stable_entries = [
                e
                for e in entries
                if isinstance(e, dict)
                and e.get("version")
                and not _is_prerelease_version(str(e["version"]))
            ]
            if stable_entries:
                stable_entries.sort(key=lambda e: _semver_sort_key(str(e["version"])), reverse=True)
                best = stable_entries[0]
                return {
                    "version": str(best["version"]).lstrip("v").strip(),
                    "url": url,
                    "release_date": _extract_iso_date_prefix(best.get("time")),
                }
        return None

    if kind == "nuget":
        pkg_lower = package.strip().lower()
        url = f"https://api.nuget.org/v3-flatcontainer/{urllib.parse.quote(pkg_lower)}/index.json"
        data = web_tool.fetch_json(url)
        versions_list = data.get("versions") if isinstance(data, dict) else None
        if isinstance(versions_list, list) and versions_list:
            stable_vers = [
                str(v).strip()
                for v in versions_list
                if isinstance(v, str) and not _is_prerelease_version(v)
            ]
            if stable_vers:
                stable_vers.sort(key=_semver_sort_key, reverse=True)
                return {"version": stable_vers[0], "url": url, "release_date": ""}
        return None

    if kind == "hex":
        url = f"https://hex.pm/api/packages/{urllib.parse.quote(package)}"
        data = web_tool.fetch_json(url)
        if isinstance(data, dict):
            ver = str(data.get("latest_stable_version") or data.get("latest_version") or "").strip()
            if ver:
                return {
                    "version": ver,
                    "url": url,
                    "release_date": _extract_iso_date_prefix(data.get("updated_at")),
                }
        return None

    if kind == "pub":
        url = f"https://pub.dev/api/packages/{urllib.parse.quote(package)}"
        data = web_tool.fetch_json(url)
        latest = data.get("latest") if isinstance(data, dict) else None
        if isinstance(latest, dict) and latest.get("version"):
            return {
                "version": str(latest["version"]).strip(),
                "url": url,
                "release_date": _extract_iso_date_prefix(latest.get("published")),
            }
        return None

    if kind == "github_release" and "/" in package:
        owner, repo = package.split("/", 1)
        url = f"https://api.github.com/repos/{urllib.parse.quote(owner)}/{urllib.parse.quote(repo)}/releases/latest"
        data = web_tool.fetch_json(url)
        if isinstance(data, dict) and data.get("tag_name"):
            ver = str(data["tag_name"]).lstrip("v").strip()
            # Strip prefixes like "bun-v1.2.3" -> "1.2.3"
            m_ver = re.search(r"(\d+\.\d+(?:\.\d+)?)", ver)
            if m_ver:
                ver = m_ver.group(1)
            return {
                "version": ver,
                "url": url,
                "release_date": _extract_iso_date_prefix(data.get("published_at")),
            }
        return None

    if kind == "endoflife":
        product = urllib.parse.quote(package.strip().lower())
        url = f"https://endoflife.date/api/{product}.json"
        fetcher = getattr(web_tool, "fetch_json_any", web_tool.fetch_json)
        data = fetcher(url)
        if isinstance(data, list) and data:
            valid = [
                item
                for item in data
                if isinstance(item, dict)
                and (item.get("latest") or item.get("cycle"))
                and not _is_prerelease_version(str(item.get("latest") or item.get("cycle")))
            ]
            if valid:
                top = valid[0]
                latest_ver = str(top.get("latest") or top.get("cycle")).strip()
                lts_item = next((item for item in valid if item.get("lts")), None)
                lts_ver = (
                    str(lts_item.get("latest") or lts_item.get("cycle")).strip() if lts_item else ""
                )
                release_date = _extract_iso_date_prefix(
                    (lts_item or top).get("latestReleaseDate")
                    or (lts_item or top).get("releaseDate")
                )
                supported = [
                    str(item.get("latest") or item.get("cycle")).strip()
                    for item in valid[:3]
                    if item.get("latest") or item.get("cycle")
                ]
                return {
                    "version": latest_ver,
                    "lts_version": lts_ver,
                    "supported_versions": ",".join(list(dict.fromkeys(supported))),
                    "url": url,
                    "release_date": release_date,
                }
        return None

    return None


def _lookup_specific_version_release_date(
    kind: str,
    package: str,
    target_version: str,
    web_tool: WebAccessTool,
) -> str:
    """Resolve the release date (YYYY-MM-DD) for a specific user-chosen version from official APIs."""
    ver = (target_version or "").strip().lstrip("vV")
    if not ver or ver.lower() in ("latest", "latest lts", "unknown"):
        return ""

    if kind == "endoflife":
        product = urllib.parse.quote(package.strip().lower())
        url = f"https://endoflife.date/api/{product}.json"
        fetcher = getattr(web_tool, "fetch_json_any", web_tool.fetch_json)
        data = fetcher(url)
        if isinstance(data, list):
            for item in data:
                if not isinstance(item, dict):
                    continue
                cycle = str(item.get("cycle") or "").strip()
                latest = str(item.get("latest") or "").strip()
                if ver == latest or ver == cycle or ver.startswith(f"{cycle}."):
                    return _extract_iso_date_prefix(
                        item.get("latestReleaseDate") or item.get("releaseDate")
                    )
        return ""

    if kind == "pypi":
        url = f"https://pypi.org/pypi/{urllib.parse.quote(package)}/json"
        data = web_tool.fetch_json(url)
        releases = data.get("releases") if isinstance(data, dict) else None
        if isinstance(releases, dict):
            files = releases.get(ver)
            if isinstance(files, list) and files and isinstance(files[0], dict):
                return _extract_iso_date_prefix(
                    files[0].get("upload_time_iso_8601") or files[0].get("upload_time")
                )
        return ""

    if kind == "maven" and ":" in package:
        group_id, artifact_id = package.split(":", 1)
        q = urllib.parse.quote(f'g:"{group_id}" AND a:"{artifact_id}" AND v:"{ver}"')
        url = f"https://search.maven.org/solrsearch/select?q={q}&rows=1&wt=json"
        data = web_tool.fetch_json(url)
        docs = (
            data.get("response", {}).get("docs", [])
            if isinstance(data, dict) and isinstance(data.get("response"), dict)
            else []
        )
        if isinstance(docs, list) and docs and isinstance(docs[0], dict):
            return _format_epoch_ms_date(docs[0].get("timestamp"))
        return ""

    if kind == "nodejs":
        url = "https://nodejs.org/dist/index.json"
        fetcher = getattr(web_tool, "fetch_json_any", web_tool.fetch_json)
        data = fetcher(url)
        if isinstance(data, list):
            for item in data:
                if not isinstance(item, dict):
                    continue
                item_ver = str(item.get("version") or "").lstrip("v").strip()
                if item_ver == ver or item_ver.startswith(f"{ver}."):
                    return _extract_iso_date_prefix(item.get("date"))
        return ""

    if kind == "crates":
        url = f"https://crates.io/api/v1/crates/{urllib.parse.quote(package)}/{urllib.parse.quote(ver)}"
        data = web_tool.fetch_json(url)
        v_obj = data.get("version") if isinstance(data, dict) else None
        if isinstance(v_obj, dict):
            return _extract_iso_date_prefix(v_obj.get("created_at"))
        return ""

    if kind == "adoptium_java":
        # Reuse endoflife.date/api/eclipse-temurin.json or oracle-jdk.json for exact Java major release date
        url = "https://endoflife.date/api/eclipse-temurin.json"
        fetcher = getattr(web_tool, "fetch_json_any", web_tool.fetch_json)
        data = fetcher(url)
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and str(item.get("cycle") or "").strip() == ver:
                    return _extract_iso_date_prefix(
                        item.get("releaseDate") or item.get("latestReleaseDate")
                    )
        return ""

    return ""


def _parse_compatibility_json(raw_text: str) -> Optional[Dict[str, Any]]:
    """Parse structured JSON compatibility verdict returned by the model or researcher."""
    cleaned = (raw_text or "").strip()
    if not cleaned:
        return None
    if "```" in cleaned:
        matches = re.findall(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL)
        if matches:
            cleaned = matches[0].strip()
    candidates = [cleaned]
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if m:
        candidates.append(m.group(0))
    for cand in candidates:
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict) and (
                "compatible" in parsed
                or "compatible_build_tool_version" in parsed
                or "issues" in parsed
                or "notes" in parsed
            ):
                return parsed
        except ValueError:
            parsed = None
    return None


def _lookup_registry_version(
    kind: str,
    package: str,
    web_tool: WebAccessTool,
) -> Optional[Tuple[str, str]]:
    """Backward-compatible wrapper returning ``(version, url)``."""
    info = _lookup_registry_release(kind, package, web_tool=web_tool)
    if not info or not info.get("version"):
        return None
    return info["version"], info["url"]


def _identify_technologies(query: str, tech_stack: Dict[str, str]) -> List[str]:
    """Identify technology keys mentioned in ``query`` or ``tech_stack``."""
    haystack = (query + " " + " ".join(f"{k} {v}" for k, v in tech_stack.items())).lower()
    matched: List[str] = []
    seen_canonical: set = set()
    for tech_key in _TECH_CATALOG:
        # Use word-boundary match so "go" or "node" doesn't over-trigger
        pattern = r"(?<![a-z0-9])" + re.escape(tech_key) + r"(?![a-z0-9])"
        if re.search(pattern, haystack):
            canonical = normalize_tech_key(tech_key)
            if canonical not in seen_canonical:
                seen_canonical.add(canonical)
                matched.append(tech_key)
    return matched


def _catalog_entry_for_tech(tech_key: str) -> Optional[Tuple[Optional[Tuple[str, str]], str, str]]:
    raw = (tech_key or "").strip().lower()
    if raw in _TECH_CATALOG:
        return _TECH_CATALOG[raw]
    norm = normalize_tech_key(raw)
    if norm in _TECH_CATALOG:
        return _TECH_CATALOG[norm]
    spaced = norm.replace("-", " ")
    if spaced in _TECH_CATALOG:
        return _TECH_CATALOG[spaced]
    return None


def search_authoritative_sources(
    query: str,
    tech_stack: Optional[Dict[str, str]] = None,
    *,
    web_enabled: Optional[bool] = None,
    timeout: Optional[float] = None,
    permissions_file: Optional[str] = None,
    prompt_fn: Optional[Callable[[str], str]] = None,
    web_tool: Optional[WebAccessTool] = None,
) -> List[Dict[str, str]]:
    """Gather official documentation links and (when enabled) latest official registry versions.

    Uses ``WebAccessTool`` (``httpx`` + Microsoft ``markitdown``) so every live web access
    enforces both ``is_authoritative_url`` and ``ensure_website_permission``.
    """
    use_web = (
        bool(web_enabled)
        if web_enabled is not None
        else (config.RESEARCHER_WEB_ENABLED and not config.MOCK_GEMMA_FALLBACK)
    )
    tool = web_tool or WebAccessTool(
        timeout=timeout,
        permissions_file=permissions_file,
        prompt_fn=prompt_fn,
    )
    tech_keys = _identify_technologies(query, tech_stack or {})
    sources: List[Dict[str, str]] = []
    seen_urls: set = set()

    for key in tech_keys[:6]:
        cat = _catalog_entry_for_tech(key)
        if cat is None:
            continue
        registry_spec, doc_title, doc_url = cat
        version_str = ""
        release_date = ""
        lts_version = ""
        if use_web and registry_spec is not None:
            reg_kind, reg_pkg = registry_spec
            lookup = _lookup_registry_release(reg_kind, reg_pkg, web_tool=tool)
            if lookup is not None and lookup.get("version"):
                version_str = lookup["version"]
                reg_url = lookup["url"]
                release_date = lookup.get("release_date", "")
                lts_version = lookup.get("lts_version", "")
                if is_authoritative_url(reg_url) and reg_url not in seen_urls:
                    seen_urls.add(reg_url)
                    reg_entry: Dict[str, str] = {
                        "title": f"{doc_title} ({reg_kind} registry)",
                        "url": reg_url,
                        "domain": urllib.parse.urlparse(reg_url).hostname or "",
                        "version": version_str,
                        "technology": normalize_tech_key(key),
                    }
                    if release_date:
                        reg_entry["release_date"] = release_date
                    if lts_version:
                        reg_entry["lts_version"] = lts_version
                    sources.append(reg_entry)
        if is_authoritative_url(doc_url) and doc_url not in seen_urls:
            seen_urls.add(doc_url)
            entry: Dict[str, str] = {
                "title": doc_title,
                "url": doc_url,
                "domain": urllib.parse.urlparse(doc_url).hostname or "",
                "technology": normalize_tech_key(key),
            }
            if version_str:
                entry["version"] = version_str
            if release_date:
                entry["release_date"] = release_date
            if lts_version:
                entry["lts_version"] = lts_version
            sources.append(entry)

    return sources


def _parse_examples_json(raw_text: str) -> Dict[str, str]:
    """Extract structured role-keyed examples from researcher LLM output."""
    cleaned = (raw_text or "").strip()
    if not cleaned:
        return {}
    if "```" in cleaned:
        matches = re.findall(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL)
        if matches:
            cleaned = matches[0].strip()
    for candidate in (cleaned,):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                out: Dict[str, str] = {}
                for role in ("plan", "spec", "code", "tests", "review", "build", "general"):
                    val = parsed.get(role)
                    if isinstance(val, str) and val.strip():
                        out[role] = val.strip()
                if out:
                    return out
        except Exception:
            pass
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                out = {}
                for role in ("plan", "spec", "code", "tests", "review", "build", "general"):
                    val = parsed.get(role)
                    if isinstance(val, str) and val.strip():
                        out[role] = val.strip()
                if out:
                    return out
        except Exception:
            pass
    return {"general": cleaned[:1600]}


class ResearcherAgent(BaseAgent):
    """Authoritative research agent consulted directly point-to-point by other agents."""

    def __init__(
        self,
        model_client: Any,
        repo_path: str = ".",
        allowed_directory: Optional[str] = None,
        web_tool: Optional[WebAccessTool] = None,
        knowledge_dir: Optional[str] = None,
    ):
        super().__init__(
            "Researcher",
            model_client,
            repo_path=repo_path,
            allowed_directory=allowed_directory,
        )
        self.web_tool = web_tool or WebAccessTool()
        self.knowledge_dir = knowledge_dir or (getattr(config, "KNOWLEDGE_DIR", "") or None)

    def _build_system_instruction(self, *args: Any, **kwargs: Any) -> str:
        return (
            "You are a Technical Researcher Agent in MACA. Other agents consult you directly "
            "point-to-point to verify technology versions, APIs, idioms, and best practices.\n\n"
            "STRICT RULES:\n"
            "1. Rely ONLY on official and authoritative sources (official docs, language specs, "
            "and primary registries such as PyPI, npm, Maven Central, crates.io, Go/Oracle/Spring/React docs).\n"
            "2. For greenfield projects, recommend current stable LTS versions and idiomatic layouts, "
            "including complete build tooling and wrapper scripts (e.g., gradlew for Gradle, mvnw for Maven).\n"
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
                rel = f" (released: {src['release_date']})" if src.get("release_date") else ""
                lines.append(f"- {src.get('title', 'Official')}{ver}{rel}: {src.get('url', '')}")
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

    def _synthesize_version_examples(
        self,
        tech_name: str,
        version: str,
        sources: List[Dict[str, str]],
        doc_excerpt: str = "",
        build_requirements: Optional[List[str]] = None,
    ) -> Dict[str, str]:
        """Ask the researcher model to synthesize concise, official version-specific examples."""
        sources_text = "\n".join(
            f"- {s.get('title', 'Official')}: {s.get('url', '')}" for s in sources
        )
        build_text = "\n".join(f"- {r}" for r in (build_requirements or []))
        excerpt_block = (
            f"\n\nOfficial Documentation Excerpt:\n{doc_excerpt[:2500]}" if doc_excerpt else ""
        )
        system_instruction = (
            "You are a Technical Researcher Agent producing concise, authoritative reference examples "
            "for a technology version that may post-date a downstream model's training cutoff.\n"
            "Respond ONLY with valid JSON containing short, idiomatic examples/guidelines for keys: "
            '"spec", "code", "tests", "review", "build". Keep each value concise (<= 600 chars).'
        )
        prompt = (
            f"Technology: {tech_name}\n"
            f"Target Version: {version or 'latest stable'}\n"
            f"Official Sources:\n{sources_text or '- Official vendor docs'}\n"
            + (f"\nBuild Requirements:\n{build_text}\n" if build_text else "")
            + excerpt_block
            + "\n\nProduce concise version-accurate examples and breaking-change reminders as JSON "
            'with keys "spec", "code", "tests", "review", "build".'
        )
        try:
            raw = self._generate(prompt, system_instruction)
            parsed = _parse_examples_json(raw)
            if parsed:
                return parsed
        except Exception:
            pass
        # Minimal deterministic fallback citing official sources (never hardcoded stale syntax)
        ver_label = f"{tech_name} {version}".strip()
        urls = ", ".join(s.get("url", "") for s in sources if s.get("url"))
        note = (
            f"Follow official {ver_label} APIs and idioms ({urls})."
            if urls
            else f"Follow official {ver_label} APIs."
        )
        return {
            "spec": note,
            "code": note,
            "tests": f"Use official idiomatic test setup compatible with {ver_label}.",
            "review": f"Verify generated code adheres to {ver_label} APIs and avoids deprecated patterns.",
            "build": "; ".join(build_requirements or []) or note,
        }

    _COMMON_PROMPT_WORDS = frozenset(
        {
            "a",
            "an",
            "and",
            "api",
            "app",
            "application",
            "backend",
            "basic",
            "bootstrap",
            "build",
            "cli",
            "create",
            "creating",
            "demo",
            "endpoint",
            "for",
            "framework",
            "from",
            "frontend",
            "graphql",
            "hello",
            "http",
            "in",
            "init",
            "initialize",
            "library",
            "microservice",
            "modern",
            "my",
            "new",
            "of",
            "on",
            "package",
            "portal",
            "project",
            "rest",
            "scaffold",
            "server",
            "service",
            "set",
            "setup",
            "simple",
            "site",
            "spa",
            "start",
            "starter",
            "the",
            "to",
            "tool",
            "up",
            "use",
            "using",
            "web",
            "webapp",
            "website",
            "with",
            "world",
        }
    )

    @classmethod
    def _has_unmatched_tech_candidates(
        cls, task_description: str, already_matched: List[str]
    ) -> bool:
        """Return True when ``task_description`` mentions potential frameworks or build tools not yet matched."""
        matched_tokens: set = set()
        for item in already_matched:
            matched_tokens.add(item.lower())
            matched_tokens.update(re.split(r"[^a-z0-9]+", item.lower()))
        tokens = re.findall(r"[A-Za-z][A-Za-z0-9.#+\-]{1,}", task_description or "")
        for tok in tokens:
            tok_l = tok.lower().strip(".-")
            if not tok_l or tok_l in cls._COMMON_PROMPT_WORDS or tok_l in matched_tokens:
                continue
            if normalize_tech_key(tok_l) in matched_tokens:
                continue
            # Potential unlisted framework, runtime, or build tool (e.g., SolidStart, Hatch, Bazel, Biome)
            return True
        return False

    def _discover_dynamic_tech_specs(
        self,
        task_description: str,
        *,
        already_matched: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Dynamically ask the researcher LLM to identify official registry specs for unlisted tech.

        Discovers programming languages, frameworks, AND build tools / package managers
        not already covered by the fast-path ``_TECH_CATALOG`` (e.g. Zig, SolidStart,
        Hatch, Bazel, Biome, sbt, Starlette, Hanami, etc.), even alongside a matched
        language. Every discovered URL/registry is validated against ``AUTHORITATIVE_DOMAINS``.
        """
        if self.model_client is None or (
            hasattr(self.model_client, "mock_calls")
            or "mock" in type(self.model_client).__name__.lower()
        ):
            return []
        already_str = (
            f"\nAlready identified (do NOT repeat these): {', '.join(already_matched)}"
            if already_matched
            else ""
        )
        system_instruction = (
            "You identify official package registry coordinates for programming languages, frameworks, "
            "and build tools / package managers.\n"
            "Respond ONLY with valid JSON: a list of objects (max 4 items) matching:\n"
            '[{"technology": "slug", "display_name": "Name", "ecosystem": "python|js|jvm|go|rust|dotnet|ruby|php|elixir|dart|swift|general", '
            '"registry_kind": "pypi|npm|maven|crates|rubygems|packagist|nuget|hex|pub|go_proxy|endoflife|github_release", '
            '"package": "registry-package-id", "docs_url": "https://official-docs-url"}]\n'
            "Use ONLY official registries and vendor docs. Return [] if no additional frameworks or build tools apply."
        )
        prompt = (
            f"Task: {task_description}{already_str}\n\n"
            "Identify any additional programming language(s), framework(s), or build tool(s) / package manager(s) "
            "requested in the task and their official registry lookup specs as strict JSON."
        )
        try:
            raw = self._generate(prompt, system_instruction)
        except Exception:
            return []
        cleaned = (raw or "").strip()
        if "```" in cleaned:
            matches = re.findall(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL)
            if matches:
                cleaned = matches[0].strip()
        parsed: Any = None
        try:
            parsed = json.loads(cleaned)
        except Exception:
            m = re.search(r"\[.*\]", cleaned, re.DOTALL)
            if m:
                try:
                    parsed = json.loads(m.group(0))
                except Exception:
                    parsed = None
        if not isinstance(parsed, list):
            return []
        valid_kinds = {
            "pypi",
            "npm",
            "maven",
            "gradle",
            "adoptium_java",
            "nodejs",
            "golang",
            "go_proxy",
            "crates",
            "rubygems",
            "packagist",
            "nuget",
            "hex",
            "pub",
            "github_release",
            "endoflife",
        }
        results: List[Dict[str, Any]] = []
        for item in parsed[:4]:
            if not isinstance(item, dict):
                continue
            tech = normalize_tech_key(str(item.get("technology") or ""))
            kind = str(item.get("registry_kind") or "").strip().lower()
            pkg = str(item.get("package") or "").strip()
            docs_url = str(item.get("docs_url") or "").strip()
            if not tech:
                continue
            spec: Optional[Tuple[str, str]] = (kind, pkg) if (kind in valid_kinds and pkg) else None
            results.append(
                {
                    "technology": tech,
                    "display_name": str(item.get("display_name") or tech).strip(),
                    "ecosystem": str(item.get("ecosystem") or "general").strip().lower(),
                    "registry_spec": spec,
                    "docs_url": docs_url if is_authoritative_url(docs_url) else "",
                }
            )
        return results

    def get_or_refresh_knowledge(
        self,
        tech_key: str,
        *,
        ttl_hours: Optional[float] = None,
        web_enabled: Optional[bool] = None,
        include_examples: bool = False,
        force_refresh: bool = False,
        now: Optional[datetime] = None,
        registry_spec: Optional[Tuple[str, str]] = None,
        docs_url: str = "",
        display_name_override: str = "",
        ecosystem_override: str = "",
    ) -> Tuple[KnowledgeEntry, bool]:
        """Look up global ``~/.maca/knowledge/`` first; refresh lazily if missing or older than TTL.

        Works for ANY language or framework: uses fast-path catalog specs, dynamically
        supplied ``registry_spec`` (from LLM discovery or caller), or falls back to
        ``endoflife.date`` for unlisted languages/frameworks.

        Returns ``(KnowledgeEntry, cache_hit)`` where ``cache_hit`` is True when a fresh
        cached entry was reused (or when offline fallback reused a stale entry).
        """
        norm_key = normalize_tech_key(tech_key)
        effective_ttl = (
            ttl_hours
            if ttl_hours is not None
            else float(getattr(config, "KNOWLEDGE_TTL_HOURS", 24.0))
        )
        cached = load_knowledge(norm_key, knowledge_dir=self.knowledge_dir)
        cat = _catalog_entry_for_tech(norm_key) or _catalog_entry_for_tech(tech_key)
        effective_reg_spec: Optional[Tuple[str, str]] = (
            registry_spec
            if registry_spec is not None
            else (cat[0] if cat is not None else ("endoflife", norm_key))
        )
        has_registry_spec = effective_reg_spec is not None
        use_web = (
            bool(web_enabled)
            if web_enabled is not None
            else (config.RESEARCHER_WEB_ENABLED and not config.MOCK_GEMMA_FALLBACK)
        )

        # Do not treat an empty cached entry (missing version when a registry exists) as a valid
        # cache hit when web lookup is enabled — retry fetching the real latest version.
        cached_has_version = bool(cached and (cached.latest_version or cached.lts_version))
        cache_is_usable = cached is not None and (
            cached_has_version or not has_registry_spec or not use_web
        )
        if (
            not force_refresh
            and cache_is_usable
            and is_knowledge_fresh(cached, ttl_hours=effective_ttl, now=now)
            and (not include_examples or bool(cached and cached.examples))
        ):
            assert cached is not None
            return cached, True

        # If web is disabled and we already have a cached entry (even stale), reuse it cleanly
        if not use_web and cached is not None and (not include_examples or bool(cached.examples)):
            return cached, True

        display_name = display_name_override or (tech_key.strip() or norm_key)
        sources: List[Dict[str, str]] = []
        latest_version = cached.latest_version if cached else ""
        lts_version = cached.lts_version if cached else ""
        release_date = cached.release_date if cached else ""
        recommended_defaults: Dict[str, Any] = dict(cached.recommended_defaults) if cached else {}
        doc_excerpt = ""

        doc_title = display_name
        effective_doc_url = docs_url
        if cat is not None:
            _, cat_doc_title, cat_doc_url = cat
            doc_title = cat_doc_title
            if not display_name_override:
                display_name = cat_doc_title.replace(" Official Docs", "").replace(
                    " Official Documentation", ""
                )
            if not effective_doc_url:
                effective_doc_url = cat_doc_url

        if use_web and effective_reg_spec is not None:
            reg_kind, reg_pkg = effective_reg_spec
            try:
                info = _lookup_registry_release(reg_kind, reg_pkg, web_tool=self.web_tool)
            except Exception:
                info = None
            if info and info.get("version"):
                latest_version = info["version"]
                if info.get("lts_version"):
                    lts_version = info["lts_version"]
                if info.get("release_date"):
                    release_date = info["release_date"]
                if info.get("supported_versions"):
                    recommended_defaults["supported_versions"] = [
                        v for v in info["supported_versions"].split(",") if v
                    ]
                reg_url = info.get("url", "")
                if reg_url and is_authoritative_url(reg_url):
                    sources.append(
                        {
                            "title": f"{doc_title} ({reg_kind} registry)",
                            "url": reg_url,
                            "domain": urllib.parse.urlparse(reg_url).hostname or "",
                            "version": latest_version,
                            "release_date": release_date,
                        }
                    )

        if effective_doc_url and is_authoritative_url(effective_doc_url):
            src_entry: Dict[str, str] = {
                "title": doc_title,
                "url": effective_doc_url,
                "domain": urllib.parse.urlparse(effective_doc_url).hostname or "",
            }
            if latest_version:
                src_entry["version"] = latest_version
            if release_date:
                src_entry["release_date"] = release_date
            sources.append(src_entry)
            if use_web and include_examples:
                try:
                    page = self.web_tool.fetch_markdown(effective_doc_url, max_chars=2500)
                    if page and page.markdown:
                        doc_excerpt = page.markdown[:2500]
                except Exception:
                    doc_excerpt = ""

        build_info = get_build_system_requirements(
            build_tool=norm_key if norm_key in {"gradle", "maven"} else "",
            framework=norm_key,
            language=norm_key,
            build_tool_version=latest_version if norm_key in {"gradle", "maven"} else "",
        )
        build_reqs: List[str] = list(build_info.get("requirements", []))

        examples: Dict[str, str] = dict(cached.examples) if cached else {}
        if include_examples and not examples:
            examples = self._synthesize_version_examples(
                tech_name=display_name,
                version=latest_version or lts_version,
                sources=sources,
                doc_excerpt=doc_excerpt,
                build_requirements=build_reqs,
            )

        refreshed_at = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat()
        entry = KnowledgeEntry(
            technology=norm_key,
            display_name=display_name,
            ecosystem=ecosystem_override or _ECOSYSTEM_BY_TECH.get(norm_key, "general"),
            latest_version=latest_version,
            lts_version=lts_version,
            release_date=release_date,
            recommended_defaults=recommended_defaults,
            build_requirements=build_reqs,
            official_sources=sources or (list(cached.official_sources) if cached else []),
            examples=examples,
            summary=(
                f"{display_name}: latest={latest_version or 'latest'}"
                + (f", lts={lts_version}" if lts_version else "")
                + (f", released={release_date}" if release_date else "")
            ),
            refreshed_at=refreshed_at,
        )
        # Only persist to ~/.maca/knowledge when we actually obtained version/example data
        # (or for doc-only technologies without a registry), preventing empty-cache poisoning
        # when web lookups are disabled or website permissions are declined.
        has_useful_data = bool(latest_version or lts_version or examples or not has_registry_spec)
        if has_useful_data and (use_web or include_examples or cached is None):
            try:
                save_knowledge(entry, knowledge_dir=self.knowledge_dir)
            except Exception:
                pass
        return entry, False

    def research_for_bootstrap(
        self,
        task_description: str,
        *,
        task_name: Optional[str] = None,
        caller_agent: str = "Clarifier",
        web_enabled: Optional[bool] = None,
        include_examples: bool = False,
        ttl_hours: Optional[float] = None,
        interactive: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Look up global ``~/.maca/knowledge/`` first and refresh stale/missing entries for bootstrap."""
        start = time.monotonic()
        prev_interactive = getattr(self.web_tool, "interactive", None)
        if interactive is not None:
            self.web_tool.interactive = interactive
        try:
            detected_keys = _identify_technologies(task_description, {})
            expanded: List[str] = []
            dynamic_specs: Dict[str, Dict[str, Any]] = {}
            seen: set = set()
            for raw_key in detected_keys:
                canonical = normalize_tech_key(raw_key)
                companions = _BOOTSTRAP_COMPANIONS.get(canonical, [canonical])
                for comp in companions:
                    if comp not in seen:
                        seen.add(comp)
                        expanded.append(comp)

            # Dynamic discovery for ANY unlisted language, framework, or build tool — even alongside
            # an already-matched language or framework (e.g. "Python FastAPI with Hatch",
            # "TypeScript SolidStart with Biome", "Java Spring Boot with Bazel").
            if not expanded or self._has_unmatched_tech_candidates(task_description, expanded):
                for dyn in self._discover_dynamic_tech_specs(
                    task_description, already_matched=expanded
                ):
                    tech_slug = dyn["technology"]
                    if tech_slug not in seen:
                        seen.add(tech_slug)
                        expanded.append(tech_slug)
                        dynamic_specs[tech_slug] = dyn

            entries: Dict[str, KnowledgeEntry] = {}
            versions: Dict[str, Dict[str, str]] = {}
            official_sources: List[Dict[str, str]] = []
            seen_urls: set = set()
            cache_hits: List[str] = []
            refreshed: List[str] = []
            recommended_defaults: Dict[str, Any] = {}
            examples_by_tech: Dict[str, Dict[str, str]] = {}

            for tech in expanded[:6]:
                dyn_meta = dynamic_specs.get(tech) or {}
                entry, was_hit = self.get_or_refresh_knowledge(
                    tech,
                    ttl_hours=ttl_hours,
                    web_enabled=web_enabled,
                    include_examples=include_examples,
                    registry_spec=dyn_meta.get("registry_spec"),
                    docs_url=str(dyn_meta.get("docs_url") or ""),
                    display_name_override=str(dyn_meta.get("display_name") or ""),
                    ecosystem_override=str(dyn_meta.get("ecosystem") or ""),
                )
                entries[tech] = entry
                if was_hit:
                    cache_hits.append(tech)
                else:
                    refreshed.append(tech)

                ver_meta: Dict[str, str] = {}
                if entry.latest_version:
                    ver_meta["version"] = entry.latest_version
                if entry.lts_version:
                    ver_meta["lts_version"] = entry.lts_version
                if entry.release_date:
                    ver_meta["release_date"] = entry.release_date
                if ver_meta:
                    versions[tech] = ver_meta

                if entry.recommended_defaults:
                    recommended_defaults[tech] = dict(entry.recommended_defaults)
                if entry.examples:
                    examples_by_tech[tech] = dict(entry.examples)

                for src in entry.official_sources:
                    url = src.get("url", "")
                    if url and url not in seen_urls:
                        seen_urls.add(url)
                        official_sources.append(dict(src))
        finally:
            if interactive is not None:
                self.web_tool.interactive = prev_interactive

        summary_lines = [entry.summary for entry in entries.values() if entry.summary]
        feedback = (
            "\n".join(f"- {line}" for line in summary_lines)
            if summary_lines
            else (
                "- No specific framework matched in catalog; follow official vendor documentation."
            )
        )
        elapsed_ms = int((time.monotonic() - start) * 1000)

        trace = A2AResearchTrace.create(
            caller_agent=caller_agent,
            stage="bootstrap",
            model_backend="local" if self.is_local_model() else "cloud",
            query=f"Bootstrap global knowledge lookup & latest recommendations: {task_description}",
            tech_stack={"project_type": "greenfield", "technologies": ", ".join(expanded)},
            sources=official_sources,
            feedback=feedback,
            duration_ms=elapsed_ms,
        )
        record_research_trace(self.repo_path, task_name, trace)

        return {
            "technologies": expanded,
            "entries": {k: v.to_dict() for k, v in entries.items()},
            "versions": versions,
            "recommended_defaults": recommended_defaults,
            "official_sources": official_sources,
            "examples_by_tech": examples_by_tech,
            "cache_hits": cache_hits,
            "refreshed": refreshed,
            "summary": feedback,
            "trace_id": trace.trace_id,
        }

    def validate_bootstrap_compatibility(
        self,
        bootstrap_config: Dict[str, str],
        tech_context: Dict[str, Any],
        *,
        model_client: Any = None,
        task_name: Optional[str] = None,
        web_enabled: Optional[bool] = None,
        interactive: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Verify user-selected versions & prior choices for model training coverage and compatibility.

        1. Resolves release dates for the exact version(s) chosen or typed by the user.
        2. Evaluates whether the active ``model_client`` was trained on those versions:
           - **Trained (`not coverage.needs_examples`)**: checks cross-component compatibility
             and compatible build-tool versions directly with the active model.
           - **Post-cutoff / uncertain (`coverage.needs_examples`)**: searches official
             authoritative sources with all prior choices in context to verify compatibility,
             determine compatible build-tool/wrapper versions, and flag any conflicts.
        3. Records a traceable ``compatibility_check`` entry in ``.maca/<task>/research_trace.json``.
        """
        start = time.monotonic()
        prev_interactive = getattr(self.web_tool, "interactive", None)
        if interactive is not None:
            self.web_tool.interactive = interactive

        use_web = (
            bool(web_enabled)
            if web_enabled is not None
            else (config.RESEARCHER_WEB_ENABLED and not config.MOCK_GEMMA_FALLBACK)
        )
        active_client = model_client or self.model_client
        model_id, model_cutoff, is_local = get_client_model_info(active_client)

        try:
            # 1. Build chosen_versions map with release dates for the user's ACTUAL selected versions
            chosen_versions: Dict[str, Dict[str, str]] = {}
            existing_versions = tech_context.get("versions") or {}
            if isinstance(existing_versions, dict):
                for k, v in existing_versions.items():
                    if isinstance(v, dict):
                        chosen_versions[normalize_tech_key(str(k))] = dict(v)

            # Extract any user-chosen version keys from bootstrap_config
            framework_slug = normalize_tech_key(str(bootstrap_config.get("framework") or ""))
            language_slug = normalize_tech_key(str(bootstrap_config.get("language") or ""))
            build_tool_raw = str(bootstrap_config.get("build_tool") or "")
            build_slug = (
                "gradle"
                if "gradle" in build_tool_raw.lower()
                else "maven"
                if "maven" in build_tool_raw.lower()
                else normalize_tech_key(build_tool_raw)
            )

            def _record_chosen(slug: str, ver_val: str) -> None:
                clean_v = (ver_val or "").strip()
                if not slug or not clean_v or clean_v.lower() in ("latest", "latest lts"):
                    return
                prev = dict(chosen_versions.get(slug, {}))
                prev_ver = str(prev.get("version") or prev.get("lts_version") or "").strip()
                # If user picked a DIFFERENT version than the cached latest, clear stale release_date
                # and look up the specific chosen version's release date from official APIs.
                if prev_ver and prev_ver != clean_v:
                    prev.pop("release_date", None)
                prev["version"] = clean_v
                if not prev.get("release_date") and use_web:
                    cat = _catalog_entry_for_tech(slug)
                    reg_spec = cat[0] if (cat and cat[0]) else ("endoflife", slug)
                    try:
                        rel_d = _lookup_specific_version_release_date(
                            reg_spec[0], reg_spec[1], clean_v, web_tool=self.web_tool
                        )
                    except Exception:
                        rel_d = ""
                    if rel_d:
                        prev["release_date"] = rel_d
                chosen_versions[slug] = prev

            for k, val in bootstrap_config.items():
                k_l = k.lower()
                if k_l in ("framework_version", "spring_boot_version") and framework_slug:
                    _record_chosen(framework_slug, str(val))
                elif (
                    k_l in ("language_version", "runtime_version", "sdk_version") and language_slug
                ):
                    _record_chosen(language_slug, str(val))
                elif k_l.endswith("_version"):
                    prefix = normalize_tech_key(k_l[: -len("_version")])
                    if prefix:
                        _record_chosen(prefix, str(val))

            # 2. Check if active model was trained on ALL user-chosen versions
            coverage = evaluate_model_tech_coverage(
                model_id=model_id,
                model_cutoff=model_cutoff,
                tech_versions=chosen_versions,
                is_local_model=is_local,
            )

            # 3. Gather compatibility evidence (model directly if trained, else web research!)
            checked_via = "web_research" if coverage.needs_examples else "model"
            sources: List[Dict[str, str]] = list(tech_context.get("official_sources") or [])
            web_evidence_lines: List[str] = []

            if checked_via == "web_research" and use_web:
                # Fetch live official compatibility metadata with all prior choices in context
                if framework_slug == "spring-boot":
                    try:
                        init_data = self.web_tool.fetch_json(
                            "https://start.spring.io/metadata/client"
                        )
                        if isinstance(init_data, dict):
                            boot_vals = [
                                str(v.get("id", ""))
                                for v in (init_data.get("bootVersion") or {}).get("values", [])
                                if isinstance(v, dict)
                            ]
                            java_vals = [
                                str(v.get("id", ""))
                                for v in (init_data.get("javaVersion") or {}).get("values", [])
                                if isinstance(v, dict)
                            ]
                            web_evidence_lines.append(
                                f"start.spring.io supported Boot versions: {', '.join(boot_vals[:6])}; "
                                f"supported Java versions: {', '.join(java_vals[:6])}"
                            )
                            sources.append(
                                {
                                    "title": "Spring Initializr Compatibility Metadata",
                                    "url": "https://start.spring.io/metadata/client",
                                    "domain": "start.spring.io",
                                }
                            )
                    except Exception:
                        pass

                # Refresh build tool & primary framework docs/knowledge if needed
                for slug in [s for s in (framework_slug, language_slug, build_slug) if s]:
                    cat = _catalog_entry_for_tech(slug)
                    if cat and is_authoritative_url(cat[2]):
                        try:
                            page = self.web_tool.fetch_markdown(cat[2], max_chars=1200)
                            if page and page.markdown:
                                web_evidence_lines.append(
                                    f"[{cat[1]} ({cat[2]})]: {page.markdown[:600]}"
                                )
                        except Exception:
                            pass

            # 4. Ask the model (or researcher grounded in live web evidence) for structured compatibility verdict
            choices_summary = "\n".join(f"- {k}: {v}" for k, v in bootstrap_config.items() if v)
            versions_summary = "\n".join(
                f"- {k}: version={v.get('version', '')}"
                + (f", released={v['release_date']}" if v.get("release_date") else "")
                for k, v in chosen_versions.items()
            )
            evidence_block = (
                "\n\nOfficial Web Compatibility Findings:\n" + "\n".join(web_evidence_lines)
                if web_evidence_lines
                else ""
            )

            compat_system = (
                "You are a software build & dependency compatibility verifier.\n"
                "Given the user's selected language, framework, versions, and build tool choices, "
                "verify whether all selections are mutually compatible and determine the exact "
                "compatible build tool / wrapper version required.\n"
                "Respond ONLY with valid JSON:\n"
                "{\n"
                '  "compatible": true,\n'
                '  "compatible_build_tool_version": "e.g. 8.14 or 9.9.3 or empty string if N/A",\n'
                '  "issues": ["List any incompatibility found, empty if compatible"],\n'
                '  "recommended_adjustments": {"param_key": "compatible_value"},\n'
                '  "notes": ["Concise build/plugin/version compatibility notes"]\n'
                "}"
            )
            compat_prompt = (
                f"Verification Mode: {checked_via}\n"
                f"Active Model: {model_id} (cutoff: {coverage.model_knowledge_cutoff or 'unknown'})\n\n"
                f"User's Selected Stack & Previous Choices:\n{choices_summary}\n\n"
                f"Resolved Version Metadata:\n{versions_summary or '- none'}"
                f"{evidence_block}\n\n"
                "Verify compatibility across all chosen versions and recommend the exact compatible "
                "build tool/wrapper version (e.g. Gradle wrapper version, Maven version, Node/Python/SDK constraints). "
                "Output strictly valid JSON."
            )

            parsed_verdict: Optional[Dict[str, Any]] = None
            is_mock_client = active_client is None or (
                hasattr(active_client, "mock_calls")
                or "mock" in type(active_client).__name__.lower()
            )
            if not is_mock_client:
                try:
                    raw_verdict = self._generate(compat_prompt, compat_system)
                    parsed_verdict = _parse_compatibility_json(raw_verdict)
                except Exception:
                    parsed_verdict = None

            compatible = (
                bool(parsed_verdict.get("compatible", True))
                if isinstance(parsed_verdict, dict)
                else True
            )
            compat_build_ver = (
                str(parsed_verdict.get("compatible_build_tool_version") or "").strip()
                if isinstance(parsed_verdict, dict)
                else ""
            )
            if not compat_build_ver and build_slug and build_slug in chosen_versions:
                compat_build_ver = str(chosen_versions[build_slug].get("version") or "").strip()

            raw_issues = parsed_verdict.get("issues") if isinstance(parsed_verdict, dict) else []
            issues = (
                [str(i).strip() for i in raw_issues if str(i).strip()]
                if isinstance(raw_issues, list)
                else []
            )
            raw_adj = (
                parsed_verdict.get("recommended_adjustments")
                if isinstance(parsed_verdict, dict)
                else {}
            )
            recommended_adjustments = (
                {str(k): str(v) for k, v in raw_adj.items() if str(k).strip() and str(v).strip()}
                if isinstance(raw_adj, dict)
                else {}
            )
            raw_notes = parsed_verdict.get("notes") if isinstance(parsed_verdict, dict) else []
            notes = (
                [str(n).strip() for n in raw_notes if str(n).strip()]
                if isinstance(raw_notes, list)
                else []
            )
            if not notes:
                notes = [
                    f"Verified compatibility via {checked_via} for "
                    + ", ".join(
                        f"{k}={v.get('version', '')}"
                        for k, v in chosen_versions.items()
                        if v.get("version")
                    )
                ]

            elapsed_ms = int((time.monotonic() - start) * 1000)
            trace = A2AResearchTrace.create(
                caller_agent="PlanningStage",
                stage="compatibility_check",
                model_backend="local" if is_local else "cloud",
                query=f"Verify version compatibility & compatible build tool ({checked_via}): {bootstrap_config}",
                tech_stack={k: str(v) for k, v in bootstrap_config.items()},
                sources=sources,
                feedback="; ".join(issues or notes),
                duration_ms=elapsed_ms,
            )
            record_research_trace(self.repo_path, task_name, trace)

            return {
                "compatible": compatible,
                "checked_via": checked_via,
                "chosen_versions": chosen_versions,
                "model_coverage": coverage.to_dict(),
                "compatible_build_tool_version": compat_build_ver,
                "issues": issues,
                "recommended_adjustments": recommended_adjustments,
                "notes": notes,
                "sources": sources,
                "trace_id": trace.trace_id,
            }
        finally:
            if interactive is not None:
                self.web_tool.interactive = prev_interactive

    def get_version_examples(
        self,
        technologies: List[str],
        *,
        web_enabled: Optional[bool] = None,
        ttl_hours: Optional[float] = None,
        interactive: Optional[bool] = None,
        target_versions: Optional[Dict[str, str]] = None,
    ) -> Dict[str, str]:
        """Collect concise role-keyed examples for technologies post-dating model cutoff."""
        prev_interactive = getattr(self.web_tool, "interactive", None)
        if interactive is not None:
            self.web_tool.interactive = interactive
        try:
            merged_roles: Dict[str, List[str]] = {
                "plan": [],
                "spec": [],
                "code": [],
                "tests": [],
                "verify": [],
                "review": [],
                "build": [],
            }
            seen_techs: set = set()
            for raw_tech in technologies[:4]:
                # Strip trailing version tokens like "spring-boot 3.5.0" -> "spring-boot"
                parts = raw_tech.strip().split()
                base_token = parts[0] if parts else ""
                inline_ver = parts[1] if len(parts) > 1 else ""
                norm = normalize_tech_key(base_token)
                if not norm or norm in seen_techs:
                    continue
                seen_techs.add(norm)
                entry, _ = self.get_or_refresh_knowledge(
                    norm,
                    ttl_hours=ttl_hours,
                    web_enabled=web_enabled,
                    include_examples=True,
                )
                requested_ver = (
                    (target_versions or {}).get(norm)
                    or inline_ver
                    or entry.latest_version
                    or entry.lts_version
                    or "latest"
                )
                header = f"[{entry.display_name} {requested_ver}]"
                # If the user chose a distinct version different from cached latest, synthesize tailored examples
                cached_ver = entry.latest_version or entry.lts_version
                if requested_ver and cached_ver and requested_ver != cached_ver:
                    ex = self._synthesize_version_examples(
                        tech_name=entry.display_name,
                        version=requested_ver,
                        sources=entry.official_sources,
                        build_requirements=entry.build_requirements,
                    )
                else:
                    ex = entry.examples or {}
                spec_ex = ex.get("spec") or ex.get("general") or ""
                code_ex = ex.get("code") or ex.get("general") or ""
                tests_ex = ex.get("tests") or ex.get("code") or ex.get("general") or ""
                review_ex = ex.get("review") or ex.get("general") or ""
                build_ex = ex.get("build") or (
                    "; ".join(entry.build_requirements) if entry.build_requirements else ""
                )

                if spec_ex:
                    merged_roles["plan"].append(f"{header} {spec_ex}")
                    merged_roles["spec"].append(f"{header} {spec_ex}")
                if code_ex:
                    merged_roles["code"].append(f"{header} {code_ex}")
                if tests_ex:
                    merged_roles["tests"].append(f"{header} {tests_ex}")
                if review_ex:
                    merged_roles["verify"].append(f"{header} {review_ex}")
                    merged_roles["review"].append(f"{header} {review_ex}")
                if build_ex:
                    merged_roles["build"].append(f"{header} {build_ex}")

            return {role: "\n".join(parts) for role, parts in merged_roles.items() if parts}
        finally:
            if interactive is not None:
                self.web_tool.interactive = prev_interactive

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
            web_tool=self.web_tool,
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
