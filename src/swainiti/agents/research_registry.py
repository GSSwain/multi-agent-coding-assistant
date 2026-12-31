"""Technology catalog, repo manifest detection, and official package registry lookups.

Used by ``ResearcherAgent`` to resolve live stable/LTS versions, release dates,
and authoritative documentation links across language ecosystems.
"""

from __future__ import annotations

import json
import re
import urllib.parse
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from swainiti import swainiti_config as config
from swainiti.knowledge_store import normalize_tech_key
from swainiti.tech_discovery import load_or_discover_repo_tech_stack, to_flat_tech_stack
from swainiti.tools.web_access import (
    AUTHORITATIVE_DOMAINS,
    WebAccessTool,
    is_authoritative_url,
)

__all__ = [
    "AUTHORITATIVE_DOMAINS",
    "VALID_REGISTRY_KINDS",
    "_BOOTSTRAP_COMPANIONS",
    "_ECOSYSTEM_BY_TECH",
    "_TECH_CATALOG",
    "_catalog_entry_for_tech",
    "_extract_json_block",
    "_identify_technologies",
    "_lookup_registry_release",
    "_lookup_registry_version",
    "_lookup_specific_version_release_date",
    "_parse_compatibility_json",
    "_parse_examples_json",
    "detect_repo_tech_stack",
    "is_authoritative_url",
    "lookup_manifest_artifacts",
    "search_authoritative_sources",
]

# Fast-path official registry & docs catalog across major ecosystems.
# Any language or framework NOT in this catalog is resolved dynamically via
# ``ResearcherAgent._discover_dynamic_tech_specs`` and/or ``endoflife.date``.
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
    "axum": (("crates", "axum"), "Axum Official Docs", "https://docs.rs/axum"),
    "actix": (
        ("crates", "actix-web"),
        "Actix Web Official Docs",
        "https://actix.rs/docs/",
    ),
    "actix-web": (
        ("crates", "actix-web"),
        "Actix Web Official Docs",
        "https://actix.rs/docs/",
    ),
    "rocket": (("crates", "rocket"), "Rocket Official Docs", "https://rocket.rs/guide/"),
    "tokio": (("crates", "tokio"), "Tokio Official Docs", "https://tokio.rs/"),
    "serde": (("crates", "serde"), "Serde Official Docs", "https://serde.rs/"),
    "serde_json": (
        ("crates", "serde_json"),
        "serde_json Official Docs",
        "https://docs.rs/serde_json",
    ),
    "tower": (("crates", "tower"), "Tower Official Docs", "https://docs.rs/tower"),
    "tower-http": (
        ("crates", "tower-http"),
        "tower-http Official Docs",
        "https://docs.rs/tower-http",
    ),
    "uuid": (("crates", "uuid"), "uuid Official Docs", "https://docs.rs/uuid"),
    "thiserror": (("crates", "thiserror"), "thiserror Official Docs", "https://docs.rs/thiserror"),
    "tracing": (("crates", "tracing"), "tracing Official Docs", "https://docs.rs/tracing"),
    "sqlx": (("crates", "sqlx"), "SQLx Official Docs", "https://docs.rs/sqlx"),
    "reqwest": (("crates", "reqwest"), "reqwest Official Docs", "https://docs.rs/reqwest"),
    "clap": (("crates", "clap"), "clap Official Docs", "https://docs.rs/clap"),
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
    "tokio": "rust",
    "serde": "rust",
    "serde_json": "rust",
    "tower": "rust",
    "tower-http": "rust",
    "uuid": "rust",
    "thiserror": "rust",
    "tracing": "rust",
    "sqlx": "rust",
    "reqwest": "rust",
    "clap": "rust",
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

_PRERELEASE_RE = re.compile(
    r"(?:^|[.\-_])(alpha|beta|rc\d*|cr\d*|m\d+|milestone|snapshot|preview|dev|nightly|ea\d*)(?:$|[.\-_0-9])",
    re.IGNORECASE,
)


def detect_repo_tech_stack(
    repo_path: str, allowed_directory: Optional[str] = None
) -> Dict[str, str]:
    """Inspect workspace manifests (reusing ``.swainiti/repo-tech.md`` when fresh) to detect tech stack."""
    tech_context = load_or_discover_repo_tech_stack(repo_path, allowed_directory=allowed_directory)
    return to_flat_tech_stack(tech_context)


def _format_epoch_ms_date(raw_ms: Any) -> str:
    try:
        ms_val = float(raw_ms)
        if ms_val <= 0:
            return ""
        return datetime.fromtimestamp(ms_val / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
    except (TypeError, ValueError, OSError):
        return ""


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
    m_compact = re.match(r"^(\d{4})(\d{2})(\d{2})", text)
    if m_compact:
        return f"{m_compact.group(1)}-{m_compact.group(2)}-{m_compact.group(3)}"
    return ""


def _fetch_json_list(web_tool: WebAccessTool, url: str) -> Any:
    fetcher = getattr(web_tool, "fetch_json_any", web_tool.fetch_json)
    return fetcher(url)


def _parse_maven_metadata_xml(
    xml_text: str,
    url: str,
    *,
    target_major: str = "",
) -> Optional[Dict[str, str]]:
    """Parse standard Maven ``maven-metadata.xml`` (Maven Central or Gradle Plugin Portal)."""
    if not isinstance(xml_text, str) or not xml_text.strip():
        return None

    all_versions = [v.strip() for v in re.findall(r"<version>\s*([^<\s]+)\s*</version>", xml_text)]
    stable_versions = [v for v in all_versions if v and not _is_prerelease_version(v)]
    same_major = ""

    if stable_versions:
        stable_sorted = sorted(stable_versions, key=_semver_sort_key, reverse=True)
        chosen = stable_sorted[0]
        top_supported = list(dict.fromkeys(stable_sorted[:3]))
        if target_major:
            prefix = f"{target_major}."
            same_major = next((v for v in stable_sorted if v.startswith(prefix)), "")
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
    res: Dict[str, str] = {
        "version": chosen,
        "supported_versions": ",".join(top_supported),
        "url": url,
        "release_date": release_date,
    }
    if same_major:
        res["same_major_version"] = same_major
    return res


def _lookup_maven_metadata_xml(
    group_id: str,
    artifact_id: str,
    web_tool: WebAccessTool,
    *,
    target_major: str = "",
) -> Optional[Dict[str, str]]:
    """Query canonical Maven Central ``maven-metadata.xml`` for the highest stable release."""
    fetch_text = getattr(web_tool, "fetch_text", None)
    if not callable(fetch_text):
        return None
    group_path = "/".join(urllib.parse.quote(seg) for seg in group_id.split("."))
    art_seg = urllib.parse.quote(artifact_id)
    url = f"https://repo1.maven.org/maven2/{group_path}/{art_seg}/maven-metadata.xml"
    xml_text = fetch_text(url)
    return _parse_maven_metadata_xml(xml_text, url, target_major=target_major)


def _lookup_gradle_plugin(
    plugin_id: str,
    web_tool: WebAccessTool,
    *,
    target_major: str = "",
) -> Optional[Dict[str, str]]:
    """Query Gradle Plugin Portal ``maven-metadata.xml`` for a Gradle plugin ID."""
    clean_id = (plugin_id or "").strip()
    if not clean_id or "." not in clean_id:
        return None
    fetch_text = getattr(web_tool, "fetch_text", None)
    if not callable(fetch_text):
        return None
    group_path = "/".join(urllib.parse.quote(seg) for seg in clean_id.split("."))
    art_seg = urllib.parse.quote(f"{clean_id}.gradle.plugin")
    url = f"https://plugins.gradle.org/m2/{group_path}/{art_seg}/maven-metadata.xml"
    xml_text = fetch_text(url)
    return _parse_maven_metadata_xml(xml_text, url, target_major=target_major)


def _lookup_pypi(package: str, web_tool: WebAccessTool) -> Optional[Dict[str, str]]:
    url = f"https://pypi.org/pypi/{urllib.parse.quote(package)}/json"
    data = web_tool.fetch_json(url)
    if not isinstance(data, dict):
        return None
    info = data.get("info")
    if not isinstance(info, dict) or not info.get("version"):
        return None
    version = str(info["version"]).strip()

    def _first_upload_date(entries: Any) -> str:
        if isinstance(entries, list) and entries and isinstance(entries[0], dict):
            return _extract_iso_date_prefix(
                entries[0].get("upload_time_iso_8601") or entries[0].get("upload_time")
            )
        return ""

    release_date = _first_upload_date(data.get("urls"))
    if not release_date and isinstance(data.get("releases"), dict):
        release_date = _first_upload_date(data["releases"].get(version))
    return {"version": version, "url": url, "release_date": release_date}


def _lookup_npm(package: str, web_tool: WebAccessTool) -> Optional[Dict[str, str]]:
    url = f"https://registry.npmjs.org/{urllib.parse.quote(package, safe='@/')}/latest"
    data = web_tool.fetch_json(url)
    if not isinstance(data, dict) or not data.get("version"):
        return None
    return {
        "version": str(data["version"]).strip(),
        "url": url,
        "release_date": _extract_iso_date_prefix(data.get("date") or data.get("release_date")),
    }


def _lookup_maven(package: str, web_tool: WebAccessTool) -> Optional[Dict[str, str]]:
    if ":" not in package:
        return None
    group_id, artifact_id = package.split(":", 1)
    meta_result = _lookup_maven_metadata_xml(group_id, artifact_id, web_tool=web_tool)
    if meta_result is not None:
        return meta_result

    q = urllib.parse.quote(f'g:"{group_id}" AND a:"{artifact_id}"')
    url = f"https://search.maven.org/solrsearch/select?q={q}&rows=1&wt=json"
    data = web_tool.fetch_json(url)
    docs = (
        data.get("response", {}).get("docs", [])
        if isinstance(data, dict) and isinstance(data.get("response"), dict)
        else []
    )
    if not (isinstance(docs, list) and docs and isinstance(docs[0], dict)):
        return None
    latest = docs[0].get("latestVersion") or docs[0].get("v")
    if not latest:
        return None
    return {
        "version": str(latest).strip(),
        "url": url,
        "release_date": _format_epoch_ms_date(docs[0].get("timestamp")),
    }


def _lookup_gradle(_package: str, web_tool: WebAccessTool) -> Optional[Dict[str, str]]:
    url = "https://services.gradle.org/versions/current"
    data = web_tool.fetch_json(url)
    if not (isinstance(data, dict) and data.get("version")):
        return None
    return {
        "version": str(data["version"]).strip(),
        "url": url,
        "release_date": _extract_iso_date_prefix(data.get("buildTime")),
    }


def _lookup_java(_package: str, web_tool: WebAccessTool) -> Optional[Dict[str, str]]:
    adoptium_url = "https://api.adoptium.net/v3/info/available_releases"
    adoptium_data = web_tool.fetch_json(adoptium_url)
    if isinstance(adoptium_data, dict) and adoptium_data.get("most_recent_lts") is not None:
        lts_str = str(adoptium_data["most_recent_lts"]).strip()
        latest_str = str(adoptium_data.get("most_recent_feature_release") or lts_str).strip()
        lts_list = adoptium_data.get("available_lts_releases")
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

    url = "https://start.spring.io/metadata/client"
    data = web_tool.fetch_json(url)
    java_meta = data.get("javaVersion") if isinstance(data, dict) else None
    if not isinstance(java_meta, dict):
        return None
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
    lts_candidates = [
        v
        for v in supported_sorted
        if int(v) in (8, 11) or (int(v) >= 17 and (int(v) - 17) % 4 == 0)
    ]
    chosen_lts = (
        lts_candidates[0]
        if lts_candidates
        else (
            supported_sorted[0] if supported_sorted else str(java_meta.get("default") or "").strip()
        )
    )
    if not chosen_lts:
        return None
    return {
        "version": supported_sorted[0] if supported_sorted else chosen_lts,
        "lts_version": chosen_lts,
        "supported_versions": ",".join(lts_candidates or supported_sorted or [chosen_lts]),
        "url": url,
        "release_date": "",
    }


def _lookup_nodejs(_package: str, web_tool: WebAccessTool) -> Optional[Dict[str, str]]:
    url = "https://nodejs.org/dist/index.json"
    data = _fetch_json_list(web_tool, url)
    if not (isinstance(data, list) and data):
        return None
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
    if not chosen:
        return None
    ver = str(chosen["version"]).lstrip("v").strip()
    latest_ver = str(latest_item["version"]).lstrip("v").strip() if latest_item else ver
    return {
        "version": latest_ver,
        "lts_version": ver if lts_item else "",
        "url": url,
        "release_date": _extract_iso_date_prefix(chosen.get("date")),
    }


def _lookup_golang(_package: str, web_tool: WebAccessTool) -> Optional[Dict[str, str]]:
    url = "https://go.dev/dl/?mode=json"
    data = _fetch_json_list(web_tool, url)
    if not (isinstance(data, list) and data):
        return None
    stable = next(
        (
            item
            for item in data
            if isinstance(item, dict) and item.get("stable") and item.get("version")
        ),
        None,
    )
    if not stable:
        return None
    ver = str(stable["version"]).strip()
    if ver.startswith("go"):
        ver = ver[2:]
    return {"version": ver, "url": url, "release_date": ""}


def _lookup_go_proxy(package: str, web_tool: WebAccessTool) -> Optional[Dict[str, str]]:
    escaped = re.sub(r"[A-Z]", lambda m: "!" + m.group(0).lower(), package.strip())
    url = f"https://proxy.golang.org/{escaped}/@latest"
    data = web_tool.fetch_json(url)
    if not (isinstance(data, dict) and data.get("Version")):
        return None
    return {
        "version": str(data["Version"]).lstrip("v").strip(),
        "url": url,
        "release_date": _extract_iso_date_prefix(data.get("Time")),
    }


def _lookup_crates(package: str, web_tool: WebAccessTool) -> Optional[Dict[str, str]]:
    url = f"https://crates.io/api/v1/crates/{urllib.parse.quote(package)}"
    data = web_tool.fetch_json(url)
    crate = data.get("crate") if isinstance(data, dict) else None
    if not isinstance(crate, dict):
        return None
    ver = str(crate.get("max_stable_version") or crate.get("newest_version") or "").strip()
    if not ver:
        return None
    return {
        "version": ver,
        "url": url,
        "release_date": _extract_iso_date_prefix(crate.get("updated_at")),
    }


def _lookup_rubygems(package: str, web_tool: WebAccessTool) -> Optional[Dict[str, str]]:
    url = f"https://rubygems.org/api/v1/gems/{urllib.parse.quote(package)}.json"
    data = web_tool.fetch_json(url)
    if not (isinstance(data, dict) and data.get("version")):
        return None
    return {
        "version": str(data["version"]).strip(),
        "url": url,
        "release_date": _extract_iso_date_prefix(data.get("version_created_at")),
    }


def _lookup_packagist(package: str, web_tool: WebAccessTool) -> Optional[Dict[str, str]]:
    if "/" not in package:
        return None
    vendor, pkg = package.split("/", 1)
    url = (
        f"https://repo.packagist.org/p2/{urllib.parse.quote(vendor)}/{urllib.parse.quote(pkg)}.json"
    )
    data = web_tool.fetch_json(url)
    packages_map = data.get("packages") if isinstance(data, dict) else None
    entries = packages_map.get(package) if isinstance(packages_map, dict) else None
    if not (isinstance(entries, list) and entries):
        return None
    stable_entries = [
        e
        for e in entries
        if isinstance(e, dict)
        and e.get("version")
        and not _is_prerelease_version(str(e["version"]))
    ]
    if not stable_entries:
        return None
    stable_entries.sort(key=lambda e: _semver_sort_key(str(e["version"])), reverse=True)
    best = stable_entries[0]
    return {
        "version": str(best["version"]).lstrip("v").strip(),
        "url": url,
        "release_date": _extract_iso_date_prefix(best.get("time")),
    }


def _lookup_nuget(package: str, web_tool: WebAccessTool) -> Optional[Dict[str, str]]:
    pkg_lower = package.strip().lower()
    url = f"https://api.nuget.org/v3-flatcontainer/{urllib.parse.quote(pkg_lower)}/index.json"
    data = web_tool.fetch_json(url)
    versions_list = data.get("versions") if isinstance(data, dict) else None
    if not (isinstance(versions_list, list) and versions_list):
        return None
    stable_vers = [
        str(v).strip()
        for v in versions_list
        if isinstance(v, str) and not _is_prerelease_version(v)
    ]
    if not stable_vers:
        return None
    stable_vers.sort(key=_semver_sort_key, reverse=True)
    return {"version": stable_vers[0], "url": url, "release_date": ""}


def _lookup_hex(package: str, web_tool: WebAccessTool) -> Optional[Dict[str, str]]:
    url = f"https://hex.pm/api/packages/{urllib.parse.quote(package)}"
    data = web_tool.fetch_json(url)
    if not isinstance(data, dict):
        return None
    ver = str(data.get("latest_stable_version") or data.get("latest_version") or "").strip()
    if not ver:
        return None
    return {
        "version": ver,
        "url": url,
        "release_date": _extract_iso_date_prefix(data.get("updated_at")),
    }


def _lookup_pub(package: str, web_tool: WebAccessTool) -> Optional[Dict[str, str]]:
    url = f"https://pub.dev/api/packages/{urllib.parse.quote(package)}"
    data = web_tool.fetch_json(url)
    latest = data.get("latest") if isinstance(data, dict) else None
    if not (isinstance(latest, dict) and latest.get("version")):
        return None
    return {
        "version": str(latest["version"]).strip(),
        "url": url,
        "release_date": _extract_iso_date_prefix(latest.get("published")),
    }


def _lookup_github_release(package: str, web_tool: WebAccessTool) -> Optional[Dict[str, str]]:
    if "/" not in package:
        return None
    owner, repo = package.split("/", 1)
    url = f"https://api.github.com/repos/{urllib.parse.quote(owner)}/{urllib.parse.quote(repo)}/releases/latest"
    data = web_tool.fetch_json(url)
    if not (isinstance(data, dict) and data.get("tag_name")):
        return None
    ver = str(data["tag_name"]).lstrip("v").strip()
    m_ver = re.search(r"(\d+\.\d+(?:\.\d+)?)", ver)
    if m_ver:
        ver = m_ver.group(1)
    return {
        "version": ver,
        "url": url,
        "release_date": _extract_iso_date_prefix(data.get("published_at")),
    }


def _lookup_endoflife(package: str, web_tool: WebAccessTool) -> Optional[Dict[str, str]]:
    product = urllib.parse.quote(package.strip().lower())
    url = f"https://endoflife.date/api/{product}.json"
    data = _fetch_json_list(web_tool, url)
    if not (isinstance(data, list) and data):
        return None
    valid = [
        item
        for item in data
        if isinstance(item, dict)
        and (item.get("latest") or item.get("cycle"))
        and not _is_prerelease_version(str(item.get("latest") or item.get("cycle")))
    ]
    if not valid:
        return None
    top = valid[0]
    latest_ver = str(top.get("latest") or top.get("cycle")).strip()
    lts_item = next((item for item in valid if item.get("lts")), None)
    lts_ver = str(lts_item.get("latest") or lts_item.get("cycle")).strip() if lts_item else ""
    release_date = _extract_iso_date_prefix(
        (lts_item or top).get("latestReleaseDate") or (lts_item or top).get("releaseDate")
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


_REGISTRY_HANDLERS: Dict[str, Callable[[str, WebAccessTool], Optional[Dict[str, str]]]] = {
    "pypi": _lookup_pypi,
    "npm": _lookup_npm,
    "maven": _lookup_maven,
    "gradle": _lookup_gradle,
    "gradle_plugin": _lookup_gradle_plugin,
    "adoptium_java": _lookup_java,
    "spring_java": _lookup_java,
    "nodejs": _lookup_nodejs,
    "golang": _lookup_golang,
    "go_proxy": _lookup_go_proxy,
    "crates": _lookup_crates,
    "rubygems": _lookup_rubygems,
    "packagist": _lookup_packagist,
    "nuget": _lookup_nuget,
    "hex": _lookup_hex,
    "pub": _lookup_pub,
    "github_release": _lookup_github_release,
    "endoflife": _lookup_endoflife,
}

VALID_REGISTRY_KINDS = frozenset(_REGISTRY_HANDLERS.keys()) - {"spring_java"}


def _lookup_registry_release(
    kind: str,
    package: str,
    web_tool: WebAccessTool,
) -> Optional[Dict[str, str]]:
    """Query official package registries/release APIs via WebAccessTool."""
    handler = _REGISTRY_HANDLERS.get(kind)
    if handler is None:
        return None
    return handler(package, web_tool)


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
        data = _fetch_json_list(web_tool, f"https://endoflife.date/api/{product}.json")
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
        data = web_tool.fetch_json(f"https://pypi.org/pypi/{urllib.parse.quote(package)}/json")
        releases = data.get("releases") if isinstance(data, dict) else None
        files = releases.get(ver) if isinstance(releases, dict) else None
        if isinstance(files, list) and files and isinstance(files[0], dict):
            return _extract_iso_date_prefix(
                files[0].get("upload_time_iso_8601") or files[0].get("upload_time")
            )
        return ""

    if kind == "maven" and ":" in package:
        group_id, artifact_id = package.split(":", 1)
        q = urllib.parse.quote(f'g:"{group_id}" AND a:"{artifact_id}" AND v:"{ver}"')
        data = web_tool.fetch_json(
            f"https://search.maven.org/solrsearch/select?q={q}&rows=1&wt=json"
        )
        docs = (
            data.get("response", {}).get("docs", [])
            if isinstance(data, dict) and isinstance(data.get("response"), dict)
            else []
        )
        if isinstance(docs, list) and docs and isinstance(docs[0], dict):
            return _format_epoch_ms_date(docs[0].get("timestamp"))
        return ""

    if kind == "nodejs":
        data = _fetch_json_list(web_tool, "https://nodejs.org/dist/index.json")
        if isinstance(data, list):
            for item in data:
                if not isinstance(item, dict):
                    continue
                item_ver = str(item.get("version") or "").lstrip("v").strip()
                if item_ver == ver or item_ver.startswith(f"{ver}."):
                    return _extract_iso_date_prefix(item.get("date"))
        return ""

    if kind == "crates":
        data = web_tool.fetch_json(
            f"https://crates.io/api/v1/crates/{urllib.parse.quote(package)}/{urllib.parse.quote(ver)}"
        )
        v_obj = data.get("version") if isinstance(data, dict) else None
        if isinstance(v_obj, dict):
            return _extract_iso_date_prefix(v_obj.get("created_at"))
        return ""

    if kind == "npm":
        data = web_tool.fetch_json(
            f"https://registry.npmjs.org/{urllib.parse.quote(package, safe='@/')}"
        )
        time_map = data.get("time") if isinstance(data, dict) else None
        if isinstance(time_map, dict) and time_map.get(ver):
            return _extract_iso_date_prefix(time_map.get(ver))
        return ""

    if kind == "golang":
        data = _fetch_json_list(web_tool, "https://endoflife.date/api/go.json")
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

    if kind == "adoptium_java":
        data = _fetch_json_list(web_tool, "https://endoflife.date/api/eclipse-temurin.json")
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and str(item.get("cycle") or "").strip() == ver:
                    return _extract_iso_date_prefix(
                        item.get("releaseDate") or item.get("latestReleaseDate")
                    )
        return ""

    return ""


def _extract_json_block(raw_text: str, *, expect_list: bool = False) -> Any:
    """Extract and parse the first JSON object or list from raw or markdown-fenced LLM output."""
    cleaned = (raw_text or "").strip()
    if not cleaned:
        return None
    if "```" in cleaned:
        matches = re.findall(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL)
        if matches:
            cleaned = matches[0].strip()

    candidates = [cleaned]
    pattern = r"\[.*\]" if expect_list else r"\{.*\}"
    match = re.search(pattern, cleaned, re.DOTALL)
    if match:
        candidates.append(match.group(0))

    expected_type = list if expect_list else dict
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, expected_type):
                return parsed
        except ValueError:
            continue
    return None


def _parse_compatibility_json(raw_text: str) -> Optional[Dict[str, Any]]:
    """Parse structured JSON compatibility verdict returned by the model or researcher."""
    parsed = _extract_json_block(raw_text, expect_list=False)
    if isinstance(parsed, dict) and any(
        k in parsed for k in ("compatible", "compatible_build_tool_version", "issues", "notes")
    ):
        return parsed
    return None


def _parse_examples_json(raw_text: str) -> Dict[str, str]:
    """Extract structured role-keyed examples from researcher LLM output."""
    cleaned = (raw_text or "").strip()
    if not cleaned:
        return {}
    parsed = _extract_json_block(cleaned, expect_list=False)
    if isinstance(parsed, dict):
        out = {
            role: val.strip()
            for role in ("plan", "spec", "code", "tests", "review", "build", "general")
            for val in (parsed.get(role),)
            if isinstance(val, str) and val.strip()
        }
        if out:
            return out
    return {"general": cleaned[:1600]}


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
    # Ignore generic layout boilerplate like "(e.g. pom.xml, build.gradle.kts, gradlew, ...)"
    cleaned_query = re.sub(r"(?im)^.*project root layout:.*$", "", query or "")
    haystack = (cleaned_query + " " + " ".join(f"{k} {v}" for k, v in tech_stack.items())).lower()
    matched: List[str] = []
    seen_canonical: set = set()
    for tech_key in _TECH_CATALOG:
        pattern = r"(?<![a-z0-9])" + re.escape(tech_key) + r"(?![a-z0-9])"
        if re.search(pattern, haystack):
            canonical = normalize_tech_key(tech_key)
            if canonical not in seen_canonical:
                seen_canonical.add(canonical)
                matched.append(tech_key)
    return matched


def _catalog_entry_for_tech(tech_key: str) -> Optional[Tuple[Optional[Tuple[str, str]], str, str]]:
    raw = (tech_key or "").strip().lower()
    norm = normalize_tech_key(raw)
    for candidate in (raw, norm, norm.replace("-", " ")):
        if candidate in _TECH_CATALOG:
            return _TECH_CATALOG[candidate]
    return None


def _build_source_entry(
    *,
    title: str,
    url: str,
    technology: str = "",
    version: str = "",
    release_date: str = "",
    lts_version: str = "",
) -> Dict[str, str]:
    entry: Dict[str, str] = {
        "title": title,
        "url": url,
        "domain": urllib.parse.urlparse(url).hostname or "",
    }
    if technology:
        entry["technology"] = technology
    if version:
        entry["version"] = version
    if release_date:
        entry["release_date"] = release_date
    if lts_version:
        entry["lts_version"] = lts_version
    return entry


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
    """Gather official documentation links and (when enabled) latest official registry versions."""
    use_web = bool(web_enabled) if web_enabled is not None else bool(config.RESEARCHER_WEB_ENABLED)
    tool = web_tool or WebAccessTool(
        timeout=timeout,
        permissions_file=permissions_file,
        prompt_fn=prompt_fn,
    )
    sources: List[Dict[str, str]] = []
    seen_urls: set = set()

    for key in _identify_technologies(query, tech_stack or {})[:6]:
        cat = _catalog_entry_for_tech(key)
        if cat is None:
            continue
        registry_spec, doc_title, doc_url = cat
        norm_key = normalize_tech_key(key)
        version_str = ""
        release_date = ""
        lts_version = ""

        if use_web and registry_spec is not None:
            reg_kind, reg_pkg = registry_spec
            lookup = _lookup_registry_release(reg_kind, reg_pkg, web_tool=tool)
            if lookup and lookup.get("version"):
                version_str = lookup["version"]
                reg_url = lookup["url"]
                release_date = lookup.get("release_date", "")
                lts_version = lookup.get("lts_version", "")
                if is_authoritative_url(reg_url) and reg_url not in seen_urls:
                    seen_urls.add(reg_url)
                    sources.append(
                        _build_source_entry(
                            title=f"{doc_title} ({reg_kind} registry)",
                            url=reg_url,
                            technology=norm_key,
                            version=version_str,
                            release_date=release_date,
                            lts_version=lts_version,
                        )
                    )

        if is_authoritative_url(doc_url) and doc_url not in seen_urls:
            seen_urls.add(doc_url)
            sources.append(
                _build_source_entry(
                    title=doc_title,
                    url=doc_url,
                    technology=norm_key,
                    version=version_str,
                    release_date=release_date,
                    lts_version=lts_version,
                )
            )

    return sources


def lookup_manifest_artifacts(
    artifacts: Sequence[Dict[str, str]],
    *,
    web_enabled: Optional[bool] = None,
    web_tool: Optional[WebAccessTool] = None,
    max_lookups: int = 6,
) -> List[Dict[str, str]]:
    """Query authoritative registries for declared plugins/dependencies from build manifests.

    Preserves major-version awareness (``same_major_version``) so Researcher can recommend
    upgrading outdated plugins/dependencies within the project's target major line.
    """
    use_web = bool(web_enabled) if web_enabled is not None else bool(config.RESEARCHER_WEB_ENABLED)
    if not use_web or not artifacts:
        return []

    tool = web_tool or WebAccessTool()
    results: List[Dict[str, str]] = []
    seen_urls: set[str] = set()

    for item in list(artifacts)[:max_lookups]:
        eco = str(item.get("ecosystem") or "").strip().lower()
        name = str(item.get("name") or "").strip()
        declared = str(item.get("version") or "").strip()
        if not eco or not name:
            continue
        major_match = re.match(r"^(\d+)(?:\.|$)", declared)
        target_major = major_match.group(1) if major_match else ""

        lookup: Optional[Dict[str, str]] = None
        try:
            if eco == "gradle_plugin":
                lookup = _lookup_gradle_plugin(name, web_tool=tool, target_major=target_major)
            elif eco == "maven" and ":" in name:
                gid, aid = name.split(":", 1)
                lookup = _lookup_maven_metadata_xml(
                    gid, aid, web_tool=tool, target_major=target_major
                )
            elif eco in _REGISTRY_HANDLERS:
                lookup = _lookup_registry_release(eco, name, web_tool=tool)
        except Exception:
            lookup = None

        if not lookup or not lookup.get("version"):
            continue
        reg_url = lookup.get("url", "")
        if not reg_url or not is_authoritative_url(reg_url) or reg_url in seen_urls:
            continue
        seen_urls.add(reg_url)

        same_major = lookup.get("same_major_version", "")
        latest = lookup["version"]
        ver_parts: List[str] = []
        if declared:
            ver_parts.append(f"declared: {declared}")
        if same_major and same_major != latest:
            ver_parts.append(f"latest {target_major}.x: {same_major}")
        ver_parts.append(f"latest: {latest}")
        title = f"{name} ({eco} registry — {', '.join(ver_parts)})"
        results.append(
            _build_source_entry(
                title=title,
                url=reg_url,
                technology=normalize_tech_key(name),
                version=same_major or latest,
                release_date=lookup.get("release_date", ""),
            )
        )

    return results
