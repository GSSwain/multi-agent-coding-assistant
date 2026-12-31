"""Researcher Agent for authoritative web research, global knowledge caching, and stack analysis.

Any pipeline agent can consult ``ResearcherAgent`` directly point-to-point via
``BaseAgent.consult_researcher(...)`` without routing through the Orchestrator.
Web lookups are restricted strictly to official and authoritative domains and
cached globally under ``~/.swainiti/knowledge/`` with a 24-hour lazy refresh TTL.
"""

from __future__ import annotations

import functools
import re
import time
import urllib.parse
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, TypeVar, cast

from swainiti import swainiti_config as config
from swainiti.agents.base import BaseAgent, apply_grounding_policy
from swainiti.agents.research_registry import (
    _BOOTSTRAP_COMPANIONS,
    _ECOSYSTEM_BY_TECH,
    _TECH_CATALOG,
    AUTHORITATIVE_DOMAINS,
    VALID_REGISTRY_KINDS,
    _catalog_entry_for_tech,
    _extract_json_block,
    _identify_technologies,
    _lookup_registry_release,
    _lookup_registry_version,
    _lookup_specific_version_release_date,
    _parse_compatibility_json,
    _parse_examples_json,
    detect_repo_tech_stack,
    is_authoritative_url,
    lookup_manifest_artifacts,
    search_authoritative_sources,
)
from swainiti.context import get_active_task_context
from swainiti.knowledge_store import (
    KnowledgeEntry,
    is_knowledge_fresh,
    load_knowledge,
    normalize_tech_key,
    save_knowledge,
)
from swainiti.model_knowledge import (
    evaluate_model_tech_coverage,
    get_build_system_requirements,
    get_client_model_info,
    resolve_model_backend_and_name,
)
from swainiti.research_trace import A2AResearchTrace, record_research_trace
from swainiti.toolchain_probe import (
    extract_declared_artifacts,
    extract_manifest_files,
    format_local_toolchain_block,
    format_manifests_block,
    probe_local_toolchain,
)
from swainiti.tools.web_access import (
    WebAccessTool,
    build_official_docs_search_query,
    score_official_doc_url,
)

__all__ = [
    "AUTHORITATIVE_DOMAINS",
    "ResearcherAgent",
    "detect_repo_tech_stack",
    "is_authoritative_url",
    "search_authoritative_sources",
    "_TECH_CATALOG",
    "_lookup_registry_release",
    "_lookup_registry_version",
]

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


def _should_use_web(web_enabled: Optional[bool]) -> bool:
    if web_enabled is not None:
        return bool(web_enabled)
    return bool(config.RESEARCHER_WEB_ENABLED)


def _should_use_google_search(web_enabled: Optional[bool]) -> bool:
    return _should_use_web(web_enabled) and bool(
        getattr(config, "RESEARCHER_GOOGLE_SEARCH_ENABLED", True)
    )


def _extract_query_tech_terms(query: str, tech_stack: Optional[Dict[str, str]] = None) -> List[str]:
    """Extract catalogued and uncatalogued technology/framework terms for official-doc matching."""
    terms: List[str] = []

    def _add(raw: str) -> None:
        val = str(raw or "").strip()
        if not val:
            return
        low = val.lower()
        if len(low) < 2 or low in _COMMON_PROMPT_WORDS or low in {"greenfield", "unknown", "none"}:
            return
        if low not in {t.lower() for t in terms}:
            terms.append(val)

    for tech in _identify_technologies(query or "", tech_stack or {}):
        _add(tech)
    for k, v in (tech_stack or {}).items():
        _add(k)
        if isinstance(v, str) and len(v) <= 40:
            _add(v)
    for match in re.finditer(r"`([A-Za-z][A-Za-z0-9_.-]{1,40})`", query or ""):
        _add(match.group(1))
    for match in re.finditer(r"\b([A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+)\b", query or ""):
        _add(match.group(1))
    for match in re.finditer(
        r"\b([A-Z][A-Za-z0-9.+#]{2,32}|[a-z]+[A-Z][A-Za-z0-9]{1,32})\b", query or ""
    ):
        _add(match.group(1))
    for tok in re.findall(r"\b[a-z][a-z0-9_]{2,24}\b", (query or "").lower()):
        if tok not in _COMMON_PROMPT_WORDS and tok not in {
            "official",
            "documentation",
            "docs",
            "latest",
            "version",
            "versions",
            "best",
            "practices",
            "guide",
            "tutorial",
            "with",
            "using",
            "from",
            "that",
            "this",
            "what",
            "where",
            "when",
            "into",
            "about",
            "verification",
            "review",
            "standards",
            "spec",
            "plan",
            "error",
            "errors",
            "failed",
            "failing",
        }:
            _add(tok)
    return terms[:12]


def _is_mock_client(client: Any) -> bool:
    return client is None or (
        hasattr(client, "mock_calls") or "mock" in type(client).__name__.lower()
    )


def _normalize_build_slug(build_tool_raw: str) -> str:
    lowered = build_tool_raw.lower()
    if "gradle" in lowered:
        return "gradle"
    if "maven" in lowered:
        return "maven"
    return normalize_tech_key(build_tool_raw)


_F = TypeVar("_F", bound=Callable[..., Any])


def _track_research(label: str) -> Callable[[_F], _F]:
    """Record an agent run and nested non-overlapping attempt for Researcher entrypoints."""

    def _decorator(fn: _F) -> _F:
        @functools.wraps(fn)
        def _wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            self._record_agent_run()
            active_tc = get_active_task_context()
            if active_tc is None:
                return fn(self, *args, **kwargs)
            eff_label = (
                str(kwargs.get("stage") or "ad_hoc").strip() or "ad_hoc"
                if label == "__stage__"
                else label
            )
            with active_tc.track_attempt(f"research ({eff_label})", agent=self.name) as att:
                result = fn(self, *args, **kwargs)
                att.status = "completed"
                return result

        return cast(_F, _wrapper)

    return _decorator


class ResearcherAgent(BaseAgent):
    """Authoritative research agent consulted directly point-to-point by other agents."""

    _COMMON_PROMPT_WORDS = _COMMON_PROMPT_WORDS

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

    @contextmanager
    def _scoped_web_interactive(self, interactive: Optional[bool]) -> Iterator[None]:
        prev_interactive = getattr(self.web_tool, "interactive", None)
        if interactive is not None:
            self.web_tool.interactive = interactive
        try:
            yield
        finally:
            if interactive is not None:
                self.web_tool.interactive = prev_interactive

    def _build_system_instruction(self, *args: Any, **kwargs: Any) -> str:
        return apply_grounding_policy(
            "You are a Technical Researcher Agent in Swainiti. Other agents consult you directly "
            "point-to-point to verify technology versions, APIs, idioms, and best practices.\n\n"
            "STRICT RULES:\n"
            "1. Rely ONLY on official and authoritative sources (official docs, language specs, "
            "and primary registries such as PyPI, npm, Maven Central, crates.io, Go/Oracle/Spring/React docs).\n"
            "2. For greenfield projects, recommend current stable LTS versions and idiomatic layouts, "
            "including complete build tooling and wrapper scripts (e.g., gradlew for Gradle, mvnw for Maven).\n"
            "3. For existing repositories, strictly respect the detected tech stack and versions.\n"
            "4. When Local Host Toolchain versions and Active Build/Dependency Manifests are provided, "
            "align recommendations with the actual host binaries executing builds/tests: if a declared "
            "plugin or dependency is outdated or incompatible with the installed host build tool, "
            "recommend upgrading it to the latest compatible release shown in the registry findings "
            "(staying within the project's target major version line) rather than suggesting a host-tool downgrade.\n"
            "5. Be concise (5-8 bullet points max) and actionable so the calling agent can immediately apply your guidance."
        )

    def _build_prompt(
        self,
        query: str,
        caller_agent: str = "Agent",
        stage: str = "ad_hoc",
        tech_stack: Optional[Dict[str, str]] = None,
        sources: Optional[List[Dict[str, str]]] = None,
        context_summary: str = "",
        local_toolchain: Optional[Dict[str, str]] = None,
        active_manifests: Optional[Dict[str, str]] = None,
    ) -> str:
        stack_str = (
            "\n".join(f"- {k}: {v}" for k, v in (tech_stack or {}).items())
            or "- greenfield (no existing manifests detected)"
        )
        toolchain_block = format_local_toolchain_block(local_toolchain or {})
        toolchain_str = f"\n\n{toolchain_block}" if toolchain_block else ""
        manifests_block = format_manifests_block(active_manifests or {})
        manifests_str = f"\n\n{manifests_block}" if manifests_block else ""
        sources_str = ""
        excerpts: List[str] = []
        if sources:
            lines = []
            for src in sources:
                ver = f" [latest: {src['version']}]" if src.get("version") else ""
                rel = f" (released: {src['release_date']})" if src.get("release_date") else ""
                via = f" [via {src['discovered_via']}]" if src.get("discovered_via") else ""
                lines.append(
                    f"- {src.get('title', 'Official')}{ver}{rel}{via}: {src.get('url', '')}"
                )
                excerpt = str(src.get("excerpt") or "").strip()
                if excerpt:
                    excerpts.append(
                        f"### {src.get('title', 'Official Doc')} ({src.get('url', '')})\n{excerpt[:1800]}"
                    )
            sources_str = "\n\nAuthoritative Sources & Registry Findings:\n" + "\n".join(lines)
        excerpts_str = (
            "\n\nFollowed Official Documentation Excerpts:\n" + "\n\n".join(excerpts[:3])
            if excerpts
            else ""
        )
        ctx_str = (
            f"\n\nCaller Context:\n{context_summary.strip()}" if context_summary.strip() else ""
        )
        return (
            f"Calling Agent: {caller_agent} (Stage: {stage})\n"
            f"Research Question / Task:\n{query}\n\n"
            f"Detected Repository Tech Stack:\n{stack_str}"
            f"{toolchain_str}"
            f"{manifests_str}"
            f"{sources_str}"
            f"{excerpts_str}"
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
        system_instruction = apply_grounding_policy(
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

    @classmethod
    def _has_unmatched_tech_candidates(
        cls, task_description: str, already_matched: List[str]
    ) -> bool:
        """Return True when ``task_description`` mentions potential frameworks or build tools not yet matched."""
        matched_tokens: set = set()
        for item in already_matched:
            matched_tokens.add(item.lower())
            matched_tokens.update(re.split(r"[^a-z0-9]+", item.lower()))
        for tok in re.findall(r"[A-Za-z][A-Za-z0-9.#+\-]{1,}", task_description or ""):
            tok_l = tok.lower().strip(".-")
            if not tok_l or tok_l in cls._COMMON_PROMPT_WORDS or tok_l in matched_tokens:
                continue
            if normalize_tech_key(tok_l) in matched_tokens:
                continue
            return True
        return False

    def _discover_dynamic_tech_specs(
        self,
        task_description: str,
        *,
        already_matched: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Dynamically ask the researcher LLM to identify official registry specs for unlisted tech."""
        if _is_mock_client(self.model_client):
            return []
        already_str = (
            f"\nAlready identified (do NOT repeat these): {', '.join(already_matched)}"
            if already_matched
            else ""
        )
        system_instruction = apply_grounding_policy(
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
        parsed = _extract_json_block(raw, expect_list=True)
        if not isinstance(parsed, list):
            return []

        results: List[Dict[str, Any]] = []
        for item in parsed[:4]:
            if not isinstance(item, dict):
                continue
            tech = normalize_tech_key(str(item.get("technology") or ""))
            if not tech:
                continue
            kind = str(item.get("registry_kind") or "").strip().lower()
            pkg = str(item.get("package") or "").strip()
            docs_url = str(item.get("docs_url") or "").strip()
            spec: Optional[Tuple[str, str]] = (
                (kind, pkg) if (kind in VALID_REGISTRY_KINDS and pkg) else None
            )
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

    def _fetch_registry_and_doc_sources(
        self,
        *,
        effective_reg_spec: Optional[Tuple[str, str]],
        doc_title: str,
        effective_doc_url: str,
        use_web: bool,
        include_examples: bool,
        cached: Optional[KnowledgeEntry],
        tech_key: str = "",
    ) -> Tuple[str, str, str, Dict[str, Any], List[Dict[str, str]], str]:
        latest_version = cached.latest_version if cached else ""
        lts_version = cached.lts_version if cached else ""
        release_date = cached.release_date if cached else ""
        recommended_defaults: Dict[str, Any] = dict(cached.recommended_defaults) if cached else {}
        sources: List[Dict[str, str]] = []
        doc_excerpt = ""

        if use_web and effective_reg_spec is not None:
            reg_kind, reg_pkg = effective_reg_spec
            try:
                info = _lookup_registry_release(reg_kind, reg_pkg, web_tool=self.web_tool)
            except Exception:
                info = None
            if info and info.get("version"):
                latest_version = info["version"]
                lts_version = info.get("lts_version") or lts_version
                release_date = info.get("release_date") or release_date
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

        tech_terms = [t for t in (tech_key, doc_title) if t]
        if not effective_doc_url and cached and cached.official_sources:
            for cached_src in cached.official_sources:
                cand_url = str(cached_src.get("url") or "").strip()
                if cand_url and (
                    is_authoritative_url(cand_url)
                    or score_official_doc_url(cand_url, tech_terms=tech_terms)[0]
                ):
                    effective_doc_url = cand_url
                    break

        if effective_doc_url and (
            is_authoritative_url(effective_doc_url)
            or score_official_doc_url(effective_doc_url, tech_terms=tech_terms)[0]
        ):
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
                    page = self.web_tool.fetch_markdown(
                        effective_doc_url,
                        max_chars=2500,
                        allow_discovered_official=True,
                        tech_terms=tech_terms,
                        title=doc_title,
                    )
                    if page and page.markdown:
                        doc_excerpt = page.markdown[:2500]
                except Exception:
                    doc_excerpt = ""

        if _should_use_google_search(use_web) and (
            not effective_doc_url or (include_examples and not doc_excerpt)
        ):
            search_topic = doc_title or tech_key
            if search_topic:
                try:
                    search_results, followed_pages = self.web_tool.search_and_follow_official_docs(
                        f"{search_topic} official documentation",
                        tech_terms=tech_terms,
                        max_follow=1,
                        max_chars=2500,
                    )
                except Exception:
                    search_results, followed_pages = [], []
                seen = {str(s.get("url") or "") for s in sources}
                if followed_pages:
                    top_page = followed_pages[0]
                    if not doc_excerpt:
                        doc_excerpt = top_page.markdown[:2500]
                    if top_page.url not in seen:
                        seen.add(top_page.url)
                        sources.append(
                            {
                                "title": top_page.title or doc_title,
                                "url": top_page.url,
                                "domain": top_page.domain,
                                "discovered_via": "google_search",
                            }
                        )
                elif search_results:
                    top_hit = search_results[0]
                    if top_hit.url not in seen:
                        sources.append(
                            {
                                "title": top_hit.title or doc_title,
                                "url": top_hit.url,
                                "domain": top_hit.domain,
                                "discovered_via": top_hit.provider,
                            }
                        )

        return latest_version, lts_version, release_date, recommended_defaults, sources, doc_excerpt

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
        """Look up global ``~/.swainiti/knowledge/`` first; refresh lazily if missing or older than TTL."""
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
        use_web = _should_use_web(web_enabled)

        cached_has_version = bool(
            cached and (cached.latest_version or cached.lts_version or cached.official_sources)
        )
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

        if not use_web and cached is not None and (not include_examples or bool(cached.examples)):
            return cached, True

        display_name = display_name_override or (tech_key.strip() or norm_key)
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

        (
            latest_version,
            lts_version,
            release_date,
            recommended_defaults,
            sources,
            doc_excerpt,
        ) = self._fetch_registry_and_doc_sources(
            effective_reg_spec=effective_reg_spec,
            doc_title=doc_title,
            effective_doc_url=effective_doc_url,
            use_web=use_web,
            include_examples=include_examples,
            cached=cached,
            tech_key=norm_key,
        )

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
        has_discovered_docs = any(
            str(s.get("discovered_via") or "").strip() for s in entry.official_sources
        )
        has_useful_data = bool(
            latest_version
            or lts_version
            or examples
            or has_discovered_docs
            or not has_registry_spec
        )
        if has_useful_data and (use_web or include_examples or cached is None):
            try:
                save_knowledge(entry, knowledge_dir=self.knowledge_dir)
            except Exception:
                pass
        return entry, False

    @_track_research("bootstrap")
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
        """Look up global ``~/.swainiti/knowledge/`` first and refresh stale/missing entries for bootstrap."""
        start = time.monotonic()
        with self._scoped_web_interactive(interactive):
            expanded: List[str] = []
            dynamic_specs: Dict[str, Dict[str, Any]] = {}
            seen: set = set()
            for raw_key in _identify_technologies(task_description, {}):
                canonical = normalize_tech_key(raw_key)
                for comp in _BOOTSTRAP_COMPANIONS.get(canonical, [canonical]):
                    if comp not in seen:
                        seen.add(comp)
                        expanded.append(comp)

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
                (cache_hits if was_hit else refreshed).append(tech)

                ver_meta = {
                    k: v
                    for k, v in (
                        ("version", entry.latest_version),
                        ("lts_version", entry.lts_version),
                        ("release_date", entry.release_date),
                    )
                    if v
                }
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

        summary_lines = [entry.summary for entry in entries.values() if entry.summary]
        feedback = (
            "\n".join(f"- {line}" for line in summary_lines)
            if summary_lines
            else "- No specific framework matched in catalog; follow official vendor documentation."
        )
        bootstrap_backend, bootstrap_model = self.model_backend_info()
        trace = A2AResearchTrace.create(
            caller_agent=caller_agent,
            stage="bootstrap",
            model_backend=bootstrap_backend,
            model=bootstrap_model,
            query=f"Bootstrap global knowledge lookup & latest recommendations: {task_description}",
            tech_stack={"project_type": "greenfield", "technologies": ", ".join(expanded)},
            sources=official_sources,
            feedback=feedback,
            duration_ms=int((time.monotonic() - start) * 1000),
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

    def _build_chosen_versions(
        self,
        bootstrap_config: Dict[str, str],
        tech_context: Dict[str, Any],
        *,
        framework_slug: str,
        language_slug: str,
        use_web: bool,
    ) -> Dict[str, Dict[str, str]]:
        chosen_versions: Dict[str, Dict[str, str]] = {}
        existing_versions = tech_context.get("versions") or {}
        if isinstance(existing_versions, dict):
            for k, v in existing_versions.items():
                if isinstance(v, dict):
                    chosen_versions[normalize_tech_key(str(k))] = dict(v)

        def _record_chosen(slug: str, ver_val: str) -> None:
            clean_v = (ver_val or "").strip()
            if not slug or not clean_v or clean_v.lower() in ("latest", "latest lts"):
                return
            prev = dict(chosen_versions.get(slug, {}))
            prev_ver = str(prev.get("version") or prev.get("lts_version") or "").strip()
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
            elif k_l in ("language_version", "runtime_version", "sdk_version") and language_slug:
                _record_chosen(language_slug, str(val))
            elif k_l.endswith("_version"):
                prefix = normalize_tech_key(k_l[: -len("_version")])
                if prefix:
                    _record_chosen(prefix, str(val))
        return chosen_versions

    def _collect_web_compatibility_evidence(
        self,
        framework_slug: str,
        language_slug: str,
        build_slug: str,
        sources: List[Dict[str, str]],
    ) -> List[str]:
        web_evidence_lines: List[str] = []
        if framework_slug == "spring-boot":
            try:
                init_data = self.web_tool.fetch_json("https://start.spring.io/metadata/client")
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

        for slug in [s for s in (framework_slug, language_slug, build_slug) if s]:
            cat = _catalog_entry_for_tech(slug)
            if cat and is_authoritative_url(cat[2]):
                try:
                    page = self.web_tool.fetch_markdown(cat[2], max_chars=1200)
                    if page and page.markdown:
                        web_evidence_lines.append(f"[{cat[1]} ({cat[2]})]: {page.markdown[:600]}")
                except Exception:
                    pass
        return web_evidence_lines

    def _evaluate_compatibility_verdict(
        self,
        *,
        active_client: Any,
        checked_via: str,
        model_id: str,
        model_cutoff: Optional[str],
        bootstrap_config: Dict[str, str],
        chosen_versions: Dict[str, Dict[str, str]],
        web_evidence_lines: List[str],
    ) -> Optional[Dict[str, Any]]:
        if _is_mock_client(active_client):
            return None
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
        compat_system = apply_grounding_policy(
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
            f"Active Model: {model_id} (cutoff: {model_cutoff or 'unknown'})\n\n"
            f"User's Selected Stack & Previous Choices:\n{choices_summary}\n\n"
            f"Resolved Version Metadata:\n{versions_summary or '- none'}"
            f"{evidence_block}\n\n"
            "Verify compatibility across all chosen versions and recommend the exact compatible "
            "build tool/wrapper version (e.g. Gradle wrapper version, Maven version, Node/Python/SDK constraints). "
            "Output strictly valid JSON."
        )
        try:
            raw_verdict = self._generate(compat_prompt, compat_system)
            return _parse_compatibility_json(raw_verdict)
        except Exception:
            return None

    @_track_research("compat")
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
        """Verify user-selected versions & prior choices for model training coverage and compatibility."""
        start = time.monotonic()
        use_web = _should_use_web(web_enabled)
        active_client = model_client or self.model_client
        model_id, model_cutoff, is_local = get_client_model_info(active_client)

        framework_slug = normalize_tech_key(str(bootstrap_config.get("framework") or ""))
        language_slug = normalize_tech_key(str(bootstrap_config.get("language") or ""))
        build_slug = _normalize_build_slug(str(bootstrap_config.get("build_tool") or ""))

        with self._scoped_web_interactive(interactive):
            chosen_versions = self._build_chosen_versions(
                bootstrap_config,
                tech_context,
                framework_slug=framework_slug,
                language_slug=language_slug,
                use_web=use_web,
            )
            coverage = evaluate_model_tech_coverage(
                model_id=model_id,
                model_cutoff=model_cutoff,
                tech_versions=chosen_versions,
                is_local_model=is_local,
            )
            checked_via = "web_research" if coverage.needs_examples else "model"
            sources: List[Dict[str, str]] = list(tech_context.get("official_sources") or [])
            web_evidence_lines = (
                self._collect_web_compatibility_evidence(
                    framework_slug, language_slug, build_slug, sources
                )
                if checked_via == "web_research" and use_web
                else []
            )
            parsed_verdict = self._evaluate_compatibility_verdict(
                active_client=active_client,
                checked_via=checked_via,
                model_id=model_id,
                model_cutoff=coverage.model_knowledge_cutoff,
                bootstrap_config=bootstrap_config,
                chosen_versions=chosen_versions,
                web_evidence_lines=web_evidence_lines,
            )

            verdict = parsed_verdict if isinstance(parsed_verdict, dict) else {}
            compatible = bool(verdict.get("compatible", True))
            compat_build_ver = str(verdict.get("compatible_build_tool_version") or "").strip()
            if not compat_build_ver and build_slug and build_slug in chosen_versions:
                compat_build_ver = str(chosen_versions[build_slug].get("version") or "").strip()

            raw_issues = verdict.get("issues")
            issues = (
                [str(i).strip() for i in raw_issues if str(i).strip()]
                if isinstance(raw_issues, list)
                else []
            )
            raw_adj = verdict.get("recommended_adjustments")
            recommended_adjustments = (
                {str(k): str(v) for k, v in raw_adj.items() if str(k).strip() and str(v).strip()}
                if isinstance(raw_adj, dict)
                else {}
            )
            raw_notes = verdict.get("notes")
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

            compat_backend, compat_model = resolve_model_backend_and_name(active_client)
            trace = A2AResearchTrace.create(
                caller_agent="PlanningStage",
                stage="compatibility_check",
                model_backend=compat_backend,
                model=compat_model,
                query=f"Verify version compatibility & compatible build tool ({checked_via}): {bootstrap_config}",
                tech_stack={k: str(v) for k, v in bootstrap_config.items()},
                sources=sources,
                feedback="; ".join(issues or notes),
                duration_ms=int((time.monotonic() - start) * 1000),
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

    @_track_research("examples")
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
        with self._scoped_web_interactive(interactive):
            merged_roles: Dict[str, List[str]] = {
                role: [] for role in ("plan", "spec", "code", "tests", "verify", "review", "build")
            }
            seen_techs: set = set()
            for raw_tech in technologies[:4]:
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
                cached_ver = entry.latest_version or entry.lts_version
                if requested_ver and cached_ver and requested_ver != cached_ver:
                    ex = self._synthesize_version_examples(
                        tech_name=entry.display_name,
                        version=requested_ver,
                        sources=entry.official_sources,
                        build_requirements=entry.build_requirements,
                    )
                    if not ex:
                        ex = entry.examples or {}
                else:
                    ex = entry.examples or {}

                spec_ex = ex.get("spec") or ex.get("general") or ""
                code_ex = ex.get("code") or ex.get("general") or ""
                tests_ex = ex.get("tests") or ex.get("code") or ex.get("general") or ""
                review_ex = ex.get("review") or ex.get("general") or ""
                build_ex = ex.get("build") or (
                    "; ".join(entry.build_requirements) if entry.build_requirements else ""
                )

                role_entries = (
                    ("plan", spec_ex),
                    ("spec", spec_ex),
                    ("code", code_ex),
                    ("tests", tests_ex),
                    ("verify", review_ex),
                    ("review", review_ex),
                    ("build", build_ex),
                )
                for role, snippet in role_entries:
                    if snippet:
                        merged_roles[role].append(f"{header} {snippet}")

            return {role: "\n".join(parts) for role, parts in merged_roles.items() if parts}

    @_track_research("coverage")
    def evaluate_brownfield_coverage(
        self,
        tech_context: Dict[str, Any],
        *,
        model_client: Any = None,
        task_name: Optional[str] = None,
        web_enabled: Optional[bool] = None,
        ttl_hours: Optional[float] = None,
        interactive: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Evaluate active model training cutoff against detected brownfield versions.

        Strictly preserves every detected/pinned version in ``tech_context`` (never
        overriding with newer latest versions) while resolving release dates from
        ``~/.swainiti/knowledge/`` (with lazy 24h refresh when enabled) and official APIs.
        """
        start = time.monotonic()
        use_web = _should_use_web(web_enabled)
        active_client = model_client or self.model_client
        model_id, model_cutoff, is_local = get_client_model_info(active_client)

        enriched_versions: Dict[str, Dict[str, str]] = {}
        raw_versions = tech_context.get("versions") or {}
        if isinstance(raw_versions, dict):
            for slug, meta in raw_versions.items():
                if isinstance(meta, dict):
                    enriched_versions[normalize_tech_key(str(slug))] = dict(meta)

        sources: List[Dict[str, str]] = list(tech_context.get("official_sources") or [])
        seen_urls = {str(s.get("url", "")) for s in sources if isinstance(s, dict)}
        cache_hits: List[str] = []
        refreshed: List[str] = []

        with self._scoped_web_interactive(interactive):
            for slug, meta in list(enriched_versions.items()):
                detected_ver = str(meta.get("version") or "").strip()
                if not slug:
                    continue

                entry, was_cached = self.get_or_refresh_knowledge(
                    slug,
                    ttl_hours=ttl_hours,
                    web_enabled=use_web,
                    include_examples=False,
                )
                if was_cached:
                    cache_hits.append(slug)
                elif entry.latest_version or entry.lts_version or entry.release_date:
                    refreshed.append(slug)

                for src in entry.official_sources:
                    url = str(src.get("url") or "")
                    if url and url not in seen_urls:
                        seen_urls.add(url)
                        sources.append(dict(src))

                if not meta.get("release_date"):
                    cached_latest = (entry.latest_version or "").strip()
                    cached_lts = (entry.lts_version or "").strip()
                    if detected_ver and (
                        detected_ver == cached_latest or detected_ver == cached_lts
                    ):
                        if entry.release_date:
                            meta["release_date"] = entry.release_date
                    elif detected_ver and use_web:
                        cat = _catalog_entry_for_tech(slug)
                        reg_spec = cat[0] if (cat and cat[0]) else ("endoflife", slug)
                        try:
                            rel_date = _lookup_specific_version_release_date(
                                reg_spec[0], reg_spec[1], detected_ver, web_tool=self.web_tool
                            )
                        except Exception:
                            rel_date = ""
                        if rel_date:
                            meta["release_date"] = rel_date

                enriched_versions[slug] = meta

            coverage = evaluate_model_tech_coverage(
                model_id=model_id,
                model_cutoff=model_cutoff,
                tech_versions=enriched_versions,
                is_local_model=is_local,
            )

            bf_backend, bf_model = resolve_model_backend_and_name(active_client)
            trace = A2AResearchTrace.create(
                caller_agent="PlanningStage",
                stage="brownfield_discovery",
                model_backend=bf_backend,
                model=bf_model,
                query=(
                    "Brownfield tech-stack discovery & model cutoff check: "
                    + ", ".join(
                        f"{k}={v.get('version') or v.get('declared') or ''}"
                        for k, v in sorted(enriched_versions.items())
                    )
                ),
                tech_stack={
                    k: str(v.get("version") or v.get("declared") or "")
                    for k, v in enriched_versions.items()
                },
                sources=sources,
                feedback=coverage.reason,
                duration_ms=int((time.monotonic() - start) * 1000),
            )
            record_research_trace(self.repo_path, task_name, trace)

            return {
                "versions": enriched_versions,
                "model_coverage": coverage.to_dict(),
                "official_sources": sources,
                "cache_hits": cache_hits,
                "refreshed": refreshed,
                "trace_id": trace.trace_id,
            }

    def _collect_active_manifests(self, task_name: Optional[str]) -> Dict[str, str]:
        """Collect build/dependency manifests from workspace root and active task staging."""
        raw_files: Dict[str, str] = {}
        try:
            root = Path(self.repo_path)
            if root.is_dir():
                for candidate in (
                    "build.gradle.kts",
                    "build.gradle",
                    "settings.gradle.kts",
                    "settings.gradle",
                    "gradle/wrapper/gradle-wrapper.properties",
                    "pom.xml",
                    "pyproject.toml",
                    "requirements.txt",
                    "go.mod",
                    "package.json",
                    "Cargo.toml",
                    "composer.json",
                ):
                    p = root / candidate
                    if p.is_file():
                        raw_files[candidate] = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            pass

        if task_name:
            try:
                ws = self._workspace
                for rel in ws.list_staging_files(task_name):
                    base = Path(rel).name.lower()
                    if base in {
                        "build.gradle",
                        "build.gradle.kts",
                        "settings.gradle",
                        "settings.gradle.kts",
                        "gradle-wrapper.properties",
                        "pom.xml",
                        "pyproject.toml",
                        "requirements.txt",
                        "go.mod",
                        "package.json",
                        "cargo.toml",
                        "composer.json",
                    }:
                        content = ws.read_staging_file(task_name, rel)
                        if content and not content.startswith("Error reading staged file"):
                            raw_files[rel] = content
            except Exception:
                pass

        return extract_manifest_files(raw_files)

    @_track_research("__stage__")
    def research(
        self,
        query: str,
        *,
        caller_agent: str = "Agent",
        stage: str = "ad_hoc",
        context_summary: str = "",
        task_name: Optional[str] = None,
        model_backend: str = "unknown",
        model: str = "",
        web_enabled: Optional[bool] = None,
    ) -> A2AResearchTrace:
        """Execute authoritative research, persist A2A trace, and return structured trace."""
        start = time.monotonic()
        tech_stack = detect_repo_tech_stack(
            self.repo_path, allowed_directory=self.allowed_directory
        )
        active_manifests = self._collect_active_manifests(task_name)
        local_toolchain = probe_local_toolchain(
            [query, *tech_stack.keys(), *tech_stack.values(), *active_manifests.keys()]
        )
        sources = search_authoritative_sources(
            query=query,
            tech_stack=tech_stack,
            web_enabled=web_enabled,
            web_tool=self.web_tool,
        )
        if active_manifests:
            declared_artifacts = extract_declared_artifacts(active_manifests)
            manifest_sources = lookup_manifest_artifacts(
                declared_artifacts,
                web_enabled=web_enabled,
                web_tool=self.web_tool,
            )
            seen_urls = {str(s.get("url") or "") for s in sources}
            for item in manifest_sources:
                u = str(item.get("url") or "")
                if u and u not in seen_urls:
                    seen_urls.add(u)
                    sources.append(item)

        if _should_use_google_search(web_enabled):
            tech_terms = _extract_query_tech_terms(query, tech_stack)
            search_q = build_official_docs_search_query(query, tech_terms=tech_terms)
            try:
                g_results, g_pages = self.web_tool.search_and_follow_official_docs(
                    query,
                    tech_terms=tech_terms,
                )
            except Exception:
                g_results, g_pages = [], []
            seen_urls = {str(s.get("url") or "") for s in sources}
            provider_by_url = {r.url: r.provider for r in g_results}
            for page in g_pages:
                if page.url in seen_urls:
                    for existing in sources:
                        if str(existing.get("url") or "") == page.url and not existing.get(
                            "excerpt"
                        ):
                            existing["excerpt"] = page.markdown[:1800]
                            existing["followed"] = "true"
                    continue
                seen_urls.add(page.url)
                sources.append(
                    {
                        "title": page.title,
                        "url": page.url,
                        "domain": page.domain,
                        "discovered_via": provider_by_url.get(page.url, "google_search"),
                        "search_query": search_q,
                        "followed": "true",
                        "excerpt": page.markdown[:1800],
                    }
                )
            for hit in g_results:
                if hit.url in seen_urls:
                    continue
                seen_urls.add(hit.url)
                sources.append(
                    {
                        "title": hit.title,
                        "url": hit.url,
                        "domain": hit.domain,
                        "discovered_via": hit.provider,
                        "search_query": search_q,
                    }
                )

        feedback = self._generate(
            self._build_prompt(
                query=query,
                caller_agent=caller_agent,
                stage=stage,
                tech_stack=tech_stack,
                sources=sources,
                context_summary=context_summary,
                local_toolchain=local_toolchain,
                active_manifests=active_manifests,
            ),
            self._build_system_instruction(),
        )
        eff_backend = model_backend
        eff_model = model
        if eff_backend == "unknown" or not eff_model:
            inferred_backend, inferred_model = self.model_backend_info()
            if eff_backend == "unknown":
                eff_backend = inferred_backend
            if not eff_model:
                eff_model = inferred_model
        trace = A2AResearchTrace.create(
            caller_agent=caller_agent,
            stage=stage,
            model_backend=eff_backend,
            model=eff_model,
            query=query,
            tech_stack=tech_stack,
            sources=sources,
            feedback=feedback,
            duration_ms=int((time.monotonic() - start) * 1000),
        )
        record_research_trace(self.repo_path, task_name, trace)
        return trace

    def arbitrate_review_dispute(
        self,
        *,
        topic: str,
        finding: str,
        coder_reason: str,
        transcript: List[Dict[str, Any]],
        official_evidence: str = "",
        qa_evidence: str = "",
        tech_context: Optional[Dict[str, Any]] = None,
        task_name: Optional[str] = None,
    ) -> Any:
        """Act as authoritative tie-breaker after max Coder <-> Reviewer discussion rounds."""
        from swainiti.schemas import (
            ResearcherArbiterInput,
            ResearcherArbiterVerdict,
            parse_json_model,
        )

        self._record_agent_run()
        start = time.monotonic()
        tech_stack: Dict[str, str] = {}
        if isinstance(tech_context, dict):
            for key in ("language", "framework", "build_tool"):
                val = str(tech_context.get(key) or "").strip()
                if val:
                    tech_stack[key] = val

        sources = search_authoritative_sources(
            f"{topic} {finding} {coder_reason}",
            tech_stack=tech_stack or None,
            web_tool=self.web_tool,
        )
        source_urls = [str(s.get("url") or "").strip() for s in sources if s.get("url")]
        sources_block = "\n".join(
            f"- {s.get('title', 'Official Docs')}: {s.get('url', '')}" for s in sources[:8]
        )

        history_lines = "\n".join(
            f"- Round {t.get('round', 0)} ({t.get('speaker', '?')} | {t.get('stance', '')}): "
            f"{t.get('reasoning', '')}"
            for t in transcript
        )
        system_instruction = apply_grounding_policy(
            "You are the authoritative Technical Researcher Arbiter in Swainiti.\n"
            "Coder and Reviewer reached the maximum collaborative rounds on a disputed finding.\n"
            "RULES:\n"
            '1. Issue `conclusive: true` with `ruling: "WITHDRAW_FINDING"` ONLY when official '
            "documentation and/or passing compiler/QA proof clearly prove the Reviewer finding is wrong.\n"
            '2. Issue `conclusive: true` with `ruling: "UPHOLD_FINDING"` ONLY when official '
            "documentation or specs clearly prove the Coder must fix the code.\n"
            "3. If official sources are insufficient, ambiguous, or missing to decide with confidence, "
            'set `conclusive: false` and `ruling: "INCONCLUSIVE"` so Swainiti asks the user for help.\n'
            'Respond ONLY with JSON matching `{"conclusive": true|false, '
            '"ruling": "WITHDRAW_FINDING|UPHOLD_FINDING|INCONCLUSIVE", "summary": "...", '
            '"evidence_urls": [...], "recommended_action": "..."}`.'
        )
        prompt = (
            f"Disputed Topic: {topic}\n"
            f"Reviewer Finding: {finding}\n"
            f"Coder Rebuttal: {coder_reason}\n\n"
            f"Collaborative Discussion Transcript:\n{history_lines or '- none'}\n\n"
            + (f"Prior Official Evidence:\n{official_evidence}\n\n" if official_evidence else "")
            + (f"Authoritative Sources Found:\n{sources_block}\n\n" if sources_block else "")
            + (f"QA / Compiler Proof:\n{qa_evidence}\n\n" if qa_evidence else "")
            + "Return a strict JSON arbitration verdict."
        )
        arb_in = ResearcherArbiterInput(
            topic=topic,
            finding=finding,
            coder_reason=coder_reason,
            transcript=list(transcript),
            official_evidence=official_evidence,
            qa_evidence=qa_evidence,
        )
        parsed, raw = self._generate_structured(
            input_schema=ResearcherArbiterInput,
            output_schema=ResearcherArbiterVerdict,
            input_data=arb_in,
            system_instruction=system_instruction,
            rendered_prompt=prompt,
            phase="research",
        )
        verdict = parsed or parse_json_model(raw, ResearcherArbiterVerdict)
        if verdict is None:
            verdict = ResearcherArbiterVerdict(
                conclusive=False,
                ruling="INCONCLUSIVE",
                summary=(raw or "Researcher arbiter returned inconclusive output.").strip()[:400],
                evidence_urls=source_urls[:4],
            )
        elif not verdict.evidence_urls and source_urls:
            verdict.evidence_urls = source_urls[:4]
        if not verdict.conclusive:
            verdict.ruling = "INCONCLUSIVE"

        arb_backend, arb_model = resolve_model_backend_and_name(self.model_client)
        trace = A2AResearchTrace.create(
            caller_agent="ReviewRebuttal",
            stage="review_arbitration",
            model_backend=arb_backend,
            model=arb_model,
            query=f"Arbitrate review dispute on {topic}: {finding}",
            tech_stack=tech_stack,
            sources=sources,
            feedback=f"{verdict.ruling} (conclusive={verdict.conclusive}): {verdict.summary}",
            duration_ms=int((time.monotonic() - start) * 1000),
        )
        record_research_trace(self.repo_path, task_name, trace)
        return verdict
