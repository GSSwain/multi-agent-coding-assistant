"""Authoritative open-source web access tool for Swainiti agents.

Uses ``httpx`` (Encode, BSD-3-Clause) for safe HTTP fetching with manual
redirect-hop validation and Microsoft ``markitdown`` (MIT) for converting
official documentation pages into clean LLM-ready Markdown.

Every outbound request MUST pass ``is_authoritative_url(url)`` (strict HTTPS +
curated official/authoritative vendor docs and primary package registries) on
the initial URL and on every HTTP redirect hop. Allowlisted official sources
are read automatically without interactive permission prompts.
"""

import io
import ipaddress
import json
import re
import urllib.parse
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

import httpx

from swainiti import swainiti_config as config
from swainiti.security.injection import sanitize_untrusted_text

# Strict allowlist of official vendor documentation and primary package registries.
AUTHORITATIVE_DOMAINS: FrozenSet[str] = frozenset(
    {
        # Cross-ecosystem official release lifecycle & VCS APIs
        "endoflife.date",
        "api.github.com",
        "github.com",
        # Python ecosystem
        "docs.python.org",
        "www.python.org",
        "peps.python.org",
        "pypi.org",
        "packaging.python.org",
        "fastapi.tiangolo.com",
        "docs.djangoproject.com",
        "flask.palletsprojects.com",
        "docs.pydantic.dev",
        "docs.pytest.org",
        "litestar.dev",
        # Java / JVM / Kotlin / Scala ecosystem
        "spring.io",
        "docs.spring.io",
        "start.spring.io",
        "docs.oracle.com",
        "openjdk.org",
        "api.adoptium.net",
        "adoptium.net",
        "gradle.org",
        "docs.gradle.org",
        "plugins.gradle.org",
        "services.gradle.org",
        "maven.apache.org",
        "search.maven.org",
        "repo1.maven.org",
        "kotlinlang.org",
        "ktor.io",
        "quarkus.io",
        "micronaut.io",
        "scala-lang.org",
        # JavaScript / TypeScript / Web / Node / Bun / Deno
        "nodejs.org",
        "react.dev",
        "nextjs.org",
        "typescriptlang.org",
        "developer.mozilla.org",
        "registry.npmjs.org",
        "vitejs.dev",
        "angular.dev",
        "vuejs.org",
        "nuxt.com",
        "svelte.dev",
        "kit.svelte.dev",
        "astro.build",
        "nestjs.com",
        "docs.nestjs.com",
        "fastify.dev",
        "expressjs.com",
        "hono.dev",
        "bun.sh",
        "deno.com",
        "docs.deno.com",
        # Go / Rust / Zig
        "go.dev",
        "pkg.go.dev",
        "proxy.golang.org",
        "doc.rust-lang.org",
        "rust-lang.org",
        "www.rust-lang.org",
        "rust-lang.github.io",
        "static.rust-lang.org",
        "rustup.rs",
        "crates.io",
        "docs.rs",
        "tokio.rs",
        "serde.rs",
        "actix.rs",
        "rocket.rs",
        "ziglang.org",
        # .NET / C#
        "dotnet.microsoft.com",
        "api.nuget.org",
        "nuget.org",
        # Ruby
        "ruby-lang.org",
        "rubygems.org",
        "rubyonrails.org",
        "guides.rubyonrails.org",
        # PHP
        "php.net",
        "repo.packagist.org",
        "packagist.org",
        "laravel.com",
        "symfony.com",
        # Elixir / Erlang
        "elixir-lang.org",
        "hex.pm",
        "hexdocs.pm",
        # Swift / Dart / Flutter
        "swift.org",
        "vapor.codes",
        "dart.dev",
        "flutter.dev",
        "pub.dev",
        # Cloud / Databases / Containers
        "kubernetes.io",
        "docs.docker.com",
        "postgresql.org",
        "www.postgresql.org",
        "redis.io",
        "developer.hashicorp.com",
        "cloud.google.com",
        "docs.aws.amazon.com",
        "learn.microsoft.com",
    }
)

_MAX_REDIRECTS = 5
_DEFAULT_MAX_BYTES = 512 * 1024
_USER_AGENT = (
    "Swainiti-WebAccessTool/1.0 (+https://github.com/GSSwain/multi-agent-coding-assistant)"
)
_GOOGLE_CUSTOM_SEARCH_ENDPOINT = "https://www.googleapis.com/customsearch/v1"
_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
_GOOGLE_GROUNDING_REDIRECT_HOSTS: FrozenSet[str] = frozenset(
    {
        "vertexaisearch.cloud.google.com",
        "www.google.com",
        "google.com",
    }
)

# Non-official blogs, Q&A forums, tutorials, and SEO aggregators rejected when
# following Google Search results for official documentation.
BLOCKED_THIRD_PARTY_DOMAINS: FrozenSet[str] = frozenset(
    {
        "stackoverflow.com",
        "stackexchange.com",
        "superuser.com",
        "serverfault.com",
        "medium.com",
        "towardsdatascience.com",
        "dev.to",
        "hashnode.dev",
        "hackernoon.com",
        "substack.com",
        "reddit.com",
        "quora.com",
        "geeksforgeeks.org",
        "w3schools.com",
        "tutorialspoint.com",
        "javatpoint.com",
        "programiz.com",
        "baeldung.com",
        "freecodecamp.org",
        "digitalocean.com",
        "dzone.com",
        "youtube.com",
        "youtu.be",
        "facebook.com",
        "twitter.com",
        "x.com",
        "linkedin.com",
        "pinterest.com",
        "instagram.com",
        "tiktok.com",
        "wikipedia.org",
        "g2.com",
        "capterra.com",
        "alternativeto.net",
        "slant.co",
        "stackshare.io",
        "news.ycombinator.com",
        "lobste.rs",
        "gist.github.com",
        "codepen.io",
        "jsfiddle.net",
        "replit.com",
        "udemy.com",
        "coursera.org",
        "codecademy.com",
        "pluralsight.com",
    }
)

_OFFICIAL_DOC_SUBDOMAINS: FrozenSet[str] = frozenset(
    {
        "docs",
        "doc",
        "developer",
        "developers",
        "dev",
        "api",
        "guide",
        "guides",
        "reference",
        "manual",
        "learn",
        "book",
        "handbook",
        "wiki",
    }
)
_OFFICIAL_DOC_PATH_PREFIXES: Tuple[str, ...] = (
    "/docs",
    "/doc",
    "/documentation",
    "/guide",
    "/guides",
    "/reference",
    "/manual",
    "/api",
    "/learn",
    "/getting-started",
    "/quickstart",
    "/handbook",
)
_GENERIC_TECH_STOPWORDS: FrozenSet[str] = frozenset(
    {
        "api",
        "app",
        "build",
        "cli",
        "code",
        "config",
        "create",
        "data",
        "dev",
        "doc",
        "docs",
        "documentation",
        "error",
        "example",
        "examples",
        "fix",
        "framework",
        "guide",
        "help",
        "how",
        "http",
        "json",
        "latest",
        "lib",
        "library",
        "manual",
        "official",
        "package",
        "project",
        "reference",
        "rest",
        "server",
        "service",
        "setup",
        "spec",
        "test",
        "testing",
        "tool",
        "tutorial",
        "use",
        "using",
        "version",
        "web",
    }
)


@dataclass(frozen=True)
class WebPageResult:
    """Structured Markdown representation of a fetched authoritative web page."""

    url: str
    domain: str
    title: str
    markdown: str
    content_type: str = "text/html"


@dataclass(frozen=True)
class GoogleSearchResult:
    """Single Google Search candidate for official technology documentation."""

    title: str
    url: str
    domain: str
    snippet: str = ""
    is_authoritative: bool = False
    official_score: float = 0.0
    provider: str = "google_custom_search"


def is_safe_public_https_url(url: str) -> bool:
    """Return True strictly for public HTTPS URLs (blocks SSRF/local/private IPs & credentials)."""
    if not isinstance(url, str) or not url.strip():
        return False
    try:
        parsed = urllib.parse.urlparse(url.strip())
    except ValueError:
        return False
    if parsed.scheme.lower() != "https":
        return False
    if parsed.username or parsed.password:
        return False
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host or "." not in host:
        return False
    if host in {"localhost", "localhost.localdomain", "metadata.google.internal"} or host.endswith(
        (".local", ".internal", ".localhost", ".lan", ".home", ".arpa")
    ):
        return False
    try:
        ip = ipaddress.ip_address(host)
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            return False
    except ValueError:
        pass
    return True


def is_blocked_third_party_domain(host: str) -> bool:
    """Return True if ``host`` belongs to a known third-party blog, forum, Q&A, or aggregator."""
    clean = (host or "").lower().rstrip(".")
    if not clean:
        return True
    if clean in BLOCKED_THIRD_PARTY_DOMAINS:
        return True
    return any(clean.endswith(f".{blocked}") for blocked in BLOCKED_THIRD_PARTY_DOMAINS)


def _normalize_tech_tokens(tech_terms: Sequence[str]) -> List[str]:
    tokens: List[str] = []
    for raw in tech_terms:
        cleaned = str(raw or "").strip().lower()
        if not cleaned:
            continue
        compact = re.sub(r"[^a-z0-9]+", "", cleaned)
        if len(compact) >= 3 and compact not in _GENERIC_TECH_STOPWORDS and compact not in tokens:
            tokens.append(compact)
        for part in re.split(r"[^a-z0-9]+", cleaned):
            if len(part) >= 3 and part not in _GENERIC_TECH_STOPWORDS and part not in tokens:
                tokens.append(part)
    return tokens


def score_official_doc_url(
    url: str,
    *,
    tech_terms: Sequence[str] = (),
    title: str = "",
) -> Tuple[bool, float]:
    """Evaluate whether ``url`` is an official documentation candidate and compute a ranking score.

    Returns ``(is_official_candidate, score)``:
    - Allowlisted authoritative domains always pass with score >= 100.
    - Blocked third-party blogs/forums/aggregators or unsafe URLs always fail (False, 0.0).
    - Non-allowlisted public HTTPS URLs pass only when they exhibit strong official
      documentation signals (domain affinity with the requested technology/framework,
      official doc subdomain/path, and clean non-aggregator host).
    """
    if not is_safe_public_https_url(url):
        return False, 0.0
    parsed = urllib.parse.urlparse(url.strip())
    host = (parsed.hostname or "").lower().rstrip(".")
    path = (parsed.path or "").lower()
    if is_blocked_third_party_domain(host):
        return False, 0.0

    has_doc_path = any(
        path == pref or path.startswith(f"{pref}/") for pref in _OFFICIAL_DOC_PATH_PREFIXES
    )
    labels = [lbl for lbl in host.split(".") if lbl]
    first_label = labels[0] if labels else ""
    has_doc_subdomain = first_label in _OFFICIAL_DOC_SUBDOMAINS

    if is_authoritative_url(url):
        score = 100.0
        if has_doc_path:
            score += 15.0
        if has_doc_subdomain:
            score += 10.0
        if host.endswith(".github.io"):
            score -= 5.0
        return True, score

    tokens = _normalize_tech_tokens(tech_terms)
    host_compact = re.sub(r"[^a-z0-9]+", "", host)
    title_l = (title or "").lower()
    host_matches_tech = any(tok in host_compact for tok in tokens) if tokens else False
    path_matches_tech = any(tok in path for tok in tokens) if tokens else False
    title_matches_official = any(
        kw in title_l
        for kw in ("official", "documentation", "docs", "reference", "guide", "manual")
    )

    score = 0.0
    if host_matches_tech:
        score += 45.0
    if has_doc_subdomain:
        score += 20.0
    if has_doc_path:
        score += 18.0
    if path_matches_tech:
        score += 10.0
    if title_matches_official:
        score += 8.0
    if host.endswith((".org", ".dev", ".io", ".rs", ".net", ".edu", ".gov")):
        score += 6.0

    # Require host affinity with the requested tech (or strong official doc subdomain+path+tech match)
    is_official = (
        host_matches_tech
        and (has_doc_path or has_doc_subdomain or title_matches_official or len(labels) <= 3)
    ) or (has_doc_subdomain and has_doc_path and path_matches_tech)
    return (is_official and score >= 45.0), (score if is_official else 0.0)


def build_official_docs_search_query(query: str, tech_terms: Sequence[str] = ()) -> str:
    """Build a focused Google Search query targeting official documentation pages."""
    clean_q = " ".join(str(query or "").split()).strip()
    if len(clean_q) > 160:
        clean_q = clean_q[:160].rsplit(" ", 1)[0].strip()
    missing_terms = [
        str(t).strip()
        for t in tech_terms
        if str(t).strip() and str(t).strip().lower() not in clean_q.lower()
    ][:3]
    parts = [clean_q] if clean_q else []
    if missing_terms:
        parts.insert(0, " ".join(missing_terms))
    combined = " ".join(p for p in parts if p).strip()
    if not combined:
        return "official documentation"
    if "official" not in combined.lower() and "documentation" not in combined.lower():
        combined = f"{combined} official documentation"
    return combined[:220]


def is_authoritative_url(url: str) -> bool:
    """Return True strictly when ``url`` is HTTPS and belongs to an allowlisted official domain."""
    if not is_safe_public_https_url(url):
        return False
    parsed = urllib.parse.urlparse(url.strip())
    host = (parsed.hostname or "").lower().rstrip(".")
    if host in AUTHORITATIVE_DOMAINS:
        return True
    return any(host.endswith(f".{domain}") for domain in AUTHORITATIVE_DOMAINS)


class _FallbackHtmlTextExtractor(HTMLParser):
    """Lightweight stdlib HTML-to-text fallback used only when markitdown is unavailable."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: List[str] = []
        self.text_parts: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        tag_l = tag.lower()
        if tag_l in ("script", "style", "noscript", "nav", "footer"):
            self._skip_depth += 1
        elif tag_l == "title":
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l in ("script", "style", "noscript", "nav", "footer") and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag_l == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        stripped = data.strip()
        if not stripped:
            return
        if self._in_title:
            self.title_parts.append(stripped)
        else:
            self.text_parts.append(stripped)


def _guess_extension(url: str, content_type: str) -> str:
    ct = content_type.split(";", 1)[0].strip().lower()
    if "html" in ct:
        return ".html"
    if "json" in ct:
        return ".json"
    if "markdown" in ct:
        return ".md"
    if "pdf" in ct:
        return ".pdf"
    if "xml" in ct:
        return ".xml"
    path = urllib.parse.urlparse(url).path.lower()
    for ext in (".html", ".htm", ".md", ".json", ".txt", ".pdf"):
        if path.endswith(ext):
            return ext
    return ".html"


def convert_bytes_to_markdown(
    content: bytes,
    *,
    url: str,
    content_type: str = "text/html",
) -> Tuple[str, str]:
    """Convert raw HTTP response bytes to ``(title, markdown)`` using Microsoft ``markitdown``.

    Falls back cleanly to a lightweight stdlib HTML extractor on Python 3.9 or if
    ``markitdown`` is not installed.
    """
    ext = _guess_extension(url, content_type)
    mimetype = content_type.split(";", 1)[0].strip().lower() or "text/html"
    try:
        from markitdown import MarkItDown, StreamInfo

        converter = MarkItDown()
        result = converter.convert_stream(
            io.BytesIO(content),
            stream_info=StreamInfo(extension=ext, mimetype=mimetype, url=url),
        )
        title = str(getattr(result, "title", "") or "").strip()
        markdown = str(getattr(result, "markdown", "") or getattr(result, "text_content", "") or "")
        if markdown.strip():
            return title, markdown.strip()
    except Exception:
        pass

    decoded = content.decode("utf-8", errors="replace")
    if "html" in mimetype or ext in (".html", ".htm"):
        extractor = _FallbackHtmlTextExtractor()
        extractor.feed(decoded)
        title = " ".join(extractor.title_parts).strip()
        text = re.sub(r"\n{3,}", "\n\n", "\n".join(extractor.text_parts)).strip()
        return title, text
    return "", decoded.strip()


class WebAccessTool:
    """Permission-gated web access tool backed by ``httpx`` and Microsoft ``markitdown``."""

    def __init__(
        self,
        *,
        timeout: Optional[float] = None,
        max_bytes: int = _DEFAULT_MAX_BYTES,
        permissions_file: Optional[str] = None,
        prompt_fn: Optional[Callable[[str], str]] = None,
        interactive: Optional[bool] = None,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        self.timeout = (
            float(timeout)
            if timeout is not None
            else float(getattr(config, "RESEARCHER_HTTP_TIMEOUT_SECONDS", 5.0))
        )
        self.max_bytes = max(1024, int(max_bytes))
        self.permissions_file = permissions_file
        self.prompt_fn = prompt_fn
        self.interactive = interactive
        self._http_client = http_client

    def _authorize_url(
        self,
        url: str,
        *,
        allow_discovered_official: bool = False,
        tech_terms: Sequence[str] = (),
        title: str = "",
    ) -> bool:
        """Enforce strict HTTPS authoritative-domain (or verified official-doc) checks."""
        if is_authoritative_url(url):
            return True
        if allow_discovered_official:
            is_official, _ = score_official_doc_url(url, tech_terms=tech_terms, title=title)
            if is_official:
                return True
        raise ValueError(f"Blocked non-authoritative URL: {url}")

    def _safe_get(
        self,
        url: str,
        *,
        accept: str = "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
        max_bytes: Optional[int] = None,
        allow_discovered_official: bool = False,
        tech_terms: Sequence[str] = (),
        title: str = "",
    ) -> Optional[Tuple[str, bytes, str]]:
        """Perform a GET request validating URL trust & SSRF safety on every redirect hop."""
        current_url = url.strip()
        headers = {"Accept": accept, "User-Agent": _USER_AGENT}
        byte_limit = self.max_bytes if max_bytes is None else max(1024, int(max_bytes))

        owns_client = self._http_client is None
        client = (
            self._http_client
            if self._http_client is not None
            else httpx.Client(timeout=self.timeout, follow_redirects=False)
        )
        try:
            for _ in range(_MAX_REDIRECTS + 1):
                if not self._authorize_url(
                    current_url,
                    allow_discovered_official=allow_discovered_official,
                    tech_terms=tech_terms,
                    title=title,
                ):
                    return None
                try:
                    resp = client.get(current_url, headers=headers)
                except (httpx.HTTPError, OSError, TimeoutError):
                    return None

                if resp.status_code in (301, 302, 303, 307, 308):
                    location = resp.headers.get("location", "").strip()
                    if not location:
                        return None
                    current_url = urllib.parse.urljoin(current_url, location)
                    continue

                if resp.status_code != 200:
                    return None

                raw_bytes = resp.content[:byte_limit]
                content_type = resp.headers.get("content-type", "text/html")
                return current_url, raw_bytes, content_type
            return None
        finally:
            if owns_client:
                client.close()

    def fetch_text(
        self,
        url: str,
        *,
        accept: str = "application/xml,text/xml,text/plain;q=0.9,*/*;q=0.8",
    ) -> Optional[str]:
        """Fetch raw UTF-8 text/XML strictly from an authoritative, approved HTTPS URL."""
        fetched = self._safe_get(url, accept=accept, max_bytes=max(self.max_bytes, 2 * 1024 * 1024))
        if fetched is None:
            return None
        _, raw_bytes, _ = fetched
        return raw_bytes.decode("utf-8", errors="replace")

    def fetch_json_any(self, url: str) -> Any:
        """Fetch parsed JSON (dict or list) strictly from an authoritative, approved HTTPS URL."""
        # Official package registries (PyPI, Packagist, Node dist index) can exceed 512 KB
        fetched = self._safe_get(
            url, accept="application/json", max_bytes=max(self.max_bytes, 4 * 1024 * 1024)
        )
        if fetched is None:
            return None
        _, raw_bytes, _ = fetched
        try:
            return json.loads(raw_bytes.decode("utf-8", errors="replace"))
        except ValueError:
            return None

    def fetch_json(self, url: str) -> Optional[Dict[str, Any]]:
        """Fetch JSON object strictly from an authoritative, user-approved HTTPS URL."""
        parsed = self.fetch_json_any(url)
        return parsed if isinstance(parsed, dict) else None

    def fetch_markdown(
        self,
        url: str,
        *,
        max_chars: int = 4000,
        allow_discovered_official: bool = False,
        tech_terms: Sequence[str] = (),
        title: str = "",
    ) -> Optional[WebPageResult]:
        """Fetch an authoritative (or verified official-doc) web page and convert to Markdown."""
        fetched = self._safe_get(
            url,
            allow_discovered_official=allow_discovered_official,
            tech_terms=tech_terms,
            title=title,
        )
        if fetched is None:
            return None
        final_url, raw_bytes, content_type = fetched
        parsed_title, markdown = convert_bytes_to_markdown(
            raw_bytes, url=final_url, content_type=content_type
        )
        markdown, _ = sanitize_untrusted_text(markdown)
        if max_chars > 0 and len(markdown) > max_chars:
            markdown = markdown[:max_chars].rstrip() + "\n\n[... truncated ...]"
        domain = (urllib.parse.urlparse(final_url).hostname or "").lower()
        return WebPageResult(
            url=final_url,
            domain=domain,
            title=parsed_title or title or domain,
            markdown=markdown,
            content_type=content_type,
        )

    def _resolve_grounding_redirect(self, client: httpx.Client, url: str) -> str:
        """Resolve Google grounding redirect hops safely to the final public HTTPS URL."""
        current = url.strip()
        for _ in range(_MAX_REDIRECTS):
            if not is_safe_public_https_url(current):
                return ""
            host = (urllib.parse.urlparse(current).hostname or "").lower().rstrip(".")
            if host not in _GOOGLE_GROUNDING_REDIRECT_HOSTS:
                return current
            try:
                resp = client.get(current, headers={"User-Agent": _USER_AGENT})
            except (httpx.HTTPError, OSError, TimeoutError):
                return ""
            if resp.status_code in (301, 302, 303, 307, 308):
                loc = resp.headers.get("location", "").strip()
                if not loc:
                    return ""
                current = urllib.parse.urljoin(current, loc)
                continue
            return current
        return ""

    def _search_via_google_custom_search(
        self,
        search_query: str,
        *,
        api_key: str,
        cx: str,
        num: int,
    ) -> List[Tuple[str, str, str]]:
        """Query Google Programmable Search JSON API and return ``[(title, url, snippet)]``."""
        params = {
            "key": api_key,
            "cx": cx,
            "q": search_query,
            "num": str(min(max(1, num), 10)),
        }
        owns_client = self._http_client is None
        client = (
            self._http_client
            if self._http_client is not None
            else httpx.Client(timeout=self.timeout, follow_redirects=False)
        )
        try:
            resp = client.get(
                _GOOGLE_CUSTOM_SEARCH_ENDPOINT,
                params=params,
                headers={"Accept": "application/json", "User-Agent": _USER_AGENT},
            )
            if resp.status_code != 200:
                return []
            data = resp.json()
            if not isinstance(data, dict):
                return []
            out: List[Tuple[str, str, str]] = []
            for item in data.get("items") or []:
                if not isinstance(item, dict):
                    continue
                link = str(item.get("link") or "").strip()
                title = str(item.get("title") or "").strip()
                snippet = str(item.get("snippet") or "").strip()
                if link:
                    out.append((title, link, snippet))
            return out
        except (httpx.HTTPError, OSError, TimeoutError, ValueError):
            return []
        finally:
            if owns_client:
                client.close()

    def _search_via_gemini_google_grounding(
        self,
        search_query: str,
        *,
        gemini_api_key: str,
    ) -> List[Tuple[str, str, str]]:
        """Query Gemini API with native Google Search Grounding and extract grounded official URLs."""
        model = getattr(config, "GEMINI_MODEL", "gemini-4-hydrogen") or "gemini-4-hydrogen"
        url = f"{_GEMINI_API_BASE}/{model}:generateContent"
        body = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": (
                                f"Find the official documentation URLs for: {search_query}. "
                                "Focus strictly on official vendor/project documentation pages."
                            )
                        }
                    ],
                }
            ],
            "tools": [{"google_search": {}}],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 256},
        }
        owns_client = self._http_client is None
        client = (
            self._http_client
            if self._http_client is not None
            else httpx.Client(timeout=max(self.timeout, 15.0), follow_redirects=False)
        )
        try:
            resp = client.post(
                url,
                json=body,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": gemini_api_key,
                    "User-Agent": _USER_AGENT,
                },
            )
            if resp.status_code != 200:
                return []
            data = resp.json()
            if not isinstance(data, dict):
                return []
            candidates = data.get("candidates") or []
            if not candidates or not isinstance(candidates[0], dict):
                return []
            grounding = candidates[0].get("groundingMetadata") or {}
            chunks = grounding.get("groundingChunks") or []
            out: List[Tuple[str, str, str]] = []
            for chunk in chunks:
                if not isinstance(chunk, dict):
                    continue
                web = chunk.get("web")
                if not isinstance(web, dict):
                    continue
                raw_uri = str(web.get("uri") or "").strip()
                title = str(web.get("title") or "").strip()
                if not raw_uri:
                    continue
                resolved = self._resolve_grounding_redirect(client, raw_uri)
                if resolved:
                    out.append((title, resolved, ""))
            return out
        except (httpx.HTTPError, OSError, TimeoutError, ValueError):
            return []
        finally:
            if owns_client:
                client.close()

    def search_google_official_docs(
        self,
        query: str,
        *,
        tech_terms: Sequence[str] = (),
        max_results: Optional[int] = None,
        api_key: Optional[str] = None,
        cx: Optional[str] = None,
        gemini_api_key: Optional[str] = None,
    ) -> List[GoogleSearchResult]:
        """Search Google for official documentation URLs for any technology or framework.

        Uses Google Programmable Search JSON API when ``GOOGLE_SEARCH_API_KEY`` +
        ``GOOGLE_SEARCH_CX`` are configured, falling back to Gemini native Google
        Search Grounding when ``GEMINI_API_KEY`` is configured. Returns ranked
        official documentation candidates only (blocking blogs/forums/SSRF URLs).
        """
        eff_max = (
            max(1, int(max_results))
            if max_results is not None
            else int(getattr(config, "RESEARCHER_GOOGLE_SEARCH_MAX_RESULTS", 5))
        )
        search_query = build_official_docs_search_query(query, tech_terms=tech_terms)

        eff_cse_key = (
            api_key if api_key is not None else config.get_google_search_api_key()
        ).strip()
        eff_cx = (cx if cx is not None else config.get_google_search_cx()).strip()
        eff_gemini_key = (
            gemini_api_key if gemini_api_key is not None else config.get_gemini_api_key()
        ).strip()

        raw_hits: List[Tuple[str, str, str]] = []
        provider = ""
        if eff_cse_key and eff_cx:
            raw_hits = self._search_via_google_custom_search(
                search_query, api_key=eff_cse_key, cx=eff_cx, num=max(eff_max * 2, 8)
            )
            provider = "google_custom_search"
        if not raw_hits and eff_gemini_key:
            raw_hits = self._search_via_gemini_google_grounding(
                search_query, gemini_api_key=eff_gemini_key
            )
            provider = "gemini_google_search"

        if not raw_hits:
            return []

        ranked: List[GoogleSearchResult] = []
        seen_urls: set[str] = set()
        for title, link, snippet in raw_hits:
            clean_url = link.strip()
            if not clean_url or clean_url in seen_urls:
                continue
            is_official, score = score_official_doc_url(
                clean_url, tech_terms=tech_terms, title=title
            )
            if not is_official:
                continue
            seen_urls.add(clean_url)
            domain = (urllib.parse.urlparse(clean_url).hostname or "").lower().rstrip(".")
            ranked.append(
                GoogleSearchResult(
                    title=title or domain,
                    url=clean_url,
                    domain=domain,
                    snippet=snippet,
                    is_authoritative=is_authoritative_url(clean_url),
                    official_score=score,
                    provider=provider,
                )
            )

        ranked.sort(key=lambda item: (-item.official_score, item.url))
        return ranked[:eff_max]

    def search_and_follow_official_docs(
        self,
        query: str,
        *,
        tech_terms: Sequence[str] = (),
        max_results: Optional[int] = None,
        max_follow: Optional[int] = None,
        max_chars: int = 2500,
        api_key: Optional[str] = None,
        cx: Optional[str] = None,
        gemini_api_key: Optional[str] = None,
    ) -> Tuple[List[GoogleSearchResult], List[WebPageResult]]:
        """Search Google for official documentation and follow the top verified official URL(s)."""
        results = self.search_google_official_docs(
            query,
            tech_terms=tech_terms,
            max_results=max_results,
            api_key=api_key,
            cx=cx,
            gemini_api_key=gemini_api_key,
        )
        if not results:
            return [], []

        eff_follow = (
            max(1, int(max_follow))
            if max_follow is not None
            else int(getattr(config, "RESEARCHER_GOOGLE_SEARCH_MAX_FOLLOW", 2))
        )
        pages: List[WebPageResult] = []
        followed_urls: set[str] = set()
        for cand in results:
            if len(pages) >= eff_follow:
                break
            try:
                page = self.fetch_markdown(
                    cand.url,
                    max_chars=max_chars,
                    allow_discovered_official=True,
                    tech_terms=tech_terms,
                    title=cand.title,
                )
            except ValueError:
                continue
            if page is not None and page.markdown and page.url not in followed_urls:
                followed_urls.add(page.url)
                pages.append(page)

        return results, pages
