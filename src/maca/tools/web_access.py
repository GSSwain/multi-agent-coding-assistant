"""Permission-gated open-source web access tool for MACA agents.

Uses ``httpx`` (Encode, BSD-3-Clause) for safe HTTP fetching with manual
redirect-hop validation and Microsoft ``markitdown`` (MIT) for converting
official documentation pages into clean LLM-ready Markdown.

Every outbound request MUST pass two mandatory gates on the initial URL and on
every HTTP redirect hop:
1. ``is_authoritative_url(url)`` — strict HTTPS + curated official/authoritative domains.
2. ``ensure_website_permission(url)`` — strong user approval persisted to
   ``~/.maca/permissions.json`` (``approved_websites``).
"""

import io
import json
import re
import urllib.parse
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Tuple

import httpx

from maca import maca_config as config
from maca.permissions import ensure_website_permission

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
        "static.rust-lang.org",
        "crates.io",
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
_USER_AGENT = "MACA-WebAccessTool/1.0 (+https://github.com/GSSwain/multi-agent-coding-assistant)"


@dataclass(frozen=True)
class WebPageResult:
    """Structured Markdown representation of a fetched authoritative web page."""

    url: str
    domain: str
    title: str
    markdown: str
    content_type: str = "text/html"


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

    def _authorize_url(self, url: str) -> bool:
        """Enforce both authoritative allowlist and persistent user website permission."""
        if not is_authoritative_url(url):
            raise ValueError(f"Blocked non-authoritative URL: {url}")
        return ensure_website_permission(
            url,
            permissions_file=self.permissions_file,
            prompt_fn=self.prompt_fn,
            interactive=self.interactive,
        )

    def _safe_get(
        self,
        url: str,
        *,
        accept: str = "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
        max_bytes: Optional[int] = None,
    ) -> Optional[Tuple[str, bytes, str]]:
        """Perform a GET request validating allowlist + permission on every redirect hop."""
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
                if not self._authorize_url(current_url):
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

    def fetch_markdown(self, url: str, *, max_chars: int = 4000) -> Optional[WebPageResult]:
        """Fetch an authoritative, user-approved web page and convert it to clean Markdown."""
        fetched = self._safe_get(url)
        if fetched is None:
            return None
        final_url, raw_bytes, content_type = fetched
        title, markdown = convert_bytes_to_markdown(
            raw_bytes, url=final_url, content_type=content_type
        )
        if max_chars > 0 and len(markdown) > max_chars:
            markdown = markdown[:max_chars].rstrip() + "\n\n[... truncated ...]"
        domain = (urllib.parse.urlparse(final_url).hostname or "").lower()
        return WebPageResult(
            url=final_url,
            domain=domain,
            title=title or domain,
            markdown=markdown,
            content_type=content_type,
        )
