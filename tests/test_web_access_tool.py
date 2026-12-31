import tempfile
import unittest
from pathlib import Path

import httpx

from swainiti.tools.web_access import WebAccessTool, convert_bytes_to_markdown


class TestWebAccessTool(unittest.TestCase):
    def test_blocks_non_authoritative_url_before_prompt_or_http(self):
        with tempfile.TemporaryDirectory() as tmp:
            perm_file = Path(tmp) / "permissions.json"
            prompts = []
            requests = []

            def handler(req: httpx.Request) -> httpx.Response:
                requests.append(str(req.url))
                return httpx.Response(200, text="<html><body>bad</body></html>")

            client = httpx.Client(transport=httpx.MockTransport(handler))
            try:
                tool = WebAccessTool(
                    permissions_file=str(perm_file),
                    prompt_fn=lambda q: prompts.append(q) or "y",
                    http_client=client,
                )
                with self.assertRaises(ValueError):
                    tool.fetch_markdown("https://medium.com/random-post")
                self.assertEqual(prompts, [])
                self.assertEqual(requests, [])
            finally:
                client.close()

    def test_fetch_markdown_uses_markitdown_without_prompt_for_official_docs(self):
        with tempfile.TemporaryDirectory() as tmp:
            perm_file = Path(tmp) / "permissions.json"
            prompts = []
            sample_html = (
                "<!doctype html><html><head><title>Python Docs</title></head>"
                "<body><h1>Python 3.13</h1><p>Use <code>pathlib.Path</code> for paths.</p>"
                "</body></html>"
            )

            def handler(_req: httpx.Request) -> httpx.Response:
                return httpx.Response(
                    200,
                    content=sample_html.encode("utf-8"),
                    headers={"content-type": "text/html; charset=utf-8"},
                )

            client = httpx.Client(transport=httpx.MockTransport(handler))
            try:
                tool = WebAccessTool(
                    permissions_file=str(perm_file),
                    prompt_fn=lambda q: prompts.append(q) or "n",
                    interactive=False,
                    http_client=client,
                )
                page = tool.fetch_markdown("https://docs.python.org/3/library/pathlib.html")
                self.assertIsNotNone(page)
                assert page is not None
                self.assertEqual(page.domain, "docs.python.org")
                self.assertIn("Python 3.13", page.markdown)
                self.assertIn("pathlib.Path", page.markdown)
                self.assertEqual(prompts, [])
            finally:
                client.close()

    def test_redirect_to_non_authoritative_host_is_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            perm_file = Path(tmp) / "permissions.json"

            def handler(req: httpx.Request) -> httpx.Response:
                if "docs.python.org" in str(req.url):
                    return httpx.Response(
                        302, headers={"location": "https://evil-untrusted-blog.example/phish"}
                    )
                return httpx.Response(200, text="should never be reached")

            client = httpx.Client(transport=httpx.MockTransport(handler))
            try:
                tool = WebAccessTool(
                    permissions_file=str(perm_file),
                    prompt_fn=lambda _q: "y",
                    http_client=client,
                )
                with self.assertRaises(ValueError):
                    tool.fetch_markdown("https://docs.python.org/3/redirect")
            finally:
                client.close()

    def test_redirect_between_authoritative_hosts_succeeds_without_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            perm_file = Path(tmp) / "permissions.json"
            prompted_hosts = []

            def prompt_fn(question: str) -> str:
                prompted_hosts.append(question)
                return "n"

            def handler(req: httpx.Request) -> httpx.Response:
                if req.url.host == "spring.io":
                    return httpx.Response(
                        301, headers={"location": "https://docs.spring.io/spring-boot/"}
                    )
                return httpx.Response(200, text="<html><body>Docs</body></html>")

            client = httpx.Client(transport=httpx.MockTransport(handler))
            try:
                tool = WebAccessTool(
                    permissions_file=str(perm_file),
                    prompt_fn=prompt_fn,
                    interactive=False,
                    http_client=client,
                )
                result = tool.fetch_markdown("https://spring.io/projects/spring-boot")
                self.assertIsNotNone(result)
                assert result is not None
                self.assertEqual(result.domain, "docs.spring.io")
                self.assertEqual(prompted_hosts, [])
            finally:
                client.close()

    def test_convert_bytes_to_markdown_handles_html(self):
        html = (
            b"<html><head><title>Guide</title></head><body><h2>Intro</h2><p>Hello</p></body></html>"
        )
        _title, md = convert_bytes_to_markdown(html, url="https://docs.python.org/3/")
        self.assertIn("Intro", md)
        self.assertIn("Hello", md)

    def test_rust_authoritative_domains_and_catalog(self):
        from swainiti.agents.research_registry import _TECH_CATALOG, _identify_technologies
        from swainiti.tools.web_access import is_authoritative_url

        for url in (
            "https://docs.rs/axum/latest/axum/",
            "https://rust-lang.org/",
            "https://www.rust-lang.org/tools/install",
            "https://rust-lang.github.io/rustup/overrides.html",
            "https://rustup.rs/",
            "https://tokio.rs/tokio/tutorial",
            "https://serde.rs/derive.html",
            "https://actix.rs/docs/",
            "https://rocket.rs/guide/",
        ):
            self.assertTrue(is_authoritative_url(url), f"Expected authoritative URL: {url}")

        self.assertEqual(_TECH_CATALOG["axum"][2], "https://docs.rs/axum")
        self.assertIn("tokio", _TECH_CATALOG)
        self.assertIn("serde", _TECH_CATALOG)
        self.assertIn("tower-http", _TECH_CATALOG)
        self.assertIn("uuid", _TECH_CATALOG)

        query = (
            "Create a Rust REST API with Axum, Tokio, Serde, and tower-http.\n"
            "- Project Root Layout: Place all project files (e.g. pom.xml, build.gradle.kts, "
            "gradlew, package.json, pyproject.toml, src/...) directly at the root."
        )
        detected = _identify_technologies(query, {"project_type": "greenfield"})
        self.assertIn("rust", detected)
        self.assertIn("axum", detected)
        self.assertIn("tokio", detected)
        self.assertIn("serde", detected)
        self.assertIn("tower-http", detected)
        self.assertNotIn("gradle", detected)


if __name__ == "__main__":
    unittest.main()
