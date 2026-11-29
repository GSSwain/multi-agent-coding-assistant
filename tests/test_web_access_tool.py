import tempfile
import unittest
from pathlib import Path

import httpx

from maca.permissions import has_website_permission
from maca.tools.web_access import WebAccessTool, convert_bytes_to_markdown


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

    def test_fetch_markdown_uses_markitdown_and_persists_website_approval(self):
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
                    prompt_fn=lambda q: prompts.append(q) or "y",
                    http_client=client,
                )
                page = tool.fetch_markdown("https://docs.python.org/3/library/pathlib.html")
                self.assertIsNotNone(page)
                assert page is not None
                self.assertEqual(page.domain, "docs.python.org")
                self.assertIn("Python 3.13", page.markdown)
                self.assertIn("pathlib.Path", page.markdown)
                self.assertEqual(len(prompts), 1)
                self.assertTrue(has_website_permission("docs.python.org", str(perm_file)))

                # Second request to same approved domain must NOT prompt again
                page2 = tool.fetch_markdown("https://docs.python.org/3/library/json.html")
                self.assertIsNotNone(page2)
                self.assertEqual(len(prompts), 1)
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

    def test_redirect_to_unapproved_authoritative_host_prompts_for_new_host(self):
        with tempfile.TemporaryDirectory() as tmp:
            perm_file = Path(tmp) / "permissions.json"
            prompted_hosts = []

            def prompt_fn(question: str) -> str:
                prompted_hosts.append(question)
                # Approve spring.io, deny docs.spring.io
                return "y" if "'spring.io'" in question else "n"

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
                    http_client=client,
                )
                result = tool.fetch_markdown("https://spring.io/projects/spring-boot")
                self.assertIsNone(result)
                self.assertEqual(len(prompted_hosts), 2)
                self.assertTrue(has_website_permission("spring.io", str(perm_file)))
                self.assertFalse(has_website_permission("docs.spring.io", str(perm_file)))
            finally:
                client.close()

    def test_convert_bytes_to_markdown_handles_html(self):
        html = (
            b"<html><head><title>Guide</title></head><body><h2>Intro</h2><p>Hello</p></body></html>"
        )
        _title, md = convert_bytes_to_markdown(html, url="https://docs.python.org/3/")
        self.assertIn("Intro", md)
        self.assertIn("Hello", md)


if __name__ == "__main__":
    unittest.main()
