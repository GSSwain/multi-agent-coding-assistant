"""Web lookups may only contact allowlisted websites. No real requests are made here.

``eval/web_lookup`` checks the same lookups against the real websites.
"""

import unittest
from typing import Callable, List

import httpx

from swainiti.agents.research_registry import search_authoritative_sources
from swainiti.tools.web_access import _MAX_REDIRECTS, WebAccessTool

PYPI_URL = "https://pypi.org/pypi/fastapi/json"
PYPI_BODY = {
    "info": {"version": "9.8.7"},
    "urls": [{"upload_time_iso_8601": "2026-05-04T10:00:00Z"}],
}


class TestWebLookupAllowlist(unittest.TestCase):
    def make_tool(self, handler: Callable[[httpx.Request], httpx.Response]) -> WebAccessTool:
        """Return a tool whose requests are recorded in ``self.requested``."""
        self.requested: List[str] = []

        def record(request: httpx.Request) -> httpx.Response:
            self.requested.append(str(request.url))
            return handler(request)

        client = httpx.Client(transport=httpx.MockTransport(record))
        self.addCleanup(client.close)
        return WebAccessTool(interactive=False, http_client=client)

    def test_addresses_off_the_allowlist_are_never_requested(self):
        for url in (
            "https://unknown.example/pypi/fastapi/json",
            "https://pypi.org.unknown.example/pypi/fastapi/json",
            "https://notpypi.org/pypi/fastapi/json",
            "https://pypi.org@unknown.example/pypi/fastapi/json",
            "https://unknown.example/?next=https://pypi.org/",
            "http://pypi.org/pypi/fastapi/json",
            "https://127.0.0.1/pypi/fastapi/json",
            "https://[::1]/pypi/fastapi/json",
            "file:///pypi.org/fastapi",
        ):
            with self.subTest(url=url):
                tool = self.make_tool(lambda _req: httpx.Response(200, json=PYPI_BODY))
                with self.assertRaises(ValueError):
                    tool.fetch_json(url)
                self.assertEqual(self.requested, [])

    def test_redirects_off_the_allowlist_are_not_followed(self):
        for target in (
            "https://unknown.example/fastapi",
            "https://pypi.org.unknown.example/fastapi",
            "//unknown.example/fastapi",
            "http://pypi.org/pypi/fastapi/json",
            "https://127.0.0.1/fastapi",
            "https://10.0.0.1/fastapi",
            "https://169.254.169.254/latest/meta-data/",
        ):
            with self.subTest(target=target):
                tool = self.make_tool(
                    lambda _req, to=target: httpx.Response(302, headers={"location": to})
                )
                with self.assertRaises(ValueError):
                    tool.fetch_json(PYPI_URL)
                self.assertEqual(self.requested, [PYPI_URL])

    def test_redirect_loop_stops(self):
        tool = self.make_tool(lambda _req: httpx.Response(302, headers={"location": PYPI_URL}))
        self.assertIsNone(tool.fetch_json(PYPI_URL))
        self.assertEqual(len(self.requested), _MAX_REDIRECTS + 1)

    def test_lookup_returns_the_version_from_an_allowlisted_website(self):
        tool = self.make_tool(lambda _req: httpx.Response(200, json=PYPI_BODY))
        sources = search_authoritative_sources("FastAPI service", web_enabled=True, web_tool=tool)
        self.assertIn(PYPI_URL, self.requested)
        found = [src for src in sources if src["url"] == PYPI_URL]
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["version"], "9.8.7")
        self.assertEqual(found[0]["release_date"], "2026-05-04")

    def test_failed_lookup_keeps_the_documentation_link_without_a_version(self):
        def timeout(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectTimeout("timed out", request=request)

        for name, handler in (
            ("not found", lambda _req: httpx.Response(404)),
            ("server error", lambda _req: httpx.Response(500)),
            ("not JSON", lambda _req: httpx.Response(200, text="<html></html>")),
            ("missing version", lambda _req: httpx.Response(200, json={"info": {}})),
            ("timeout", timeout),
        ):
            with self.subTest(name):
                tool = self.make_tool(handler)
                sources = search_authoritative_sources(
                    "FastAPI service", web_enabled=True, web_tool=tool
                )
                self.assertIn(PYPI_URL, self.requested)
                self.assertTrue(sources)
                self.assertEqual([src for src in sources if src.get("version")], [])

    def test_no_requests_when_web_lookups_are_off(self):
        tool = self.make_tool(lambda _req: httpx.Response(200, json=PYPI_BODY))
        sources = search_authoritative_sources("FastAPI service", web_enabled=False, web_tool=tool)
        self.assertEqual(self.requested, [])
        self.assertTrue(sources)


if __name__ == "__main__":
    unittest.main()
