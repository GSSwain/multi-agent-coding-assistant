"""Tests for Researcher Google Search official-documentation discovery & URL following (#105)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from typing import Any, List
from unittest import mock

import httpx

from swainiti import swainiti_config as config
from swainiti.agents.researcher import ResearcherAgent
from swainiti.knowledge_store import load_knowledge
from swainiti.tools.web_access import (
    WebAccessTool,
    build_official_docs_search_query,
    is_blocked_third_party_domain,
    is_safe_public_https_url,
    score_official_doc_url,
)


class _StubModelClient:
    def __init__(self, reply: str = "- Grounded recommendation citing official docs."):
        self.reply = reply
        self.prompts: List[str] = []

    def generate(self, prompt: str, system_instruction: str = "", **kwargs: Any) -> str:
        self.prompts.append(prompt)
        return self.reply


class TestGoogleDocsSearchSecurityAndRanking(unittest.TestCase):
    def test_is_safe_public_https_url_blocks_ssrf_and_insecure_urls(self):
        for bad in (
            "",
            "http://docs.python.org/3/",
            "https://localhost/docs",
            "https://127.0.0.1/docs",
            "https://10.0.0.5/docs",
            "https://192.168.1.10/docs",
            "https://169.254.169.254/latest/meta-data/",
            "https://[::1]/docs",
            "https://service.internal/docs",
            "https://printer.local/docs",
            "https://user:pass@duckdb.org/docs/",
            "ftp://duckdb.org/docs/",
        ):
            self.assertFalse(is_safe_public_https_url(bad), f"Expected blocked URL: {bad}")

        for good in (
            "https://duckdb.org/docs/api/python/overview",
            "https://docs.spring.io/spring-boot/reference/",
            "https://htmx.org/docs/",
        ):
            self.assertTrue(is_safe_public_https_url(good), f"Expected safe URL: {good}")

    def test_blocked_third_party_and_official_scoring(self):
        for blocked in (
            "stackoverflow.com",
            "medium.com",
            "blog.medium.com",
            "dev.to",
            "www.w3schools.com",
            "www.geeksforgeeks.org",
            "www.baeldung.com",
            "reddit.com",
        ):
            self.assertTrue(is_blocked_third_party_domain(blocked), msg=blocked)

        # Allowlisted official domain scores highest
        ok_auth, score_auth = score_official_doc_url(
            "https://docs.spring.io/spring-boot/reference/web/servlet.html",
            tech_terms=["spring boot"],
        )
        self.assertTrue(ok_auth)
        self.assertGreaterEqual(score_auth, 110.0)

        # Newly discovered uncatalogued official docs pass when domain matches tech
        ok_duck, score_duck = score_official_doc_url(
            "https://duckdb.org/docs/api/python/overview",
            tech_terms=["duckdb"],
            title="DuckDB Python API Documentation",
        )
        self.assertTrue(ok_duck)
        self.assertGreaterEqual(score_duck, 60.0)

        ok_htmx, _ = score_official_doc_url(
            "https://htmx.org/docs/",
            tech_terms=["htmx"],
            title="htmx Documentation",
        )
        self.assertTrue(ok_htmx)

        # Third-party blog/forum fails even if title mentions the tech
        ok_so, score_so = score_official_doc_url(
            "https://stackoverflow.com/questions/123/duckdb",
            tech_terms=["duckdb"],
            title="DuckDB official docs question",
        )
        self.assertFalse(ok_so)
        self.assertEqual(score_so, 0.0)

        # Unrelated random site without tech affinity fails
        ok_rand, _ = score_official_doc_url(
            "https://random-unrelated-site.com/articles/123",
            tech_terms=["duckdb"],
            title="Random article",
        )
        self.assertFalse(ok_rand)

    def test_build_official_docs_search_query(self):
        q = build_official_docs_search_query("DuckDB parquet streaming", tech_terms=["duckdb"])
        self.assertIn("DuckDB parquet streaming", q)
        self.assertIn("official documentation", q.lower())

        q2 = build_official_docs_search_query(
            "Spring Boot WebClient retry", tech_terms=["spring boot"]
        )
        self.assertIn("spring boot", q2.lower())
        self.assertIn("official documentation", q2.lower())


class TestWebAccessToolGoogleSearch(unittest.TestCase):
    def test_custom_search_api_filters_ranks_and_follows_allowlisted_and_new_official_docs(self):
        hosts_seen: List[str] = []

        def handler(req: httpx.Request) -> httpx.Response:
            host = req.url.host
            hosts_seen.append(host)
            if host == "www.googleapis.com" and req.url.path == "/customsearch/v1":
                return httpx.Response(
                    200,
                    json={
                        "items": [
                            {
                                "title": "DuckDB Tutorial on Medium",
                                "link": "https://medium.com/@someone/duckdb-intro",
                                "snippet": "A blog post",
                            },
                            {
                                "title": "DuckDB StackOverflow",
                                "link": "https://stackoverflow.com/questions/999/duckdb",
                                "snippet": "Q&A",
                            },
                            {
                                "title": "DuckDB Official Python API Documentation",
                                "link": "https://duckdb.org/docs/api/python/overview",
                                "snippet": "Official DuckDB Python client guide.",
                            },
                            {
                                "title": "Private IP trap",
                                "link": "https://127.0.0.1/duckdb/docs",
                                "snippet": "SSRF attempt",
                            },
                        ]
                    },
                )
            if str(req.url) == "https://duckdb.org/docs/api/python/overview":
                html = (
                    "<html><head><title>DuckDB Python API</title></head>"
                    "<body><h1>DuckDB Python API</h1>"
                    "<p>Use <code>duckdb.connect()</code> and <code>rel.df()</code>.</p>"
                    "</body></html>"
                )
                return httpx.Response(
                    200,
                    content=html.encode("utf-8"),
                    headers={"content-type": "text/html; charset=utf-8"},
                )
            return httpx.Response(404)

        client = httpx.Client(transport=httpx.MockTransport(handler))
        try:
            tool = WebAccessTool(http_client=client)
            results, pages = tool.search_and_follow_official_docs(
                "DuckDB Python API",
                tech_terms=["duckdb"],
                api_key="fake-cse-key",
                cx="fake-cx",
                gemini_api_key="",
            )
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].url, "https://duckdb.org/docs/api/python/overview")
            self.assertEqual(results[0].provider, "google_custom_search")
            self.assertEqual(len(pages), 1)
            self.assertEqual(pages[0].domain, "duckdb.org")
            self.assertIn("duckdb.connect()", pages[0].markdown)
            # Medium, StackOverflow, and 127.0.0.1 were never fetched
            self.assertNotIn("medium.com", hosts_seen)
            self.assertNotIn("stackoverflow.com", hosts_seen)
            self.assertNotIn("127.0.0.1", hosts_seen)
        finally:
            client.close()

    def test_discovered_official_redirect_to_blocked_or_ssrf_host_is_rejected(self):
        def handler(req: httpx.Request) -> httpx.Response:
            if req.url.host == "www.googleapis.com" and req.url.path == "/customsearch/v1":
                return httpx.Response(
                    200,
                    json={
                        "items": [
                            {
                                "title": "DuckDB Docs",
                                "link": "https://duckdb.org/docs/redirect",
                                "snippet": "Redirect test",
                            }
                        ]
                    },
                )
            if str(req.url) == "https://duckdb.org/docs/redirect":
                return httpx.Response(
                    302, headers={"location": "https://169.254.169.254/latest/meta-data/"}
                )
            return httpx.Response(200, text="should never reach")

        client = httpx.Client(transport=httpx.MockTransport(handler))
        try:
            tool = WebAccessTool(http_client=client)
            results, pages = tool.search_and_follow_official_docs(
                "DuckDB Docs",
                tech_terms=["duckdb"],
                api_key="fake-key",
                cx="fake-cx",
                gemini_api_key="",
            )
            self.assertEqual(len(results), 1)
            self.assertEqual(pages, [])
        finally:
            client.close()

    def test_gemini_google_grounding_fallback_resolves_redirect_and_follows_docs(self):
        def handler(req: httpx.Request) -> httpx.Response:
            host = req.url.host
            url = str(req.url)
            if host == "generativelanguage.googleapis.com":
                payload = json.loads(req.content.decode("utf-8"))
                self.assertEqual(payload["tools"], [{"google_search": {}}])
                return httpx.Response(
                    200,
                    json={
                        "candidates": [
                            {
                                "groundingMetadata": {
                                    "groundingChunks": [
                                        {
                                            "web": {
                                                "uri": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/abc",
                                                "title": "Spring Boot WebClient Reference",
                                            }
                                        }
                                    ]
                                }
                            }
                        ]
                    },
                )
            if host == "vertexaisearch.cloud.google.com":
                return httpx.Response(
                    302,
                    headers={
                        "location": "https://docs.spring.io/spring-framework/reference/web/webflux-webclient.html"
                    },
                )
            if (
                url
                == "https://docs.spring.io/spring-framework/reference/web/webflux-webclient.html"
            ):
                return httpx.Response(
                    200,
                    content=b"<html><head><title>WebClient</title></head><body><h1>Spring WebClient</h1><p>Use WebClient.builder().</p></body></html>",
                    headers={"content-type": "text/html"},
                )
            return httpx.Response(404)

        client = httpx.Client(transport=httpx.MockTransport(handler))
        try:
            tool = WebAccessTool(http_client=client)
            results, pages = tool.search_and_follow_official_docs(
                "Spring Boot WebClient configuration",
                tech_terms=["spring boot", "spring"],
                api_key="",
                cx="",
                gemini_api_key="fake-gemini-key",
            )
            self.assertEqual(len(results), 1)
            self.assertTrue(results[0].is_authoritative)
            self.assertEqual(results[0].provider, "gemini_google_search")
            self.assertEqual(len(pages), 1)
            self.assertIn("WebClient.builder()", pages[0].markdown)
        finally:
            client.close()

    def test_graceful_empty_return_when_unconfigured(self):
        tool = WebAccessTool()
        results, pages = tool.search_and_follow_official_docs(
            "Polars LazyFrame",
            tech_terms=["polars"],
            api_key="",
            cx="",
            gemini_api_key="",
        )
        self.assertEqual(results, [])
        self.assertEqual(pages, [])


class TestResearcherAgentGoogleDocsIntegration(unittest.TestCase):
    def test_research_discovers_follows_traces_and_injects_excerpts_for_uncatalogued_tech(self):
        with tempfile.TemporaryDirectory() as tmpdir:

            def handler(req: httpx.Request) -> httpx.Response:
                url = str(req.url)
                if req.url.host == "www.googleapis.com" and req.url.path == "/customsearch/v1":
                    return httpx.Response(
                        200,
                        json={
                            "items": [
                                {
                                    "title": "HTMX Official Documentation",
                                    "link": "https://htmx.org/docs/",
                                    "snippet": "htmx documentation",
                                }
                            ]
                        },
                    )
                if url == "https://htmx.org/docs/":
                    return httpx.Response(
                        200,
                        content=(
                            b"<html><head><title>htmx Docs</title></head>"
                            b"<body><h1>htmx</h1><p>Use hx-get and hx-swap attributes.</p></body></html>"
                        ),
                        headers={"content-type": "text/html"},
                    )
                return httpx.Response(404)

            http_client = httpx.Client(transport=httpx.MockTransport(handler))
            stub_llm = _StubModelClient("Use hx-get and hx-swap per https://htmx.org/docs/.")
            try:
                web_tool = WebAccessTool(http_client=http_client)
                researcher = ResearcherAgent(
                    stub_llm,
                    repo_path=tmpdir,
                    web_tool=web_tool,
                    knowledge_dir=os.path.join(tmpdir, "knowledge"),
                )
                with (
                    mock.patch.object(config, "get_google_search_api_key", return_value="cse-key"),
                    mock.patch.object(config, "get_google_search_cx", return_value="cse-cx"),
                    mock.patch.object(config, "RESEARCHER_GOOGLE_SEARCH_ENABLED", True),
                ):
                    trace = researcher.research(
                        query="How to use HTMX hx-swap out of band updates?",
                        caller_agent="Coder",
                        stage="code",
                        task_name="htmx-demo",
                        web_enabled=True,
                    )

                urls = [s.get("url") for s in trace.sources]
                self.assertIn("https://htmx.org/docs/", urls)
                # Followed markdown excerpt is fed into the Researcher LLM prompt
                self.assertTrue(stub_llm.prompts)
                self.assertIn("hx-get and hx-swap", stub_llm.prompts[0])
                # Trace file persisted on disk with Google Search metadata
                trace_file = os.path.join(tmpdir, ".swainiti", "htmx-demo", "research_trace.json")
                self.assertTrue(os.path.exists(trace_file))
                with open(trace_file, "r", encoding="utf-8") as fh:
                    trace_data = json.load(fh)
                self.assertIn("https://htmx.org/docs/", json.dumps(trace_data))
            finally:
                http_client.close()

    def test_get_or_refresh_knowledge_caches_discovered_official_docs_url(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            kdir = os.path.join(tmpdir, "knowledge")
            search_calls = {"count": 0}

            def handler(req: httpx.Request) -> httpx.Response:
                url = str(req.url)
                if req.url.host == "www.googleapis.com" and req.url.path == "/customsearch/v1":
                    search_calls["count"] += 1
                    return httpx.Response(
                        200,
                        json={
                            "items": [
                                {
                                    "title": "DuckDB Documentation",
                                    "link": "https://duckdb.org/docs/",
                                    "snippet": "Official DuckDB docs",
                                }
                            ]
                        },
                    )
                if url == "https://duckdb.org/docs/":
                    return httpx.Response(
                        200,
                        content=b"<html><head><title>DuckDB Docs</title></head><body><h1>DuckDB</h1><p>In-process SQL OLAP.</p></body></html>",
                        headers={"content-type": "text/html"},
                    )
                return httpx.Response(404)

            http_client = httpx.Client(transport=httpx.MockTransport(handler))
            try:
                researcher = ResearcherAgent(
                    _StubModelClient(),
                    repo_path=tmpdir,
                    web_tool=WebAccessTool(http_client=http_client),
                    knowledge_dir=kdir,
                )
                with (
                    mock.patch.object(config, "get_google_search_api_key", return_value="cse-key"),
                    mock.patch.object(config, "get_google_search_cx", return_value="cse-cx"),
                    mock.patch.object(config, "RESEARCHER_GOOGLE_SEARCH_ENABLED", True),
                ):
                    entry1, hit1 = researcher.get_or_refresh_knowledge(
                        "duckdb",
                        web_enabled=True,
                        registry_spec=None,
                    )
                    self.assertFalse(hit1)
                    self.assertEqual(search_calls["count"], 1)
                    self.assertTrue(
                        any(
                            s.get("url") == "https://duckdb.org/docs/"
                            for s in entry1.official_sources
                        )
                    )

                    # Second call hits fresh knowledge cache without re-searching Google
                    entry2, hit2 = researcher.get_or_refresh_knowledge(
                        "duckdb",
                        web_enabled=True,
                        registry_spec=None,
                    )
                    self.assertTrue(hit2)
                    self.assertEqual(search_calls["count"], 1)
                    cached = load_knowledge("duckdb", knowledge_dir=kdir)
                    self.assertIsNotNone(cached)
                    assert cached is not None
                    self.assertEqual(entry2.official_sources, cached.official_sources)
            finally:
                http_client.close()


if __name__ == "__main__":
    unittest.main()
