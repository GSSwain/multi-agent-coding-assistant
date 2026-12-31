import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from swainiti import swainiti_config as config
from swainiti.agents.coder import SimpleCoderAgent
from swainiti.agents.researcher import (
    detect_repo_tech_stack,
    is_authoritative_url,
    search_authoritative_sources,
)
from swainiti.agents.reviewer import ReviewerAgent
from swainiti.agents.spec import SpecAgent
from swainiti.models.local_llm import LocalOllamaClient
from swainiti.permissions import (
    APPROVED_WEBSITES_ENV,
    PERMISSIONS_FILE_ENV,
    approve_website,
    ensure_website_permission,
    grant_workspace_permission,
    has_website_permission,
    has_workspace_permission,
    revoke_website_permission,
)
from swainiti.research_trace import load_research_traces


class _FakeCloudClient:
    """Simulated cloud LLM client (e.g. Gemini/Claude) for policy tests."""

    def __init__(self, reply: str = "cloud-response"):
        self.reply = reply
        self.calls = []

    def generate(self, prompt: str, system_instruction: str = "") -> str:
        self.calls.append((prompt, system_instruction))
        return self.reply


class TestAuthoritativeUrlFiltering(unittest.TestCase):
    def test_accepts_official_https_domains_and_subdomains(self):
        self.assertTrue(is_authoritative_url("https://docs.python.org/3/library/json.html"))
        self.assertTrue(is_authoritative_url("https://pypi.org/pypi/fastapi/json"))
        self.assertTrue(is_authoritative_url("https://docs.spring.io/spring-boot/"))
        self.assertTrue(is_authoritative_url("https://react.dev/reference/react"))
        self.assertTrue(is_authoritative_url("https://www.typescriptlang.org/docs/"))
        self.assertTrue(is_authoritative_url("https://registry.npmjs.org/react/latest"))

    def test_rejects_non_authoritative_or_insecure_urls(self):
        self.assertFalse(is_authoritative_url("http://docs.python.org/3/"))
        self.assertFalse(is_authoritative_url("https://medium.com/some-blog-post"))
        self.assertFalse(is_authoritative_url("https://stackoverflow.com/questions/123"))
        self.assertFalse(is_authoritative_url("https://localhost:8080/api"))
        self.assertFalse(is_authoritative_url("https://127.0.0.1/secret"))
        self.assertFalse(is_authoritative_url(""))


class TestWebsitePermissions(unittest.TestCase):
    def test_prompt_approve_persist_and_skip_reprompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            perm_file = root / "permissions.json"
            ws = root / "repo"
            ws.mkdir()

            # Existing workspace permission must be preserved when approving a website
            grant_workspace_permission(str(ws), str(perm_file))

            prompts = []

            def fake_prompt(q: str) -> str:
                prompts.append(q)
                return "y"

            url = "https://pypi.org/pypi/fastapi/json"
            self.assertTrue(
                ensure_website_permission(
                    url, permissions_file=str(perm_file), prompt_fn=fake_prompt
                )
            )
            self.assertEqual(len(prompts), 1)
            self.assertTrue(has_website_permission("pypi.org", str(perm_file)))
            self.assertTrue(has_workspace_permission(str(ws), str(perm_file)))

            # Second access to same website must NOT prompt again
            self.assertTrue(
                ensure_website_permission(
                    "https://pypi.org/pypi/pydantic/json",
                    permissions_file=str(perm_file),
                    prompt_fn=fake_prompt,
                )
            )
            self.assertEqual(len(prompts), 1)

            # Revoke removes website while keeping workspace grant intact
            self.assertTrue(revoke_website_permission("pypi.org", str(perm_file)))
            self.assertFalse(has_website_permission("pypi.org", str(perm_file)))
            self.assertTrue(has_workspace_permission(str(ws), str(perm_file)))

    def test_denial_blocks_and_does_not_persist(self):
        with tempfile.TemporaryDirectory() as tmp:
            perm_file = Path(tmp) / "permissions.json"
            self.assertFalse(
                ensure_website_permission(
                    "https://registry.npmjs.org/react/latest",
                    permissions_file=str(perm_file),
                    prompt_fn=lambda _q: "n",
                )
            )
            self.assertFalse(has_website_permission("registry.npmjs.org", str(perm_file)))

    def test_non_interactive_denies_unapproved_and_allows_preapproved(self):
        with tempfile.TemporaryDirectory() as tmp:
            perm_file = Path(tmp) / "permissions.json"
            self.assertFalse(
                ensure_website_permission(
                    "https://pypi.org/pypi/fastapi/json",
                    permissions_file=str(perm_file),
                    interactive=False,
                )
            )
            approve_website("https://pypi.org/pypi/fastapi/json", str(perm_file))
            self.assertTrue(
                ensure_website_permission(
                    "https://pypi.org/pypi/fastapi/json",
                    permissions_file=str(perm_file),
                    interactive=False,
                )
            )

    def test_env_approved_websites_allows_without_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            perm_file = Path(tmp) / "permissions.json"
            with mock.patch.dict(
                os.environ,
                {
                    PERMISSIONS_FILE_ENV: str(perm_file),
                    APPROVED_WEBSITES_ENV: "pypi.org, registry.npmjs.org",
                },
            ):
                self.assertTrue(
                    ensure_website_permission(
                        "https://pypi.org/pypi/fastapi/json",
                        interactive=False,
                    )
                )


class TestTechStackDetection(unittest.TestCase):
    def test_detects_greenfield_when_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            stack = detect_repo_tech_stack(tmp)
            self.assertEqual(stack.get("project_type"), "greenfield")

    def test_detects_python_node_java_and_go_manifests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pyproject.toml").write_text('requires-python = ">=3.11"\n', encoding="utf-8")
            (root / "package.json").write_text(
                json.dumps({"dependencies": {"react": "^19.0.0", "next": "15.1.0"}}),
                encoding="utf-8",
            )
            (root / "pom.xml").write_text(
                "<project><parent><artifactId>spring-boot-starter-parent</artifactId>"
                "<version>3.4.2</version></parent>"
                "<properties><java.version>21</java.version></properties></project>",
                encoding="utf-8",
            )
            (root / "go.mod").write_text("module example.com/app\n\ngo 1.23\n", encoding="utf-8")

            stack = detect_repo_tech_stack(tmp)
            self.assertEqual(stack.get("python"), ">=3.11")
            self.assertEqual(stack.get("react"), "^19.0.0")
            self.assertEqual(stack.get("next"), "15.1.0")
            self.assertEqual(stack.get("java"), "21")
            self.assertEqual(stack.get("spring_boot"), "3.4.2")
            self.assertEqual(stack.get("go"), "1.23")


class TestPointToPointResearcherA2A(unittest.TestCase):
    def test_local_llm_mandatory_consultation_and_trace_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pyproject.toml").write_text('requires-python = ">=3.11"\n', encoding="utf-8")

            from tests.fake_llm import patch_fake_llm

            with (
                patch_fake_llm(),
                mock.patch.object(config, "RESEARCHER_MODE", "auto"),
                mock.patch.object(config, "RESEARCHER_WEB_ENABLED", False),
            ):
                local_client = LocalOllamaClient()

                # 1. SpecAgent directly consults ResearcherAgent (point-to-point)
                spec_agent = SpecAgent(local_client, repo_path=str(root))
                spec_agent.run(
                    task_description="Build a FastAPI service in Python",
                    plan="1. Create app.py",
                    task_name="task-a2a-1",
                )
                self.assertEqual(len(spec_agent.research_traces), 1)
                self.assertEqual(spec_agent.research_traces[0].caller_agent, "SpecWriter")
                self.assertEqual(spec_agent.research_traces[0].stage, "spec")
                self.assertEqual(spec_agent.research_traces[0].model_backend, "local")
                self.assertEqual(spec_agent.research_traces[0].model, local_client.model)

                # 2. SimpleCoderAgent directly consults ResearcherAgent
                coder = SimpleCoderAgent("SimpleCoder", local_client, repo_path=str(root))
                coder.run(
                    task_description="Build a FastAPI service in Python",
                    plan="1. Create app.py",
                    task_name="task-a2a-1",
                )
                self.assertEqual(len(coder.research_traces), 1)
                self.assertEqual(coder.research_traces[0].stage, "coding")

                # 3. ReviewerAgent directly consults ResearcherAgent
                reviewer = ReviewerAgent(local_client, repo_path=str(root))
                reviewer.run(
                    task_description="Build a FastAPI service in Python",
                    generated_files={"app.py": "print('hi')"},
                    task_name="task-a2a-1",
                )
                self.assertEqual(len(reviewer.research_traces), 1)
                self.assertEqual(reviewer.research_traces[0].stage, "review")

                # All 3 point-to-point A2A calls are persisted in research_trace.json
                traces = load_research_traces(str(root), "task-a2a-1")
                self.assertEqual(len(traces), 3)
                self.assertEqual(
                    [(t["caller_agent"], t["callee_agent"], t["stage"]) for t in traces],
                    [
                        ("SpecWriter", "Researcher", "spec"),
                        ("SimpleCoder", "Researcher", "coding"),
                        ("Reviewer", "Researcher", "review"),
                    ],
                )
                for entry in traces:
                    self.assertTrue(entry["trace_id"].startswith("a2a-"))
                    self.assertEqual(entry["model_backend"], "local")
                    self.assertEqual(entry["model"], local_client.model)
                    for src in entry["sources"]:
                        self.assertTrue(is_authoritative_url(src["url"]))

    def test_cloud_llm_skips_auto_consultation_unless_forced_or_always(self):
        with tempfile.TemporaryDirectory() as tmp:
            cloud_client = _FakeCloudClient("Detailed spec output")
            with (
                mock.patch.object(config, "RESEARCHER_MODE", "auto"),
                mock.patch.object(config, "RESEARCHER_WEB_ENABLED", False),
            ):
                spec_agent = SpecAgent(cloud_client, repo_path=tmp)
                spec_agent.run(
                    task_description="Create a React dashboard",
                    plan="1. Create App.tsx",
                    task_name="cloud-task",
                )
                self.assertEqual(len(spec_agent.research_traces), 0)
                self.assertEqual(len(cloud_client.calls), 1)

                # Explicit force=True still allows direct point-to-point consultation on cloud LLM
                trace = spec_agent.consult_researcher(
                    "Confirm latest React 19 hooks",
                    stage="spec",
                    task_name="cloud-task",
                    force=True,
                )
                self.assertIsNotNone(trace)
                assert trace is not None
                self.assertEqual(trace.model_backend, "cloud")

            # SWAINITI_RESEARCHER_MODE=always consults on cloud LLM automatically
            with (
                mock.patch.object(config, "RESEARCHER_MODE", "always"),
                mock.patch.object(config, "RESEARCHER_WEB_ENABLED", False),
            ):
                spec_agent_always = SpecAgent(cloud_client, repo_path=tmp)
                spec_agent_always.run(
                    task_description="Create a React dashboard",
                    plan="1. Create App.tsx",
                    task_name="cloud-task-always",
                )
                self.assertEqual(len(spec_agent_always.research_traces), 1)
                # Verify researcher feedback & trace ID were injected into SpecAgent's prompt
                last_prompt = cloud_client.calls[-1][0]
                self.assertIn("Researcher Agent Feedback", last_prompt)
                self.assertIn(spec_agent_always.research_traces[0].trace_id, last_prompt)

                # Advisory consult_researcher must degrade gracefully if peer.research times out
                with mock.patch.object(
                    spec_agent_always._get_researcher_peer(),
                    "research",
                    side_effect=RuntimeError("Ollama HTTP request timed out after 180s"),
                ):
                    failed_trace = spec_agent_always.consult_researcher(
                        "Check Spring Boot docs",
                        stage="coding",
                        task_name="cloud-task-always",
                        force=True,
                    )
                self.assertIsNone(failed_trace)

    def test_search_authoritative_sources_fetches_official_docs_without_prompt(self):
        import httpx

        from swainiti.tools.web_access import WebAccessTool

        with tempfile.TemporaryDirectory() as tmp:
            perm_file = Path(tmp) / "permissions.json"
            requests_seen = []
            prompts_seen = []

            def handler(request: httpx.Request) -> httpx.Response:
                requests_seen.append(str(request.url))
                return httpx.Response(200, json={"info": {"version": "0.115.0"}})

            def fail_if_prompted(question: str) -> str:
                prompts_seen.append(question)
                return "n"

            mock_client = httpx.Client(transport=httpx.MockTransport(handler))
            try:
                tool = WebAccessTool(
                    permissions_file=str(perm_file),
                    prompt_fn=fail_if_prompted,
                    interactive=False,
                    http_client=mock_client,
                )
                sources_ok = search_authoritative_sources(
                    "Build a FastAPI app",
                    web_enabled=True,
                    web_tool=tool,
                )
                self.assertEqual(prompts_seen, [])
                self.assertEqual(len(requests_seen), 1)
                self.assertTrue(any(s.get("version") == "0.115.0" for s in sources_ok))

                # Non-authoritative URLs remain strictly blocked
                with self.assertRaises(ValueError):
                    tool.fetch_markdown("https://medium.com/unofficial-post")
            finally:
                mock_client.close()

    def test_researcher_direct_consultation_records_trace(self):
        from swainiti.agents.researcher import ResearcherAgent
        from tests.fake_llm import patch_fake_llm

        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch_fake_llm(),
                mock.patch.object(config, "RESEARCHER_WEB_ENABLED", False),
            ):
                researcher = ResearcherAgent(LocalOllamaClient(), repo_path=tmp)
                res = researcher.research(
                    query="Recommended Python version",
                    caller_agent="SpecWriter",
                    stage="spec",
                    task_name="adk-research",
                )
            self.assertTrue(res.trace_id.startswith("a2a-"))
            self.assertEqual(len(load_research_traces(tmp, "adk-research")), 1)

    def test_fruitfulness_outcome_tracking_distinguishes_fruitful_vs_unfruitful(self):
        from swainiti.research_trace import A2AResearchTrace, evaluate_research_fruitfulness

        trace = A2AResearchTrace.create(
            caller_agent="SpecWriter",
            stage="spec",
            model_backend="local",
            query="Build a FastAPI service",
            sources=[
                {
                    "title": "FastAPI Official Docs (pypi registry)",
                    "url": "https://pypi.org/pypi/fastapi/json",
                    "domain": "pypi.org",
                    "version": "0.115.0",
                }
            ],
            feedback="Use `fastapi` 0.115.0 with `pydantic` v2 models and `uvicorn`.",
        )

        fruitful_res = evaluate_research_fruitfulness(
            trace,
            "Spec: install fastapi==0.115.0, define Pydantic response models, run via uvicorn.",
            output_artifacts=["spec.md"],
        )
        self.assertTrue(fruitful_res.fruitful)
        self.assertGreater(fruitful_res.impact_score, 0.0)
        self.assertIn("0.115.0", fruitful_res.applied_recommendations)
        self.assertEqual(fruitful_res.caller_output_artifacts, ["spec.md"])
        self.assertIn("Fruitful:", fruitful_res.outcome_summary)

        unfruitful_res = evaluate_research_fruitfulness(
            trace,
            "Write a plain bash hello script.",
            output_artifacts=["hello.sh"],
        )
        self.assertFalse(unfruitful_res.fruitful)
        self.assertEqual(unfruitful_res.impact_score, 0.0)
        self.assertEqual(unfruitful_res.applied_recommendations, [])
        self.assertIn("Not fruitful:", unfruitful_res.outcome_summary)

    def test_spec_agent_persists_fruitfulness_outcome_to_same_trace_id(self):
        with tempfile.TemporaryDirectory() as tmp:

            class _SequencedClient:
                def __init__(self):
                    self.n = 0

                def generate(self, prompt: str, system_instruction: str = "") -> str:
                    self.n += 1
                    if "researcher" in system_instruction.lower():
                        return "Recommend `fastapi` 0.115.0 and `pydantic` schemas."
                    return "# Spec\nUse `fastapi` 0.115.0 with `pydantic` request validation."

            client = _SequencedClient()
            with (
                mock.patch.object(config, "RESEARCHER_MODE", "always"),
                mock.patch.object(config, "RESEARCHER_WEB_ENABLED", False),
            ):
                spec_agent = SpecAgent(client, repo_path=tmp)
                spec_agent.run(
                    task_description="Build a FastAPI service",
                    plan="1. Create app.py",
                    task_name="fruitful-spec",
                )

            traces = load_research_traces(tmp, "fruitful-spec")
            self.assertEqual(len(traces), 1)
            self.assertIs(traces[0]["fruitful"], True)
            self.assertGreater(traces[0]["impact_score"], 0.0)
            self.assertIn("fastapi", [s.lower() for s in traces[0]["applied_recommendations"]])
            self.assertEqual(traces[0]["caller_output_artifacts"], ["spec.md"])
            self.assertIn("Fruitful:", traces[0]["outcome_summary"])

    def test_parse_files_fallback_extracts_single_fenced_block_when_header_omitted(self):
        client = _FakeCloudClient()
        coder = SimpleCoderAgent("SimpleCoder", client)
        raw = '```python\ndef greet(name):\n    return f"Hello, {name}!"\n```'
        inferred = coder._infer_single_target_filename("Create greet(name) in greet.py")
        self.assertEqual(inferred, "greet.py")
        parsed = coder.parse_files(raw, fallback_filename=inferred)
        self.assertIn("greet.py", parsed)
        self.assertIn("def greet(name):", parsed["greet.py"])

    def test_model_backend_and_model_split_across_local_and_cloud_traces(self):
        from swainiti.context import TaskContext
        from swainiti.model_knowledge import resolve_model_backend_and_name
        from swainiti.telemetry import record_usage_on_current_span

        class _NamedGeminiClient:
            model = "gemini-2.5-pro"

        class _NamedClaudeClient:
            model = "claude-sonnet-4-6"

        gemma_client = LocalOllamaClient(model="gemma4:26b-a4b-it-q8_0")
        qwen_client = LocalOllamaClient(model="qwen4:35b-a3b")

        self.assertEqual(
            resolve_model_backend_and_name(gemma_client),
            ("local", "gemma4:26b-a4b-it-q8_0"),
        )
        self.assertEqual(
            resolve_model_backend_and_name(qwen_client),
            ("local", "qwen4:35b-a3b"),
        )
        self.assertEqual(
            resolve_model_backend_and_name(_NamedGeminiClient()),
            ("cloud", "gemini-2.5-pro"),
        )
        self.assertEqual(
            resolve_model_backend_and_name(_NamedClaudeClient()),
            ("cloud", "claude-sonnet-4-6"),
        )
        self.assertEqual(resolve_model_backend_and_name(_FakeCloudClient()), ("cloud", ""))
        self.assertEqual(resolve_model_backend_and_name(None), ("unknown", ""))

        tc = TaskContext(task="test", task_name="trace-model-test", repo_path=".")
        rec_local = tc.record_model_call(
            agent="SpecCoder",
            model="gemma4:26b-a4b-it-q8_0",
            provider="LocalOllamaClient",
            model_backend="local",
            duration_seconds=1.2,
        )
        self.assertEqual(rec_local["model_backend"], "local")
        self.assertEqual(rec_local["model"], "gemma4:26b-a4b-it-q8_0")

        rec_derived_local = tc.record_model_call(
            agent="Reviewer",
            model="qwen4:35b-a3b",
            provider="LocalOllamaClient",
            duration_seconds=0.8,
        )
        self.assertEqual(rec_derived_local["model_backend"], "local")
        self.assertEqual(rec_derived_local["model"], "qwen4:35b-a3b")

        rec_derived_cloud = tc.record_model_call(
            agent="Planner",
            model="gemini-2.5-pro",
            provider="GeminiClient",
            duration_seconds=0.5,
        )
        self.assertEqual(rec_derived_cloud["model_backend"], "cloud")
        self.assertEqual(rec_derived_cloud["model"], "gemini-2.5-pro")

        fake_span = mock.MagicMock()
        fake_span.is_recording.return_value = True
        with mock.patch("swainiti.telemetry.trace.get_current_span", return_value=fake_span):
            record_usage_on_current_span(
                agent="SpecCoder",
                model="gemma4:26b-a4b-it-q8_0",
                model_backend="local",
                input_tokens=100,
                output_tokens=50,
            )
        fake_span.set_attribute.assert_any_call("swainiti.model_backend", "local")
        fake_span.set_attribute.assert_any_call("gen_ai.request.model", "gemma4:26b-a4b-it-q8_0")


if __name__ == "__main__":
    unittest.main()
