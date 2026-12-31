"""Unit tests for Issue #83: per-agent token counts, per-attempt timing, and stage-level summary."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from swainiti import swainiti_config as config
from swainiti.agents.base import BaseAgent
from swainiti.context import TaskContext, bind_task_context
from swainiti.display import OrchestratorDisplay
from swainiti.evaluator import ComplexityEvaluator
from swainiti.models.claude import ClaudeClient
from swainiti.models.gemini import GeminiClient
from swainiti.models.local_llm import LocalOllamaClient
from swainiti.models.usage import ModelUsage
from swainiti.rich_compat import Console
from swainiti.telemetry import record_usage_on_current_span
from swainiti.workspace import WorkspaceManager


class _FakeStreamResponse:
    def __init__(self, lines: list[dict]):
        self._raw = [json.dumps(item).encode("utf-8") + b"\n" for item in lines]
        self._idx = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def readline(self) -> bytes:
        if self._idx >= len(self._raw):
            return b""
        line = self._raw[self._idx]
        self._idx += 1
        return line


class _FakeJsonResponse:
    def __init__(self, payload: dict):
        self._data = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self) -> bytes:
        return self._data


class _DummyAgent(BaseAgent):
    def __init__(self, model_client):
        super().__init__("DummyCoder", model_client)

    def _build_system_instruction(self, *args, **kwargs) -> str:
        return "You are a dummy agent."

    def _build_prompt(self, *args, **kwargs) -> str:
        return str(args[0]) if args else ""

    def run(self, prompt: str) -> str:
        return self._generate(prompt, self._build_system_instruction(), phase="code")


class TestProviderTokenUsageExtraction(unittest.TestCase):
    def setUp(self):
        self.old_think = config.OLLAMA_THINK
        config.OLLAMA_THINK = None

    def tearDown(self):
        config.OLLAMA_THINK = self.old_think

    def test_ollama_extracts_provider_token_counts_and_thinking_tokens(self):
        client = LocalOllamaClient()
        client.model = "gemma4:12b-it-q4_K_M"
        stream = _FakeStreamResponse(
            [
                {"thinking": "step by step reasoning text", "response": "", "done": False},
                {"response": "Hello ", "done": False},
                {
                    "response": "world",
                    "done": True,
                    "prompt_eval_count": 120,
                    "eval_count": 45,
                },
            ]
        )
        with mock.patch("swainiti.models.local_llm.open_ollama_url", return_value=stream):
            out = client.generate("Say hello", "System", think="medium")

        self.assertEqual(out, "Hello world")
        self.assertIsInstance(client.last_usage, ModelUsage)
        assert client.last_usage is not None
        self.assertEqual(client.last_usage.usage_source, "provider")
        self.assertEqual(client.last_usage.input_tokens, 120)
        self.assertEqual(client.last_usage.output_tokens, 45)
        self.assertGreater(client.last_usage.thinking_tokens, 0)
        self.assertEqual(client.last_usage.total_tokens, 165)

    def test_ollama_records_internal_thinking_timeout_retry_timing(self):
        client = LocalOllamaClient()
        client.model = "gemma4:12b-it-q4_K_M"
        calls = {"n": 0}

        def fake_open(req, timeout=10):
            calls["n"] += 1
            if calls["n"] == 1:
                raise TimeoutError("timed out")
            return _FakeStreamResponse(
                [{"response": "ok", "done": True, "prompt_eval_count": 80, "eval_count": 12}]
            )

        with mock.patch("swainiti.models.local_llm.open_ollama_url", side_effect=fake_open):
            out = client.generate("Solve task", think="high")

        self.assertEqual(out, "ok")
        assert client.last_usage is not None
        self.assertEqual(client.last_usage.usage_source, "provider")
        self.assertEqual(len(client.last_usage.retries), 1)
        retry = client.last_usage.retries[0]
        self.assertEqual(retry["reason"], "thinking_timeout_fallback")
        self.assertEqual(retry["from_think"], "high")
        self.assertIs(retry["to_think"], False)
        self.assertGreaterEqual(retry["duration_seconds"], 0.0)

    def test_ollama_missing_provider_counts_marks_usage_as_estimated(self):
        client = LocalOllamaClient()
        client.model = "gemma4:12b-it-q4_K_M"
        stream = _FakeStreamResponse([{"response": "def greet(n): return n", "done": True}])
        with mock.patch("swainiti.models.local_llm.open_ollama_url", return_value=stream):
            out = client.generate("Create greet.py", "Be concise")
        self.assertTrue(out)
        assert client.last_usage is not None
        self.assertEqual(client.last_usage.usage_source, "estimated")
        self.assertGreater(client.last_usage.input_tokens, 0)
        self.assertGreater(client.last_usage.output_tokens, 0)
        self.assertEqual(
            client.last_usage.total_tokens,
            client.last_usage.input_tokens + client.last_usage.output_tokens,
        )

    def test_gemini_extracts_usage_metadata_including_thoughts_tokens(self):
        with mock.patch.object(config, "get_gemini_api_key", return_value="test-key"):
            client = GeminiClient(model="gemini-2.5-pro")
        payload = {
            "candidates": [{"content": {"parts": [{"text": "done"}]}}],
            "usageMetadata": {
                "promptTokenCount": 310,
                "candidatesTokenCount": 90,
                "thoughtsTokenCount": 50,
                "totalTokenCount": 450,
            },
        }
        with mock.patch(
            "swainiti.models.gemini.urllib.request.urlopen",
            return_value=_FakeJsonResponse(payload),
        ):
            out = client.generate("Prompt", "Sys")
        self.assertEqual(out, "done")
        assert client.last_usage is not None
        self.assertEqual(client.last_usage.usage_source, "provider")
        self.assertEqual(client.last_usage.input_tokens, 310)
        self.assertEqual(client.last_usage.output_tokens, 90)
        self.assertEqual(client.last_usage.thinking_tokens, 50)
        self.assertEqual(client.last_usage.total_tokens, 450)

    def test_claude_extracts_provider_usage(self):
        with mock.patch.object(config, "get_claude_api_key", return_value="test-key"):
            client = ClaudeClient()
        payload = {
            "content": [{"type": "text", "text": "implemented"}],
            "usage": {"input_tokens": 500, "output_tokens": 140},
        }
        with mock.patch(
            "swainiti.models.claude.urllib.request.urlopen",
            return_value=_FakeJsonResponse(payload),
        ):
            out = client.generate("Prompt", "Sys")
        self.assertEqual(out, "implemented")
        assert client.last_usage is not None
        self.assertEqual(client.last_usage.usage_source, "provider")
        self.assertEqual(client.last_usage.input_tokens, 500)
        self.assertEqual(client.last_usage.output_tokens, 140)
        self.assertEqual(client.last_usage.total_tokens, 640)


class TestTaskContextRollupsPersistenceAndDisplay(unittest.TestCase):
    def test_base_agent_and_complexity_evaluator_record_tokens_and_rollups(self):
        tc = TaskContext(task="Build REST API", task_name="rest-api", repo_path=".")

        class _ProviderClient:
            model = "gemma4:12b-it-q4_K_M"

            def __init__(self) -> None:
                self.last_usage: ModelUsage | None = None

            def generate(self, prompt: str, system_instruction: str = "", **kwargs) -> str:
                self.last_usage = ModelUsage(
                    input_tokens=200,
                    output_tokens=80,
                    thinking_tokens=20,
                    total_tokens=300,
                    usage_source="provider",
                )
                return '{"complexity": "COMPLEX", "reason": "API project"}'

        client = _ProviderClient()
        evaluator = ComplexityEvaluator()
        evaluator.gemma_client = client  # type: ignore[assignment]

        with bind_task_context(tc):
            with tc.track_stage("stage_0_intake"):
                comp = evaluator.evaluate("Build a FastAPI REST API")
            self.assertEqual(comp, "COMPLEX")

            coder = _DummyAgent(client)
            with tc.track_stage("stage_2_coding_qa"):
                with tc.track_attempt("qa_gate", 1) as att:
                    coder.run("Write handler")
                    att.tool_duration_seconds = 1.25
                    att.status = "passed"

        stats = tc.execution_stats
        self.assertEqual(stats["total_model_calls"], 2)
        self.assertEqual(stats["total_input_tokens"], 400)
        self.assertEqual(stats["total_output_tokens"], 160)
        self.assertEqual(stats["total_thinking_tokens"], 40)
        self.assertEqual(stats["total_tokens"], 600)

        # Per-agent rollup
        ag = stats["agent_summary"]
        self.assertEqual(ag["ComplexityEvaluator"]["total_tokens"], 300)
        self.assertEqual(ag["DummyCoder"]["total_tokens"], 300)
        self.assertEqual(ag["DummyCoder"]["usage_sources"], ["provider"])

        # Per-attempt timing & tokens
        self.assertEqual(len(stats["attempt_history"]), 1)
        qa_att = stats["attempt_history"][0]
        self.assertEqual(qa_att["stage"], "qa_gate")
        self.assertEqual(qa_att["attempt"], 1)
        self.assertEqual(qa_att["status"], "passed")
        self.assertEqual(qa_att["tool_duration_seconds"], 1.25)
        self.assertEqual(qa_att["total_tokens"], 300)

        # Stage-level summary
        stage_sum = stats["stage_summary"]
        self.assertIn("stage_0_intake", stage_sum)
        self.assertIn("stage_2_coding_qa", stage_sum)
        self.assertEqual(stage_sum["stage_0_intake"]["total_tokens"], 300)
        self.assertEqual(stage_sum["stage_2_coding_qa"]["total_tokens"], 300)
        self.assertEqual(len(stage_sum["stage_2_coding_qa"]["attempts"]), 1)

        # Round-trip serialization preserves attempt_history & stage_timings
        reloaded = TaskContext.from_dict(tc.to_dict())
        self.assertEqual(len(reloaded.attempt_history), 1)
        self.assertIn("stage_2_coding_qa", reloaded.stage_timings)

    def test_workspace_persists_summary_to_task_json_and_progress_md_and_cli_renders(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = WorkspaceManager(tmp)
            tc = TaskContext(task="Create API", task_name="create-api", repo_path=tmp)
            with tc.track_stage("stage_1_planning"):
                tc.record_model_call(
                    agent="Planner",
                    model="gemma4:12b-it-q4_K_M",
                    provider="LocalOllamaClient",
                    duration_seconds=4.5,
                    input_tokens=400,
                    output_tokens=150,
                    thinking_tokens=30,
                    total_tokens=580,
                    usage_source="provider",
                )
            with tc.track_stage("stage_3_review"):
                with tc.track_attempt("review", 1, agent="Reviewer") as rev_att:
                    with tc.track_attempt("research (review)", agent="Researcher") as res_att:
                        tc.record_agent_run("Researcher")
                        tc.record_model_call(
                            agent="Researcher",
                            model="gemma4:12b-it-q4_K_M",
                            provider="LocalOllamaClient",
                            duration_seconds=2.0,
                            input_tokens=300,
                            output_tokens=100,
                            total_tokens=400,
                            usage_source="provider",
                        )
                        res_att.status = "completed"
                    tc.record_agent_run("Reviewer")
                    tc.record_model_call(
                        agent="Reviewer",
                        model="gemma4:12b-it-q4_K_M",
                        provider="LocalOllamaClient",
                        duration_seconds=6.2,
                        input_tokens=900,
                        output_tokens=200,
                        total_tokens=1100,
                        usage_source="provider",
                    )
                    rev_att.status = "approved"
            # Simulate a deterministic fast-fail agent run (2 runs, 0 LLM calls)
            tc.record_agent_run("CodeCompletionVerifier")
            tc.record_agent_run("CodeCompletionVerifier")

            meta_path = ws.record_task_progress(
                tc.task_name,
                "code_promoted",
                {"status": "PROMOTED", "files": ["app.py"], "context": tc.to_dict()},
                task_description=tc.task,
            )
            saved = json.loads(Path(meta_path).read_text(encoding="utf-8"))
            self.assertEqual(saved["execution_stats"]["total_tokens"], 2080)
            self.assertEqual(saved["execution_stats"]["total_model_calls"], 3)
            self.assertEqual(saved["execution_stats"]["total_agent_runs"], 5)
            verifier_stats = saved["execution_stats"]["agent_summary"]["CodeCompletionVerifier"]
            self.assertEqual(verifier_stats["runs"], 2)
            self.assertEqual(verifier_stats["llm_calls"], 0)
            self.assertIn("stage_1_planning", saved["execution_stats"]["stage_summary"])
            self.assertIn("stage_3_review", saved["execution_stats"]["stage_summary"])
            # Nested research attempt and parent review attempt are non-overlapping
            self.assertEqual(len(saved["attempt_history"]), 2)
            self.assertEqual(saved["attempt_history"][0]["stage"], "research (review)")
            self.assertEqual(saved["attempt_history"][0]["total_tokens"], 400)
            self.assertEqual(saved["attempt_history"][0]["agents"], ["Researcher"])
            self.assertEqual(saved["attempt_history"][1]["stage"], "review")
            self.assertEqual(saved["attempt_history"][1]["total_tokens"], 1100)
            self.assertEqual(saved["attempt_history"][1]["agents"], ["Reviewer"])

            progress_md = (Path(meta_path).parent / "progress.md").read_text(encoding="utf-8")
            self.assertIn("## Execution Summary", progress_md)
            self.assertIn("### Stage Summary", progress_md)
            self.assertIn("### Per-Agent Breakdown", progress_md)
            self.assertIn("### Per-Attempt Timing", progress_md)
            self.assertIn("| Agent | Runs | LLM Calls |", progress_md)
            self.assertIn("| Stage | Attempt | Agent | Status | LLM Calls |", progress_md)
            self.assertIn("research (review)", progress_md)
            self.assertIn("| CodeCompletionVerifier | 2 | 0 |", progress_md)
            self.assertIn("Stage 1: Planning & Specification", progress_md)
            self.assertIn("Planner", progress_md)
            self.assertIn("Reviewer", progress_md)
            self.assertIn("**Grand Total**", progress_md)
            self.assertGreaterEqual(progress_md.count("| **Grand Total** |"), 3)

            buf = io.StringIO()
            display = OrchestratorDisplay(console_instance=Console(file=buf, force_terminal=False))
            display.show_execution_summary(tc.execution_stats)
            rendered = buf.getvalue()
            self.assertIn("Stage Execution Summary", rendered)
            self.assertIn("Agent Token & Timing Summary", rendered)
            self.assertIn("LLM Calls", rendered)
            self.assertIn("Runs", rendered)
            self.assertIn("GRAND TOTAL", rendered)
            self.assertIn("Planner", rendered)
            self.assertIn("Reviewer", rendered)
            self.assertIn("2,080", rendered)

    def test_record_usage_on_current_span_attaches_otel_attributes(self):
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracer = provider.get_tracer("test.swainiti")
        with tracer.start_as_current_span("swainiti.node.test"):
            record_usage_on_current_span(
                agent="SpecCoder",
                model="gemma4:12b-it-q4_K_M",
                input_tokens=320,
                output_tokens=95,
                thinking_tokens=15,
                total_tokens=430,
                usage_source="provider",
                duration_seconds=2.5,
            )
        spans = exporter.get_finished_spans()
        self.assertEqual(len(spans), 1)
        attrs = dict(spans[0].attributes or {})
        self.assertEqual(attrs["gen_ai.usage.input_tokens"], 320)
        self.assertEqual(attrs["gen_ai.usage.output_tokens"], 95)
        self.assertEqual(attrs["swainiti.usage.thinking_tokens"], 15)
        self.assertEqual(attrs["swainiti.usage.total_tokens"], 430)
        self.assertEqual(attrs["swainiti.usage.source"], "provider")

    def test_researcher_nested_attempt_deducts_from_parent_and_increments(self):
        from swainiti.agents.researcher import ResearcherAgent

        class _StubClient:
            model = "gemma4:12b-it-q4_K_M"

            def __init__(self) -> None:
                self.last_usage: ModelUsage | None = None

            def generate(self, prompt: str, system_instruction: str = "", **kwargs) -> str:
                self.last_usage = ModelUsage(
                    input_tokens=150,
                    output_tokens=50,
                    total_tokens=200,
                    usage_source="provider",
                )
                return '{"summary": "Use Python 3.12", "recommendations": ["Use pytest"]}'

        with tempfile.TemporaryDirectory() as tmp:
            tc = TaskContext(task="Create CLI", task_name="create-cli", repo_path=tmp)
            client = _StubClient()
            researcher = ResearcherAgent(client, repo_path=tmp)
            coder = _DummyAgent(client)

            with (
                bind_task_context(tc),
                tc.track_stage("stage_2_coding_qa"),
                mock.patch(
                    "swainiti.agents.researcher.search_authoritative_sources", return_value=[]
                ),
            ):
                with tc.track_attempt("coding", 1, agent="DummyCoder") as code_att:
                    researcher.research(
                        "Python CLI layout",
                        caller_agent="DummyCoder",
                        stage="coding",
                        task_name=tc.task_name,
                        web_enabled=False,
                    )
                    researcher.research(
                        "Pytest best practices",
                        caller_agent="DummyCoder",
                        stage="coding",
                        task_name=tc.task_name,
                        web_enabled=False,
                    )
                    coder.run("Write cli.py")
                    code_att.status = "completed"

        stats = tc.execution_stats
        self.assertEqual(stats["total_model_calls"], 3)
        self.assertEqual(stats["total_tokens"], 600)
        self.assertEqual(stats["agent_summary"]["Researcher"]["runs"], 2)
        self.assertEqual(stats["agent_summary"]["Researcher"]["llm_calls"], 2)
        self.assertEqual(len(stats["attempt_history"]), 3)
        self.assertEqual(stats["attempt_history"][0]["stage"], "research (coding)")
        self.assertEqual(stats["attempt_history"][0]["attempt"], 1)
        self.assertEqual(stats["attempt_history"][0]["total_tokens"], 200)
        self.assertEqual(stats["attempt_history"][1]["stage"], "research (coding)")
        self.assertEqual(stats["attempt_history"][1]["attempt"], 2)
        self.assertEqual(stats["attempt_history"][1]["total_tokens"], 200)
        self.assertEqual(stats["attempt_history"][2]["stage"], "coding")
        self.assertEqual(stats["attempt_history"][2]["model_calls"], 1)
        self.assertEqual(stats["attempt_history"][2]["total_tokens"], 200)
        self.assertEqual(sum(a["total_tokens"] for a in stats["attempt_history"]), 600)

        reloaded = TaskContext.from_dict(tc.to_dict())
        self.assertEqual(reloaded.agent_runs.get("Researcher"), 2)
        self.assertEqual(reloaded.attempt_history[0]["agents"], ["Researcher"])

    def test_verifier_deterministic_fast_fail_records_run_with_zero_llm_calls(self):
        from swainiti.agents.code_completion_verifier import CodeCompletionVerifierAgent
        from swainiti.test_runner import BuildTestResult

        class _FailThenPassClient:
            model = "gemma4:12b-it-q4_K_M"

            def __init__(self) -> None:
                self.last_usage: ModelUsage | None = None
                self.calls = 0

            def generate(self, prompt: str, system_instruction: str = "", **kwargs) -> str:
                self.calls += 1
                self.last_usage = ModelUsage(
                    input_tokens=100,
                    output_tokens=20,
                    total_tokens=120,
                    usage_source="provider",
                )
                return '{"done": true, "missing": []}'

        with tempfile.TemporaryDirectory() as tmp:
            tc = TaskContext(task="Greet", task_name="greet", repo_path=tmp)
            client = _FailThenPassClient()
            verifier = CodeCompletionVerifierAgent(client, repo_path=tmp)
            failed_build = BuildTestResult(
                compiled=True,
                built=True,
                tests_passed=False,
                tests_run=1,
                failures=1,
                errors=0,
                summary="1 failed",
                stdout="AssertionError",
                stderr="",
            )
            passed_build = BuildTestResult(
                compiled=True,
                built=True,
                tests_passed=True,
                tests_run=1,
                failures=0,
                errors=0,
                summary="1 passed",
                stdout="OK",
                stderr="",
            )

            with bind_task_context(tc), tc.track_stage("stage_2_coding_qa"):
                with (
                    tc.track_attempt("verify_completion", 1, agent="CodeCompletionVerifier") as a1,
                    mock.patch.object(
                        verifier, "verify_build_and_tests", return_value=failed_build
                    ),
                ):
                    ok1, _ = verifier.validate("Greet", "Spec", {"greet.py": "def greet(n): pass"})
                    a1.status = "passed" if ok1 else "incomplete"
                with (
                    tc.track_attempt("verify_completion", 2, agent="CodeCompletionVerifier") as a2,
                    mock.patch.object(
                        verifier, "verify_build_and_tests", return_value=passed_build
                    ),
                ):
                    ok2, _ = verifier.validate(
                        "Greet", "Spec", {"greet.py": "def greet(n): return f'Hello, {n}'"}
                    )
                    a2.status = "passed" if ok2 else "incomplete"

        self.assertFalse(ok1)
        self.assertTrue(ok2)
        self.assertEqual(client.calls, 1)
        v_stats = tc.execution_stats["agent_summary"]["CodeCompletionVerifier"]
        self.assertEqual(v_stats["runs"], 2)
        self.assertEqual(v_stats["llm_calls"], 1)
        self.assertEqual(v_stats["total_tokens"], 120)
        self.assertEqual(tc.execution_stats["attempt_history"][0]["model_calls"], 0)
        self.assertEqual(
            tc.execution_stats["attempt_history"][0]["agents"], ["CodeCompletionVerifier"]
        )
        self.assertEqual(tc.execution_stats["attempt_history"][1]["model_calls"], 1)

    def test_adk_bridge_populates_usage_metadata_from_client(self):
        import asyncio

        from google.adk.models.llm_request import LlmRequest
        from google.genai import types

        from swainiti.models.adk_bridge import SwainitiAdkLlm

        class _UsageClient:
            model = "gemma4:12b-it-q4_K_M"

            def __init__(self) -> None:
                self.last_usage: ModelUsage | None = None

            def generate(self, prompt: str, system_instruction: str = "", **kwargs) -> str:
                self.last_usage = ModelUsage(
                    input_tokens=42,
                    output_tokens=18,
                    thinking_tokens=7,
                    total_tokens=60,
                    usage_source="provider",
                )
                return '{"ok": true}'

        llm = SwainitiAdkLlm(model="gemma4:12b-it-q4_K_M", client=_UsageClient())
        req = LlmRequest(
            model="gemma4:12b-it-q4_K_M",
            contents=[types.Content(role="user", parts=[types.Part(text="ping")])],
        )

        async def _collect():
            return [resp async for resp in llm.generate_content_async(req)]

        responses = asyncio.run(_collect())
        self.assertEqual(len(responses), 1)
        meta = responses[0].usage_metadata
        self.assertIsNotNone(meta)
        assert meta is not None
        self.assertEqual(meta.prompt_token_count, 42)
        self.assertEqual(meta.candidates_token_count, 18)
        self.assertEqual(meta.thoughts_token_count, 7)
        self.assertEqual(meta.total_token_count, 60)


if __name__ == "__main__":
    unittest.main()
