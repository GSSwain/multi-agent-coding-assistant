"""Unit tests for adaptive per-call Ollama thinking policy (Issue #75)."""

import io
import json
import unittest
import urllib.error
from unittest import mock

from swainiti import swainiti_config as config
from swainiti.agents.code_completion_verifier import CodeCompletionVerifierAgent
from swainiti.agents.planner import PlannerAgent
from swainiti.agents.qa import QAEngineerAgent
from swainiti.models.local_llm import LocalOllamaClient
from swainiti.thinking_policy import (
    format_cli_think_flag,
    parse_thinking_level,
    resolve_thinking_level,
    resolve_thinking_timeout,
)


class _FakeHttpResponse:
    def __init__(self, payload: dict):
        self._raw = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return None

    def read(self):
        return self._raw


class TestThinkingPolicyResolution(unittest.TestCase):
    def test_parse_thinking_level_accepts_booleans_and_effort_strings(self):
        self.assertIs(parse_thinking_level(False), False)
        self.assertIs(parse_thinking_level(True), True)
        self.assertIs(parse_thinking_level("false"), False)
        self.assertIs(parse_thinking_level("0"), False)
        self.assertIs(parse_thinking_level("true"), True)
        self.assertEqual(parse_thinking_level("LOW"), "low")
        self.assertEqual(parse_thinking_level("medium"), "medium")
        self.assertEqual(parse_thinking_level("High"), "high")
        self.assertIsNone(parse_thinking_level(""))
        self.assertIsNone(parse_thinking_level("unknown"))
        self.assertEqual(format_cli_think_flag(False), "false")
        self.assertEqual(format_cli_think_flag(True), "true")
        self.assertEqual(format_cli_think_flag("medium"), "medium")

    def test_role_phase_and_complexity_policy_matrix(self):
        self.assertIs(resolve_thinking_level("ComplexityEvaluator", phase="classify"), False)
        self.assertIs(resolve_thinking_level("Clarifier"), False)
        self.assertIs(resolve_thinking_level("Researcher"), False)
        self.assertIs(resolve_thinking_level("CodeCompletionVerifier"), False)
        self.assertEqual(resolve_thinking_level("Planner"), "medium")
        self.assertEqual(resolve_thinking_level("SpecWriter"), "medium")
        self.assertEqual(resolve_thinking_level("Reviewer"), "medium")

        # Coder scales with complexity and escalates on fixes
        self.assertIs(resolve_thinking_level("SpecCoder", complexity="SIMPLE"), False)
        self.assertIs(resolve_thinking_level("SpecCoder", complexity="MEDIUM"), False)
        self.assertEqual(resolve_thinking_level("SpecCoder", complexity="COMPLEX"), "high")
        self.assertEqual(resolve_thinking_level("SpecCoder", complexity="VERY_COMPLEX"), "high")
        self.assertEqual(
            resolve_thinking_level("SpecCoder", complexity="SIMPLE", phase="fix"), "high"
        )

        # QA scales by phase
        self.assertIs(resolve_thinking_level("QAEngineer", phase="qa_test_plan"), False)
        self.assertIs(resolve_thinking_level("QAEngineer", phase="qa_test_gen"), False)
        self.assertEqual(resolve_thinking_level("QAEngineer", phase="qa_test_fix"), "medium")
        self.assertEqual(resolve_thinking_level("QAEngineer", phase="qa_diagnose"), "high")

    def test_global_override_and_adaptive_disable(self):
        self.assertIs(
            resolve_thinking_level("QAEngineer", phase="qa_diagnose", global_override=False),
            False,
        )
        self.assertEqual(
            resolve_thinking_level("Clarifier", global_override="high"),
            "high",
        )
        self.assertIsNone(resolve_thinking_level("Planner", adaptive_enabled=False))

    def test_timeout_scales_by_thinking_level_and_honors_overrides(self):
        import os

        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("OLLAMA_TIMEOUT_")}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            self.assertEqual(resolve_thinking_timeout(False), 180.0)
            self.assertEqual(resolve_thinking_timeout("low"), 300.0)
            self.assertEqual(resolve_thinking_timeout("medium"), 600.0)
            self.assertEqual(resolve_thinking_timeout(True), 600.0)
            self.assertEqual(resolve_thinking_timeout("high"), 1200.0)
            # Explicit global timeout (OLLAMA_TIMEOUT_SECONDS / auto-recovery bump)
            # applies across all thinking levels unless a per-level override is set.
            self.assertEqual(resolve_thinking_timeout(False, explicit_global_timeout=240.0), 240.0)
            self.assertEqual(resolve_thinking_timeout("low", explicit_global_timeout=480.0), 480.0)
            self.assertEqual(resolve_thinking_timeout("high", explicit_global_timeout=240.0), 240.0)

        with mock.patch.dict(
            os.environ,
            {"OLLAMA_TIMEOUT_NO_THINK": "150", "OLLAMA_TIMEOUT_THINK_HIGH": "900"},
            clear=False,
        ):
            self.assertEqual(resolve_thinking_timeout(False, explicit_global_timeout=480.0), 150.0)
            self.assertEqual(resolve_thinking_timeout("high", explicit_global_timeout=240.0), 900.0)

    def test_retry_attempts_explore_up_and_down_thinking_ladder(self):
        # Starting at False: False -> low -> medium -> high
        self.assertIs(resolve_thinking_level("SpecCoder", complexity="SIMPLE", attempt=1), False)
        self.assertEqual(resolve_thinking_level("SpecCoder", complexity="SIMPLE", attempt=2), "low")
        self.assertEqual(
            resolve_thinking_level("SpecCoder", complexity="SIMPLE", attempt=3), "medium"
        )
        self.assertEqual(
            resolve_thinking_level("SpecCoder", complexity="SIMPLE", attempt=4), "high"
        )
        # Starting at medium (qa_test_fix / Reviewer): tries up (+1 high) then down (-1 low, -2 False)
        self.assertEqual(
            resolve_thinking_level("QAEngineer", phase="qa_test_fix", attempt=1), "medium"
        )
        self.assertEqual(
            resolve_thinking_level("QAEngineer", phase="qa_test_fix", attempt=2), "high"
        )
        self.assertEqual(
            resolve_thinking_level("QAEngineer", phase="qa_test_fix", attempt=3), "low"
        )
        self.assertIs(resolve_thinking_level("QAEngineer", phase="qa_test_fix", attempt=4), False)
        # Starting at high (qa_diagnose / coder fix): steps down on retries to break over-thinking
        self.assertEqual(
            resolve_thinking_level("QAEngineer", phase="qa_diagnose", attempt=1), "high"
        )
        self.assertEqual(
            resolve_thinking_level("QAEngineer", phase="qa_diagnose", attempt=2), "medium"
        )
        self.assertEqual(
            resolve_thinking_level("QAEngineer", phase="qa_diagnose", attempt=3), "low"
        )
        self.assertIs(resolve_thinking_level("QAEngineer", phase="qa_diagnose", attempt=4), False)


class TestLocalGemmaPerCallThink(unittest.TestCase):
    def setUp(self):
        self._old_think = config.OLLAMA_THINK
        self._old_adaptive = config.OLLAMA_ADAPTIVE_THINKING
        config.OLLAMA_THINK = None
        config.OLLAMA_ADAPTIVE_THINKING = True

    def tearDown(self):
        config.OLLAMA_THINK = self._old_think
        config.OLLAMA_ADAPTIVE_THINKING = self._old_adaptive

    def test_local_gemma_sends_per_call_think_and_respects_global_override(self):
        payloads = []

        def fake_urlopen(req, timeout=10):
            payloads.append(json.loads(req.data.decode("utf-8")))
            return _FakeHttpResponse({"response": "ok"})

        client = LocalOllamaClient()
        client.model = "gemma4:12b-it-q4_K_M"
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            client.generate("hello", think="low")
            self.assertEqual(payloads[-1]["think"], "low")

            client.generate("classify", think=False)
            self.assertIs(payloads[-1]["think"], False)

            config.OLLAMA_THINK = "high"
            client.generate("override", think="low")
            self.assertEqual(payloads[-1]["think"], "high")

    def test_http_400_falls_back_from_string_level_to_bool_then_omits_think(self):
        attempts = []

        def fake_urlopen(req, timeout=10):
            body = json.loads(req.data.decode("utf-8"))
            attempts.append(body.get("think", "<omitted>"))
            if "think" in body:
                raise urllib.error.HTTPError(
                    req.full_url, 400, "Bad Request", {}, io.BytesIO(b"invalid think")
                )
            return _FakeHttpResponse({"response": "recovered"})

        client = LocalOllamaClient()
        client.model = "gemma4:12b-it-q4_K_M"
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            out = client.generate("hello", think="medium")

        self.assertEqual(out, "recovered")
        self.assertEqual(attempts, ["medium", True, "<omitted>"])

    def test_timeout_with_thinking_on_retries_once_with_think_false(self):
        attempts = []

        def fake_urlopen(req, timeout=10):
            body = json.loads(req.data.decode("utf-8"))
            attempts.append(body.get("think"))
            if body.get("think") is not False:
                raise TimeoutError("timed out")
            return _FakeHttpResponse({"response": "fast_recovery"})

        client = LocalOllamaClient()
        client.model = "gemma4:12b-it-q4_K_M"
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            out = client.generate("hello", think="medium")

        self.assertEqual(out, "fast_recovery")
        self.assertEqual(attempts, ["medium", False])

    def test_streaming_ndjson_assembles_response_and_ignores_thinking_chunks(self):
        payloads = []

        class _FakeStreamResponse:
            def __init__(self, lines):
                self._lines = [(json.dumps(item) + "\n").encode("utf-8") for item in lines]
                self.closed = False

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_val, exc_tb):
                self.closed = True
                return None

            def readline(self):
                return self._lines.pop(0) if self._lines else b""

        def fake_urlopen(req, timeout=10):
            payloads.append(json.loads(req.data.decode("utf-8")))
            return _FakeStreamResponse(
                [
                    {"thinking": "step 1", "response": "", "done": False},
                    {"response": "hello ", "done": False},
                    {"response": "world", "done": True},
                ]
            )

        client = LocalOllamaClient()
        client.model = "gemma4:12b-it-q4_K_M"
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            out = client.generate("greet", think="medium")

        self.assertEqual(out, "hello world")
        self.assertIs(payloads[0]["stream"], True)

    def test_streaming_timeout_closes_response_and_recovers_with_think_false(self):
        attempts = []
        closed_streams = []

        class _SlowThinkingStream:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_val, exc_tb):
                closed_streams.append(True)
                return None

            def readline(self):
                raise TimeoutError("timed out")

        def fake_urlopen(req, timeout=10):
            body = json.loads(req.data.decode("utf-8"))
            attempts.append((body.get("think"), body.get("stream")))
            if body.get("think") is not False:
                return _SlowThinkingStream()
            return _FakeHttpResponse({"response": "stream_recovered"})

        client = LocalOllamaClient()
        client.model = "gemma4:12b-it-q4_K_M"
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            out = client.generate("fix bug", think="medium")

        self.assertEqual(out, "stream_recovered")
        self.assertEqual(attempts, [("medium", True), (False, True)])
        self.assertEqual(closed_streams, [True])

    def test_timeout_error_reports_active_retry_think_and_timeout(self):
        def fake_urlopen(req, timeout=10):
            raise TimeoutError("timed out")

        client = LocalOllamaClient()
        client.model = "gemma4:12b-it-q4_K_M"
        with (
            mock.patch("urllib.request.urlopen", side_effect=fake_urlopen),
            mock.patch.dict("os.environ", {"OLLAMA_TIMEOUT_NO_THINK": "123"}),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                client.generate("fix bug", think="medium")

        msg = str(ctx.exception)
        self.assertIn("123s", msg)
        self.assertIn("think=False", msg)

    def test_large_prompt_retry_scales_prefill_timeout_floor(self):
        seen_timeouts = []

        def fake_urlopen(req, timeout=10):
            seen_timeouts.append(timeout)
            body = json.loads(req.data.decode("utf-8"))
            if body.get("think") is not False:
                raise TimeoutError("timed out")
            return _FakeHttpResponse({"response": "ok"})

        client = LocalOllamaClient()
        client.model = "gemma4:12b-it-q4_K_M"
        large_prompt = "x" * 60_000
        with (
            mock.patch("urllib.request.urlopen", side_effect=fake_urlopen),
            mock.patch.dict("os.environ", {"OLLAMA_TIMEOUT_NO_THINK": "180"}),
        ):
            out = client.generate(large_prompt, think="medium")

        self.assertEqual(out, "ok")
        self.assertEqual(len(seen_timeouts), 2)
        self.assertGreaterEqual(seen_timeouts[1], 600.0)

    def test_http_unreachable_logs_error_without_spawning_cli(self):
        client = LocalOllamaClient()
        client.model = "gemma4:12b-it-q4_K_M"
        with (
            mock.patch("urllib.request.urlopen", side_effect=OSError("http down")),
            mock.patch("subprocess.run") as run_mock,
            self.assertLogs("swainiti.models.local_llm", level="ERROR") as logs,
            self.assertRaises(RuntimeError) as ctx,
        ):
            client.generate("hello", think="low")

        run_mock.assert_not_called()
        self.assertIn("Ollama is not running", str(ctx.exception))
        self.assertTrue(any("Ollama is not running" in msg for msg in logs.output))

    def test_base_agent_forwards_role_and_phase_think_to_local_gemma(self):
        client = LocalOllamaClient()
        client.model = "gemma4:12b-it-q4_K_M"
        observed = []

        def fake_generate(prompt, system_instruction="", *, think=None):
            observed.append(think)
            return "ok"

        with mock.patch.object(client, "generate", side_effect=fake_generate):
            PlannerAgent(client)._generate("plan")
            CodeCompletionVerifierAgent(client)._generate("verify")
            QAEngineerAgent(client)._generate("diag", phase="qa_diagnose")

        self.assertEqual(observed, ["medium", False, "high"])

    def test_task_context_and_task_json_record_model_calls_thinking_duration_and_attempts(self):
        import tempfile
        from pathlib import Path

        from swainiti.context import TaskContext, bind_task_context
        from swainiti.workspace import WorkspaceManager

        with tempfile.TemporaryDirectory() as tmpdir:
            repo = Path(tmpdir)
            tc = TaskContext(task="Demo", task_name="demo-trace", repo_path=str(repo))
            client = LocalOllamaClient()
            client.model = "gemma4:12b-it-q4_K_M"

            with mock.patch.object(client, "generate", return_value="ok"), bind_task_context(tc):
                PlannerAgent(client)._generate("plan")
                QAEngineerAgent(client)._generate("diag", phase="qa_diagnose")
                tc.record_attempt("qa_gate", 2)
                tc.record_attempt("review", 1)

            self.assertEqual(len(tc.model_calls), 2)
            self.assertEqual(tc.model_calls[0]["agent"], "Planner")
            self.assertEqual(tc.model_calls[0]["model"], "gemma4:12b-it-q4_K_M")
            self.assertEqual(tc.model_calls[0]["thinking_level"], "medium")
            self.assertGreaterEqual(tc.model_calls[0]["duration_seconds"], 0.0)
            self.assertEqual(tc.model_calls[1]["agent"], "QAEngineer")
            self.assertEqual(tc.model_calls[1]["thinking_level"], "high")
            self.assertEqual(tc.model_calls[1]["phase"], "qa_diagnose")

            self.assertEqual(tc.execution_stats["total_model_calls"], 2)
            self.assertEqual(tc.execution_stats["models_used"], ["gemma4:12b-it-q4_K_M"])
            self.assertEqual(tc.execution_stats["attempts"], {"qa_gate": 2, "review": 1})

            # Verify WorkspaceManager hoists execution_stats & model_calls to top level of task.json
            ws = WorkspaceManager(str(repo))
            ws.record_task_progress(
                tc.task_name,
                "qa_verification",
                {"status": "PASSED", "context": tc.to_dict()},
                task_description=tc.task,
            )
            saved = json.loads((repo / ".swainiti" / tc.task_name / "task.json").read_text("utf-8"))
            self.assertEqual(saved["execution_stats"]["total_model_calls"], 2)
            self.assertEqual(saved["execution_stats"]["attempts"]["qa_gate"], 2)
            self.assertEqual(len(saved["model_calls"]), 2)
            self.assertEqual(saved["model_calls"][0]["thinking_level"], "medium")


if __name__ == "__main__":
    unittest.main()
