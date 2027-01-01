"""Unit tests for Issue #88: default LLM temperature (0.1) across config, clients, bridge, and telemetry."""

from __future__ import annotations

import importlib
import io
import json
import os
import unittest
import urllib.error
from typing import Any
from unittest import mock

from swainiti import swainiti_config as config
from swainiti.agents.base import BaseAgent
from swainiti.context import TaskContext, bind_task_context
from swainiti.evaluator import ComplexityEvaluator
from swainiti.models.adk_bridge import invoke_client_generate, run_adk_structured_agent
from swainiti.models.claude import ClaudeClient
from swainiti.models.gemini import GeminiClient
from swainiti.models.local_llm import LocalOllamaClient
from swainiti.schemas import (
    QADiagnosisOutput,
    ReviewOutput,
    TaskClassificationInput,
    TaskClassificationOutput,
    VerificationOutput,
)


class _FakeHttpResponse:
    def __init__(self, body: str):
        self._buf = io.BytesIO(body.encode("utf-8"))

    def read(self) -> bytes:
        return self._buf.read()

    def readline(self) -> bytes:
        return self._buf.readline()

    def __enter__(self) -> "_FakeHttpResponse":
        return self

    def __exit__(self, *args: Any) -> None:
        return None


class _DummyAgent(BaseAgent):
    def _build_system_instruction(self, *args: Any, **kwargs: Any) -> str:
        return "You are a test agent."

    def _build_prompt(self, *args: Any, **kwargs: Any) -> str:
        return "Hello"


class TestTemperatureConfig(unittest.TestCase):
    def test_default_llm_temperature_is_0_1(self):
        self.assertEqual(config.DEFAULT_LLM_TEMPERATURE, 0.1)
        self.assertEqual(config.LLM_TEMPERATURE, 0.1)

    def test_parse_llm_temperature_handles_valid_and_invalid_values(self):
        self.assertEqual(config.parse_llm_temperature("0"), 0.0)
        self.assertEqual(config.parse_llm_temperature("0.0"), 0.0)
        self.assertEqual(config.parse_llm_temperature("0.25"), 0.25)
        self.assertEqual(config.parse_llm_temperature(1), 1.0)
        self.assertEqual(config.parse_llm_temperature(1.5), 1.5)

        # Invalid or negative inputs fall back to default 0.1
        for bad in (None, "", "  ", "-0.1", -1.0, "abc", "nan", "inf", "-inf", True, False):
            self.assertEqual(config.parse_llm_temperature(bad), 0.1, f"Failed for {bad!r}")

    def test_resolve_llm_temperature_respects_override_and_clamping(self):
        old_temp = config.LLM_TEMPERATURE
        try:
            config.LLM_TEMPERATURE = 0.1
            self.assertEqual(config.resolve_llm_temperature(), 0.1)
            self.assertEqual(config.resolve_llm_temperature(0.0), 0.0)
            self.assertEqual(config.resolve_llm_temperature(0.6), 0.6)
            self.assertEqual(config.resolve_llm_temperature(1.8, max_value=1.0), 1.0)
            self.assertEqual(config.resolve_llm_temperature(2.5, max_value=2.0), 2.0)

            config.LLM_TEMPERATURE = 1.4
            self.assertEqual(config.resolve_llm_temperature(), 1.4)
            self.assertEqual(config.resolve_llm_temperature(max_value=1.0), 1.0)
            # Invalid override falls back to configured LLM_TEMPERATURE (clamped if needed)
            self.assertEqual(config.resolve_llm_temperature(-0.5, max_value=1.0), 1.0)
        finally:
            config.LLM_TEMPERATURE = old_temp

    def test_env_var_configures_llm_temperature_on_module_reload(self):
        try:
            with mock.patch.dict(os.environ, {"SWAINITI_LLM_TEMPERATURE": "0.35"}, clear=False):
                importlib.reload(config)
                self.assertEqual(config.LLM_TEMPERATURE, 0.35)
            with mock.patch.dict(os.environ, {"SWAINITI_LLM_TEMPERATURE": "-2"}, clear=False):
                importlib.reload(config)
                self.assertEqual(config.LLM_TEMPERATURE, 0.1)
        finally:
            with mock.patch.dict(os.environ, {"SWAINITI_LLM_TEMPERATURE": ""}, clear=False):
                importlib.reload(config)


class TestClientTemperatures(unittest.TestCase):
    def setUp(self):
        self.old_temp = config.LLM_TEMPERATURE
        self.old_num_ctx = config.OLLAMA_NUM_CTX
        config.LLM_TEMPERATURE = 0.1

    def tearDown(self):
        config.LLM_TEMPERATURE = self.old_temp
        config.OLLAMA_NUM_CTX = self.old_num_ctx

    def test_ollama_client_sends_default_and_override_temperature_with_and_without_num_ctx(self):
        sent_bodies: list[dict[str, Any]] = []

        def fake_open(req: Any, timeout: float = 30.0) -> _FakeHttpResponse:
            sent_bodies.append(json.loads(req.data.decode("utf-8")))
            return _FakeHttpResponse(json.dumps({"response": "ok", "done": True}) + "\n")

        client = LocalOllamaClient()
        client.model = "gemma4:e4b-it-qat"
        client.url = "http://127.0.0.1:11434"

        with mock.patch("swainiti.models.local_llm.open_ollama_url", side_effect=fake_open):
            config.OLLAMA_NUM_CTX = 8192
            client.generate("Prompt 1", "Sys", think=False)

            config.OLLAMA_NUM_CTX = 0
            client.generate("Prompt 2", "Sys", think=False)

            client.generate("Prompt 3", "Sys", think=False, temperature=0.45)

        self.assertEqual(sent_bodies[0]["options"]["temperature"], 0.1)
        self.assertEqual(sent_bodies[0]["options"]["num_ctx"], 8192)
        self.assertEqual(
            sent_bodies[1]["options"],
            {"temperature": 0.1, "repeat_penalty": config.OLLAMA_REPEAT_PENALTY},
        )
        self.assertEqual(sent_bodies[2]["options"]["temperature"], 0.45)

    def test_ollama_client_preserves_temperature_across_400_fallback(self):
        sent_bodies: list[dict[str, Any]] = []

        def fake_open(req: Any, timeout: float = 30.0) -> _FakeHttpResponse:
            body = json.loads(req.data.decode("utf-8"))
            sent_bodies.append(body)
            if "format" in body:
                raise urllib.error.HTTPError(
                    req.full_url, 400, "Bad Request", hdrs=None, fp=io.BytesIO(b"bad format")
                )
            return _FakeHttpResponse(json.dumps({"response": "ok", "done": True}) + "\n")

        client = LocalOllamaClient()
        client.model = "gemma4:e4b-it-qat"
        client.url = "http://127.0.0.1:11434"

        with mock.patch("swainiti.models.local_llm.open_ollama_url", side_effect=fake_open):
            client.generate("Verify", "Sys", think=False, response_schema=VerificationOutput)

        self.assertEqual(sent_bodies[0]["options"]["temperature"], 0.1)
        self.assertEqual(sent_bodies[-1]["options"]["temperature"], 0.1)

    def test_gemini_client_sends_default_override_and_clamped_temperature(self):
        sent_bodies: list[dict[str, Any]] = []

        def fake_urlopen(req: Any, timeout: float = 30.0, context: Any = None) -> _FakeHttpResponse:
            sent_bodies.append(json.loads(req.data.decode("utf-8")))
            return _FakeHttpResponse(
                json.dumps({"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})
            )

        client = GeminiClient(model="gemini-4-hydrogen")
        client.api_key = "test-key"

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            client.generate("Hello", "Sys")
            client.generate("Hello", "Sys", temperature=0.3)
            client.generate("Hello", "Sys", temperature=3.0)

        self.assertEqual(sent_bodies[0]["generationConfig"], {"temperature": 0.1})
        self.assertEqual(sent_bodies[1]["generationConfig"], {"temperature": 0.3})
        self.assertEqual(sent_bodies[2]["generationConfig"], {"temperature": 2.0})

    def test_gemini_client_400_fallback_drops_schema_first_then_generation_config(self):
        sent_bodies: list[dict[str, Any]] = []

        def fake_urlopen(req: Any, timeout: float = 30.0, context: Any = None) -> _FakeHttpResponse:
            body = json.loads(req.data.decode("utf-8"))
            sent_bodies.append(body)
            if len(sent_bodies) in (1, 2):
                raise urllib.error.HTTPError(
                    req.full_url, 400, "Bad Request", hdrs=None, fp=io.BytesIO(b"bad config")
                )
            return _FakeHttpResponse(
                json.dumps({"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})
            )

        client = GeminiClient(model="gemini-4-hydrogen")
        client.api_key = "test-key"

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            out = client.generate("Review", "Sys", response_schema=ReviewOutput)

        self.assertEqual(out, "ok")
        self.assertEqual(len(sent_bodies), 3)
        # Attempt 1: schema + temperature
        self.assertEqual(sent_bodies[0]["generationConfig"]["temperature"], 0.1)
        self.assertIn("responseSchema", sent_bodies[0]["generationConfig"])
        # Attempt 2: schema dropped, temperature preserved
        self.assertEqual(sent_bodies[1]["generationConfig"], {"temperature": 0.1})
        # Attempt 3: generationConfig dropped completely when still 400
        self.assertNotIn("generationConfig", sent_bodies[2])

    def test_claude_client_sends_default_clamped_temperature_and_preserves_on_schema_fallback(self):
        sent_bodies: list[dict[str, Any]] = []

        def fake_urlopen(req: Any, timeout: float = 30.0, context: Any = None) -> _FakeHttpResponse:
            body = json.loads(req.data.decode("utf-8"))
            sent_bodies.append(body)
            if "output_config" in body:
                raise urllib.error.HTTPError(
                    req.full_url, 400, "Bad Request", hdrs=None, fp=io.BytesIO(b"bad schema")
                )
            return _FakeHttpResponse(json.dumps({"content": [{"type": "text", "text": "ok"}]}))

        client = ClaudeClient()
        client.api_key = "test-key"

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            client.generate("Diagnose", "Sys", response_schema=QADiagnosisOutput)
            client.generate("Creative", "Sys", temperature=1.8)

        # Call 1 (with schema) and its fallback both keep default temperature 0.1
        self.assertEqual(sent_bodies[0]["temperature"], 0.1)
        self.assertIn("output_config", sent_bodies[0])
        self.assertEqual(sent_bodies[1]["temperature"], 0.1)
        self.assertNotIn("output_config", sent_bodies[1])
        # Call 2 clamped to Claude's max 1.0
        self.assertEqual(sent_bodies[2]["temperature"], 1.0)


class TestBridgeAgentAndTelemetryTemperature(unittest.TestCase):
    def setUp(self):
        self.old_temp = config.LLM_TEMPERATURE
        config.LLM_TEMPERATURE = 0.1

    def tearDown(self):
        config.LLM_TEMPERATURE = self.old_temp

    def test_adk_bridge_forwards_temperature_when_supported_and_skips_for_legacy_clients(self):
        class TempAwareClient:
            model = "fake-temp"

            def __init__(self) -> None:
                self.seen_temp: Any = None

            def generate(
                self,
                prompt: str,
                system_instruction: str = "",
                *,
                response_schema: Any = None,
                temperature: Any = None,
            ) -> str:
                self.seen_temp = temperature
                return '{"complexity": "SIMPLE", "reason": "ok"}'

        class LegacyClient:
            model = "fake-legacy"

            def generate(self, prompt: str, system_instruction: str = "") -> str:
                return '{"complexity": "SIMPLE", "reason": "ok"}'

        aware = TempAwareClient()
        invoke_client_generate(aware, "hi", "sys", temperature=0.25)
        self.assertEqual(aware.seen_temp, 0.25)

        aware2 = TempAwareClient()
        parsed, _ = run_adk_structured_agent(
            name="ComplexityEvaluator",
            client=aware2,
            system_instruction="Classify",
            input_schema=TaskClassificationInput,
            output_schema=TaskClassificationOutput,
            input_data={"task_description": "hello", "is_framework_hint": False},
            temperature=0.05,
        )
        self.assertIsNotNone(parsed)
        self.assertEqual(aware2.seen_temp, 0.05)

        legacy = LegacyClient()
        out = invoke_client_generate(legacy, "hi", "sys", temperature=0.25)
        self.assertIn("SIMPLE", out)

    def test_base_agent_and_evaluator_record_temperature_in_task_context(self):
        class FakeClient:
            model = "fake-gemma"

            def __init__(self) -> None:
                self.seen_temps: list[Any] = []

            def generate(
                self,
                prompt: str,
                system_instruction: str = "",
                *,
                temperature: Any = None,
            ) -> str:
                self.seen_temps.append(temperature)
                return '{"complexity": "SIMPLE", "reason": "single file"}'

        tc = TaskContext(task="hello", task_name="hello-task", repo_path=".")
        fake = FakeClient()
        agent = _DummyAgent("TestAgent", fake)

        with bind_task_context(tc):
            agent._generate("Write hi", "Sys")
            agent._generate("Write hi", "Sys", temperature=0.3)

            ev = ComplexityEvaluator()
            ev.gemma_client = fake  # type: ignore[assignment]
            ev.evaluate("Write a greet function")

        self.assertEqual(len(tc.model_calls), 3)
        self.assertEqual(tc.model_calls[0]["temperature"], 0.1)
        self.assertEqual(tc.model_calls[1]["temperature"], 0.3)
        self.assertEqual(tc.model_calls[2]["temperature"], 0.1)
        self.assertEqual(fake.seen_temps[1], 0.3)

    def test_base_agent_records_deepseek_r1_profile_min_temperature_in_telemetry(self):
        ds_client = LocalOllamaClient(model="deepseek-r1:14b")
        agent = _DummyAgent("DeepSeekAgent", ds_client)
        tc = TaskContext(task="hello", task_name="ds-temp-task", repo_path=".")

        with (
            mock.patch.object(ds_client, "generate", return_value="ok"),
            bind_task_context(tc),
        ):
            agent._generate("Write hi", "Sys")
            agent._generate("Write hi", "Sys", temperature=0.2)

        self.assertEqual(len(tc.model_calls), 2)
        self.assertEqual(tc.model_calls[0]["temperature"], 0.5)
        self.assertEqual(tc.model_calls[1]["temperature"], 0.2)


if __name__ == "__main__":
    unittest.main()
