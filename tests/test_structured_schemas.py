"""Unit tests for Issue #76: ADK input_schema/output_schema on Pydantic,
provider-native structured outputs (Ollama format, Gemini responseSchema,
Claude output_config), resilient JSON/JSONL parsers, and migrated control/triage agents.
"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
import urllib.error
from typing import Any
from unittest import mock

from pydantic import ValidationError

from maca import maca_config as config
from maca.agents.code_completion_verifier import CodeCompletionVerifierAgent
from maca.agents.qa import QAEngineerAgent
from maca.agents.reviewer import ReviewerAgent
from maca.agents.spec import SpecAgent
from maca.evaluator import ComplexityEvaluator
from maca.intent import INTENT_CONTINUE, INTENT_NEW_TASK, IntentClassifier
from maca.models.adk_bridge import run_adk_structured_agent
from maca.models.claude import ClaudeClient
from maca.models.gemini import GeminiClient
from maca.models.local_gemma import LocalGemmaClient
from maca.schemas import (
    QADiagnosisOutput,
    ReviewFinding,
    ReviewOutput,
    SubTaskSchema,
    TaskClassificationInput,
    TaskClassificationOutput,
    VerificationInput,
    VerificationOutput,
    parse_json_model,
    parse_jsonl_models,
    to_claude_json_schema,
    to_gemini_response_schema,
    to_ollama_format_schema,
)
from maca.task_dag import parse_spec_subtasks, render_subtasks_markdown
from maca.test_runner import BuildTestResult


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


class TestSchemaConversionsAndParsers(unittest.TestCase):
    def test_schema_conversions_inline_refs_for_ollama_gemini_and_claude(self):
        ollama_schema = to_ollama_format_schema(ReviewOutput)
        self.assertIsInstance(ollama_schema, dict)
        self.assertNotIn("$defs", ollama_schema)
        self.assertIn("findings", ollama_schema["properties"])
        self.assertEqual(ollama_schema["properties"]["findings"]["items"]["type"], "object")

        gemini_schema = to_gemini_response_schema(ReviewOutput)
        self.assertIsInstance(gemini_schema, dict)
        self.assertNotIn("additionalProperties", json.dumps(gemini_schema))
        self.assertNotIn("title", json.dumps(gemini_schema))

        claude_schema = to_claude_json_schema(ReviewOutput)
        self.assertIsInstance(claude_schema, dict)
        self.assertFalse(claude_schema["additionalProperties"])
        self.assertFalse(claude_schema["properties"]["findings"]["items"]["additionalProperties"])

    def test_parse_json_model_handles_raw_fenced_and_prose_wrapped_json(self):
        raw = 'Here is the verdict:\n```json\n{"done": false, "missing": ["Add tests"]}\n```'
        parsed = parse_json_model(raw, VerificationOutput)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertFalse(parsed.done)
        self.assertEqual(parsed.missing, ["Add tests"])

        prose = 'Result: {"complexity": "complex", "reason": "Spring Boot API"} thanks!'
        clf = parse_json_model(prose, TaskClassificationOutput)
        self.assertIsNotNone(clf)
        assert clf is not None
        self.assertEqual(clf.complexity, "COMPLEX")

    def test_parse_jsonl_models_recovers_valid_lines_across_corrupted_jsonl(self):
        noisy_jsonl = (
            "```jsonl\n"
            '{"id": "T1", "title": "Init build", "complexity": "SIMPLE", "depends_on": [], "files": ["build.gradle.kts"]}\n'
            "{corrupted line missing quotes\n"
            '{"id": "T2", "title": "Add service", "complexity": "MEDIUM", "depends_on": ["T1"], "files": ["src/Service.java"]}\n'
            "some stray prose line\n"
            "```\n"
        )
        items = parse_jsonl_models(noisy_jsonl, SubTaskSchema)
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0].id, "T1")
        self.assertEqual(items[1].depends_on, ["T1"])

        parsed_dag = parse_spec_subtasks(noisy_jsonl)
        self.assertEqual(len(parsed_dag), 2)
        self.assertEqual(parsed_dag[1].target_files, ("src/Service.java",))


class TestProviderNativeSchemaForwarding(unittest.TestCase):
    def setUp(self):
        self.old_mock = config.MOCK_GEMMA_FALLBACK
        config.MOCK_GEMMA_FALLBACK = False

    def tearDown(self):
        config.MOCK_GEMMA_FALLBACK = self.old_mock

    def test_ollama_client_forwards_format_schema_and_falls_back_on_http_400(self):
        sent_bodies: list[dict[str, Any]] = []

        def fake_open(req: Any, timeout: float = 30.0) -> _FakeHttpResponse:
            body = json.loads(req.data.decode("utf-8"))
            sent_bodies.append(body)
            if "format" in body:
                raise urllib.error.HTTPError(
                    req.full_url, 400, "Bad Request", hdrs=None, fp=io.BytesIO(b"bad format")
                )
            return _FakeHttpResponse(
                json.dumps({"response": '{"done": true, "missing": []}', "done": True}) + "\n"
            )

        client = LocalGemmaClient()
        client.model = "gemma4:e4b-it-qat"
        client.url = "http://127.0.0.1:11434"
        with mock.patch("maca.models.local_gemma.open_ollama_url", side_effect=fake_open):
            out = client.generate(
                "Verify",
                "Sys",
                think=False,
                response_schema=VerificationOutput,
            )
        self.assertIn('"done": true', out)
        # First call included native Ollama `format` JSON schema; fallback retried cleanly
        self.assertIn("format", sent_bodies[0])
        self.assertEqual(sent_bodies[0]["format"]["type"], "object")
        self.assertNotIn("format", sent_bodies[-1])

    def test_gemini_client_forwards_response_schema_and_falls_back_on_http_400(self):
        sent_bodies: list[dict[str, Any]] = []

        def fake_urlopen(req: Any, timeout: float = 30.0, context: Any = None) -> _FakeHttpResponse:
            body = json.loads(req.data.decode("utf-8"))
            sent_bodies.append(body)
            if len(sent_bodies) == 1:
                raise urllib.error.HTTPError(
                    req.full_url, 400, "Bad Request", hdrs=None, fp=io.BytesIO(b"schema error")
                )
            return _FakeHttpResponse(
                json.dumps(
                    {
                        "candidates": [
                            {"content": {"parts": [{"text": '{"approved": true, "findings": []}'}]}}
                        ]
                    }
                )
            )

        client = GeminiClient(model="gemini-2.5-flash")
        client.api_key = "test-key"
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            out = client.generate("Review", "Sys", response_schema=ReviewOutput)
        self.assertIn('"approved": true', out)
        self.assertEqual(sent_bodies[0]["generationConfig"]["responseMimeType"], "application/json")
        self.assertIn("responseSchema", sent_bodies[0]["generationConfig"])
        self.assertEqual(sent_bodies[1]["generationConfig"], {"temperature": 0.1})
        self.assertNotIn("responseSchema", sent_bodies[1]["generationConfig"])

    def test_claude_client_forwards_output_config_and_falls_back_on_http_400(self):
        sent_bodies: list[dict[str, Any]] = []

        def fake_urlopen(req: Any, timeout: float = 30.0, context: Any = None) -> _FakeHttpResponse:
            body = json.loads(req.data.decode("utf-8"))
            sent_bodies.append(body)
            if len(sent_bodies) == 1:
                raise urllib.error.HTTPError(
                    req.full_url, 400, "Bad Request", hdrs=None, fp=io.BytesIO(b"unsupported")
                )
            return _FakeHttpResponse(
                json.dumps(
                    {
                        "content": [
                            {
                                "type": "text",
                                "text": '{"target": "QA", "root_cause": "bad import", "fix_instructions": "fix"}',
                            }
                        ]
                    }
                )
            )

        client = ClaudeClient()
        client.api_key = "test-key"
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            out = client.generate("Diagnose", "Sys", response_schema=QADiagnosisOutput)
        self.assertIn('"target": "QA"', out)
        self.assertEqual(sent_bodies[0]["output_config"]["format"]["type"], "json_schema")
        self.assertFalse(
            sent_bodies[0]["output_config"]["format"]["schema"]["additionalProperties"]
        )
        self.assertNotIn("output_config", sent_bodies[1])


class TestAdkBridgeAndMigratedAgents(unittest.TestCase):
    def setUp(self):
        self.old_mock = config.MOCK_GEMMA_FALLBACK
        config.MOCK_GEMMA_FALLBACK = False

    def tearDown(self):
        config.MOCK_GEMMA_FALLBACK = self.old_mock

    def test_adk_bridge_validates_input_schema_and_forwards_output_schema_hybrid(self):
        class CapturingClient:
            model = "fake-gemma"

            def __init__(self) -> None:
                self.seen_prompt = ""
                self.seen_schema: Any = None

            def generate(
                self,
                prompt: str,
                system_instruction: str = "",
                *,
                response_schema: Any = None,
            ) -> str:
                self.seen_prompt = prompt
                self.seen_schema = response_schema
                return '{"done": true, "missing": []}'

        client = CapturingClient()
        raw_code = 'def greet(name: str) -> str:\n    return f"Hello, {name}!"\n'
        parsed, _ = run_adk_structured_agent(
            name="CodeCompletionVerifier",
            client=client,
            system_instruction="Verify completion.",
            input_schema=VerificationInput,
            output_schema=VerificationOutput,
            input_data={
                "task_description": "Create greet.py",
                "spec": "1. greet.py",
                "generated_files": {"greet.py": raw_code},
            },
            rendered_prompt=f"--- FILE: greet.py ---\n{raw_code}",
        )
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertTrue(parsed.done)
        self.assertIs(client.seen_schema, VerificationOutput)
        # Hybrid rendering keeps raw unescaped source code (no JSON-escaped \" or \\n)
        self.assertIn('return f"Hello, {name}!"', client.seen_prompt)
        self.assertNotIn('\\"Hello', client.seen_prompt)

        # Invalid input_schema data fails Pydantic validation immediately
        with self.assertRaises(ValidationError):
            run_adk_structured_agent(
                name="TaskClassifier",
                client=client,
                system_instruction="Classify.",
                input_schema=TaskClassificationInput,
                output_schema=TaskClassificationOutput,
                input_data={},
            )

    def test_adk_bridge_preserves_literal_braces_in_system_instruction(self):
        class EchoClient:
            model = "fake-gemma"

            def __init__(self) -> None:
                self.seen_system = ""

            def generate(
                self,
                prompt: str,
                system_instruction: str = "",
                *,
                response_schema: Any = None,
            ) -> str:
                self.seen_system = system_instruction
                return '{"done": true, "missing": []}'

        client = EchoClient()
        sys_inst = "Verify Go `GET /tasks/{id}` routes and `{id}` path params without ADK template KeyError."
        parsed, _ = run_adk_structured_agent(
            name="Reviewer",
            client=client,
            system_instruction=sys_inst,
            input_schema=VerificationInput,
            output_schema=VerificationOutput,
            input_data={
                "task_description": "Create Go API",
                "spec": "1. handlers.go",
                "generated_files": {"handlers.go": "package main\n"},
            },
        )
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertTrue(parsed.done)
        self.assertEqual(client.seen_system, sys_inst)

    def test_migrated_control_and_triage_agents_use_structured_schemas(self):
        # 1. IntentClassifier structured I/O
        intent_clf = IntentClassifier()
        cont = intent_clf.identify_structured("continue where we left off")
        self.assertEqual(cont.intent, INTENT_CONTINUE)
        self.assertEqual(cont.target, "continue where we left off")
        new_t = intent_clf.identify_structured("Build a REST API")
        self.assertEqual(new_t.intent, INTENT_NEW_TASK)

        # 2. ComplexityEvaluator structured JSON + framework guardrail
        evaluator = ComplexityEvaluator()
        evaluator.gemma_client = mock.MagicMock()
        evaluator.gemma_client.generate.return_value = (
            '{"complexity": "SIMPLE", "reason": "small app"}'
        )
        self.assertEqual(evaluator.evaluate("Build a Spring Boot Gradle hello API"), "COMPLEX")
        self.assertEqual(evaluator.evaluate("Write greet.py"), "SIMPLE")

        with tempfile.TemporaryDirectory(prefix="maca-struct-agents-") as tmpdir:
            # 3. CodeCompletionVerifier structured output
            v_client = mock.MagicMock()
            v_client.api_key = "k"
            v_client.generate.return_value = '{"done": false, "missing": ["Add README.md"]}'
            verifier = CodeCompletionVerifierAgent(v_client, repo_path=tmpdir)
            done, fb = verifier.validate(
                "Create calc.py",
                "# Spec",
                {
                    "calc.py": "def add(a, b): return a + b\n",
                    "test_calc.py": (
                        "import unittest\nfrom calc import add\n"
                        "class T(unittest.TestCase):\n"
                        "    def test_add(self): self.assertEqual(add(1, 2), 3)\n"
                    ),
                },
            )
            self.assertFalse(done)
            self.assertIn("Add README.md", fb)

            # 4. QAEngineer.diagnose_failure structured output
            q_client = mock.MagicMock()
            q_client.generate.return_value = (
                '{"target": "CODER", "root_cause": "off by one", '
                '"fix_instructions": ["Return a + b instead of a + b + 1"]}'
            )
            qa = QAEngineerAgent(q_client, repo_path=tmpdir)
            diag = qa.diagnose_failure(
                "Build calc",
                "# Spec",
                {"calc.py": "def add(a, b): return a + b + 1\n"},
                BuildTestResult(
                    compiled=True,
                    built=True,
                    tests_passed=False,
                    exit_code=1,
                    tests_run=1,
                    failures=1,
                    stderr="AssertionError: 4 != 3",
                    summary="Tests failed",
                ),
            )
            self.assertEqual(diag["target"], "CODER")
            self.assertIn("Return a + b", diag["fix_instructions"])

            # 5. SpecAgent.simplify_complex_subtasks structured SpecDAGOutput
            s_client = mock.MagicMock()
            s_client.generate.return_value = json.dumps(
                {
                    "tasks": [
                        {
                            "id": "T1",
                            "title": "Create model",
                            "complexity": "SIMPLE",
                            "depends_on": [],
                            "files": ["model.py"],
                            "description": "Define data model.",
                        },
                        {
                            "id": "T2",
                            "title": "Add unit tests",
                            "complexity": "SIMPLE",
                            "depends_on": ["T1"],
                            "files": ["tests/test_model.py"],
                            "description": "Verify data model.",
                        },
                    ]
                }
            )
            spec_agent = SpecAgent(s_client, repo_path=tmpdir)
            orig_spec = (
                "## Public Interfaces & Integration Contracts\nKeep exact API.\n\n"
                "## Implementation Tasks\n"
                "- **T1**: Build everything [COMPLEXITY: COMPLEX] [DEPENDS: none] [FILES: model.py]\n"
                "  Do everything.\n\n"
                "## Automated Testing Specification\nRun unittest.\n"
            )
            refined = spec_agent.simplify_complex_subtasks(orig_spec, "Build model")
            self.assertIn("## Public Interfaces & Integration Contracts", refined)
            self.assertIn("## Automated Testing Specification", refined)
            tasks = parse_spec_subtasks(refined)
            self.assertEqual([t.complexity for t in tasks], ["SIMPLE", "SIMPLE"])
            self.assertIn(
                "- **T1**:", render_subtasks_markdown([SubTaskSchema(id="T1", title="X")])
            )

            # 6. ReviewerAgent structured ReviewOutput (approved=False and approved=True)
            r_client = mock.MagicMock()
            r_client.generate.return_value = ReviewOutput(
                approved=False,
                summary="Needs null guard.",
                findings=[
                    ReviewFinding(
                        severity="MAJOR",
                        file="calc.py",
                        summary="Missing input validation",
                        suggestion="Check for None",
                    )
                ],
            ).model_dump_json()
            reviewer = ReviewerAgent(r_client, repo_path=tmpdir)
            rep = reviewer.run("Build calc", {"calc.py": "def add(a, b): return a + b\n"})
            self.assertFalse(reviewer.is_approved(rep))
            self.assertIn("[MAJOR] `calc.py`", rep)
            self.assertIsNotNone(reviewer.last_review_output)
            assert reviewer.last_review_output is not None
            self.assertFalse(reviewer.last_review_output.approved)

            r_client.generate.return_value = (
                '{"approved": true, "summary": "Clean.", "findings": []}'
            )
            rep_ok = reviewer.run("Build calc", {"calc.py": "def add(a, b): return a + b\n"})
            self.assertTrue(reviewer.is_approved(rep_ok))


if __name__ == "__main__":
    unittest.main()
