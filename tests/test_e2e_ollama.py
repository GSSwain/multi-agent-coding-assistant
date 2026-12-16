import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "local" / "scripts" / "validate_ollama_e2e.py"
_SPEC = importlib.util.spec_from_file_location("validate_ollama_e2e", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
e2e = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(e2e)


class TestOllamaE2EValidator(unittest.TestCase):
    def test_default_task_prompt_clarifies_punctuation_without_suffix(self):
        self.assertIn('greet("Xavier-123!?")', e2e.DEFAULT_TASK_PROMPT)
        self.assertIn('"Hello, Xavier-123!?"', e2e.DEFAULT_TASK_PROMPT)
        self.assertIn("Do not add punctuation after the name", e2e.DEFAULT_TASK_PROMPT)

    def test_wait_for_ollama_ready_retries_until_healthy(self):
        attempts = {"count": 0}

        def fake_fetch(_url: str, timeout: float = 5.0):
            attempts["count"] += 1
            if attempts["count"] < 2:
                raise ConnectionRefusedError("starting up")
            return ["gemma4:e2b"]

        with (
            mock.patch.object(e2e, "fetch_ollama_models", side_effect=fake_fetch),
            mock.patch.object(e2e.time, "sleep"),
        ):
            models = e2e.wait_for_ollama_ready(
                "http://localhost:11434", wait_timeout=10.0, poll_interval=0.01
            )
        self.assertEqual(models, ["gemma4:e2b"])
        self.assertEqual(attempts["count"], 2)

    def test_wait_for_ollama_ready_fails_when_unreachable(self):
        with (
            mock.patch.object(
                e2e, "fetch_ollama_models", side_effect=ConnectionRefusedError("down")
            ),
            mock.patch.object(e2e.time, "sleep"),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                e2e.wait_for_ollama_ready(
                    "http://localhost:11434", wait_timeout=0.0, poll_interval=0.01
                )
        self.assertIn("Ollama readiness gate failed", str(ctx.exception))

    def test_resolve_target_model_precedence(self):
        installed = ["qwen3.5:35b-a3b", "gemma4:26b", "gemma4:31b"]
        # Explicit CLI model wins
        self.assertEqual(
            e2e.resolve_target_model(installed, cli_model="qwen2.5-coder:1.5b", env={}),
            "qwen2.5-coder:1.5b",
        )
        # MACA_E2E_OLLAMA_MODEL wins over OLLAMA_MODEL
        self.assertEqual(
            e2e.resolve_target_model(
                installed,
                cli_model=None,
                env={"MACA_E2E_OLLAMA_MODEL": "gemma4:31b", "OLLAMA_MODEL": "gemma4:26b"},
            ),
            "gemma4:31b",
        )
        # Installed gemma4* preferred over non-gemma models when no explicit env set
        self.assertEqual(
            e2e.resolve_target_model(installed, cli_model=None, env={}),
            "gemma4:26b",
        )
        # Falls back to first installed model if no gemma4 present
        self.assertEqual(
            e2e.resolve_target_model(["qwen2.5-coder:1.5b"], cli_model=None, env={}),
            "qwen2.5-coder:1.5b",
        )

    def test_ensure_ollama_model_ready_gates_on_daemon_and_warmup(self):
        output = io.StringIO()
        with (
            redirect_stdout(output),
            mock.patch.object(e2e, "wait_for_ollama_ready", return_value=["gemma4:e2b"]) as wait_m,
            mock.patch.object(e2e, "warmup_ollama_model", return_value="OK") as warmup_m,
        ):
            chosen = e2e.ensure_ollama_model_ready(
                ollama_url="http://localhost:11434",
                cli_model="gemma4:e2b",
                pull_if_missing=False,
            )
        self.assertEqual(chosen, "gemma4:e2b")
        wait_m.assert_called_once()
        warmup_m.assert_called_once()
        self.assertIn("[timing] Ollama server startup/readiness:", output.getvalue())
        self.assertIn("[timing] Ollama model check/pull:", output.getvalue())
        self.assertIn("[timing] Ollama model warmup ping:", output.getvalue())

    def test_main_reports_maca_e2e_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                workspace=tmp,
                start_server=False,
                server_log=None,
                ollama_url="http://localhost:11434",
                model="gemma4:e2b",
                pull=False,
                wait_timeout=60,
                ollama_timeout=30,
                num_ctx=1024,
                gate_only=False,
                e2e_timeout=60,
                keep_workspace=True,
            )
            output = io.StringIO()
            with (
                redirect_stdout(output),
                mock.patch.object(e2e, "parse_args", return_value=args),
                mock.patch.object(e2e, "ensure_ollama_model_ready", return_value="gemma4:e2b"),
                mock.patch.object(e2e, "run_maca_ollama_e2e"),
            ):
                self.assertEqual(e2e.main([]), 0)

        self.assertIn("[timing] MACA E2E run:", output.getvalue())

    def test_ensure_ollama_model_ready_fails_when_missing_without_pull(self):
        with mock.patch.object(e2e, "wait_for_ollama_ready", return_value=["gemma4:e2b"]):
            with self.assertRaises(RuntimeError) as ctx:
                e2e.ensure_ollama_model_ready(
                    ollama_url="http://localhost:11434",
                    cli_model="qwen2.5-coder:1.5b",
                    pull_if_missing=False,
                )
        self.assertIn("not installed", str(ctx.exception))

    def test_verify_no_mock_markers_rejects_mock_output(self):
        e2e.verify_no_mock_markers("Real Ollama generated greet.py successfully")
        with self.assertRaises(AssertionError):
            e2e.verify_no_mock_markers("Created output_gemma.py in workspace")
        with self.assertRaises(AssertionError):
            e2e.verify_no_mock_markers("# Generated by Local Gemma Agent (Mocked)")

    def test_verify_maca_artifacts_and_generated_greet_module(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            task_dir = ws / ".maca" / "create-greet"
            task_dir.mkdir(parents=True)
            (ws / ".maca" / "tasks.json").write_text(
                json.dumps([{"task_id": "1", "task_name": "create-greet", "status": "completed"}]),
                encoding="utf-8",
            )
            (task_dir / "plan.md").write_text("1. Create greet.py", encoding="utf-8")
            (task_dir / "progress.md").write_text("## Progress", encoding="utf-8")
            (task_dir / "task.json").write_text("{}", encoding="utf-8")
            (task_dir / "coder.todo").write_text("- [x] Create greet.py", encoding="utf-8")
            (ws / "greet.py").write_text(
                'def greet(name: str) -> str:\n    return f"Hello, {name}"\n',
                encoding="utf-8",
            )

            found_task_dir = e2e.verify_maca_artifacts(ws)
            self.assertEqual(found_task_dir, task_dir)
            greet_path = e2e.verify_generated_greet_module(ws, python_exe=sys.executable)
            self.assertEqual(greet_path, ws / "greet.py")

    def test_verify_generated_greet_module_accepts_promoted_subdirectory(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            nested = ws / "src" / "greet.py"
            nested.parent.mkdir(parents=True)
            nested.write_text(
                'def greet(name: str) -> str:\n    return f"Hello, {name}"\n',
                encoding="utf-8",
            )
            greet_path = e2e.verify_generated_greet_module(ws, python_exe=sys.executable)
            self.assertEqual(greet_path, nested)

    def test_verify_generated_greet_module_rejects_extra_punctuation(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "greet.py").write_text(
                'def greet(name: str) -> str:\n    return f"Hello, {name}!"\n',
                encoding="utf-8",
            )
            with self.assertRaises(AssertionError) as ctx:
                e2e.verify_generated_greet_module(ws, python_exe=sys.executable)
            self.assertIn('Expected exact greeting "Hello, MACA"', str(ctx.exception))

    def test_cross_os_local_build_scripts_exist(self):
        repo_root = Path(__file__).resolve().parents[1]
        self.assertTrue((repo_root / "local" / "scripts" / "build.sh").is_file())
        self.assertTrue((repo_root / "local" / "scripts" / "build.ps1").is_file())

    def test_verify_generated_greet_module_rejects_broken_syntax(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "greet.py").write_text("def greet(name:\n    return name\n", encoding="utf-8")
            with self.assertRaises(AssertionError) as ctx:
                e2e.verify_generated_greet_module(ws, python_exe=sys.executable)
            self.assertIn("invalid Python syntax", str(ctx.exception))

    def test_local_gemma_think_flag_and_400_fallback(self):
        import io
        import urllib.error

        from maca import maca_config as config
        from maca.models.local_gemma import LocalGemmaClient

        captured_payloads = []

        class _FakeResp:
            def __init__(self, body: dict):
                self._body = json.dumps(body).encode("utf-8")

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return self._body

        def fake_urlopen(req, timeout=None):
            payload = json.loads(req.data.decode("utf-8"))
            captured_payloads.append(payload)
            if "think" in payload:
                raise urllib.error.HTTPError(
                    req.full_url,
                    400,
                    "Bad Request",
                    hdrs=None,
                    fp=io.BytesIO(b'{"error":"does not support thinking"}'),
                )
            return _FakeResp({"response": "ok-without-think"})

        with (
            mock.patch.object(config, "MOCK_GEMMA_FALLBACK", False),
            mock.patch.object(config, "OLLAMA_THINK", False),
            mock.patch("urllib.request.urlopen", side_effect=fake_urlopen),
        ):
            client = LocalGemmaClient()
            out = client.generate("hello")

        self.assertEqual(out, "ok-without-think")
        self.assertEqual(len(captured_payloads), 2)
        self.assertIs(captured_payloads[0].get("think"), False)
        self.assertNotIn("think", captured_payloads[1])

    def test_warmup_retries_without_think_on_http_400(self):
        import io
        import os
        import urllib.error

        captured_payloads = []

        class _FakeResp:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return json.dumps({"response": "OK"}).encode("utf-8")

        def fake_urlopen(req, timeout=None):
            payload = json.loads(req.data.decode("utf-8"))
            captured_payloads.append(payload)
            if "think" in payload:
                raise urllib.error.HTTPError(
                    req.full_url,
                    400,
                    "Bad Request",
                    hdrs=None,
                    fp=io.BytesIO(b'{"error":"does not support thinking"}'),
                )
            return _FakeResp()

        with (
            mock.patch.dict(os.environ, {"OLLAMA_THINK": "false"}),
            mock.patch("urllib.request.urlopen", side_effect=fake_urlopen),
        ):
            reply = e2e.warmup_ollama_model("http://localhost:11434", "gemma3:1b-it-qat")

        self.assertEqual(reply, "OK")
        self.assertEqual(len(captured_payloads), 2)
        self.assertIs(captured_payloads[0].get("think"), False)
        self.assertNotIn("think", captured_payloads[1])


if __name__ == "__main__":
    unittest.main()
