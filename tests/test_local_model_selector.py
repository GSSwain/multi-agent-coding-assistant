import io
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest import mock

from swainiti import swainiti_config as config
from swainiti.local_model_selector import (
    MODEL_12B,
    MODEL_26B,
    MODEL_31B,
    MODEL_E2B,
    MODEL_E4B,
    OS_HEADROOM_GB,
    _detect_proc_meminfo_bytes,
    default_local_model_config_path,
    detect_total_memory_gb,
    load_local_model_config,
    main,
    select_gemma_model,
    write_local_model_config,
)
from swainiti.models.local_llm import LocalOllamaClient


class TestLocalModelSelectionTiers(unittest.TestCase):
    def test_memory_tiers_with_default_headroom(self):
        cases = [
            (64.0, MODEL_31B, 131072, 54.0, ">36GB", True),
            (37.0, MODEL_31B, 131072, 27.0, ">36GB", True),
            (36.0, MODEL_26B, 65536, 26.0, "24-36GB", True),
            (25.0, MODEL_26B, 65536, 15.0, "24-36GB", True),
            (24.0, MODEL_12B, 32768, 14.0, "10-24GB", True),
            (18.0, MODEL_12B, 32768, 8.0, "10-24GB", True),
            (12.0, MODEL_12B, 32768, 2.0, "10-24GB", True),
            (10.0, MODEL_E4B, 16384, 0.0, "8-10GB", True),
            (8.0, MODEL_E4B, 16384, 0.0, "8-10GB", True),
            (7.0, MODEL_E2B, 16384, 0.0, "6-8GB", True),
            (6.0, MODEL_E2B, 16384, 0.0, "6-8GB", True),
            (4.0, "", 0, 0.0, "<6GB_unsupported", False),
        ]
        for (
            total_gb,
            expected_model,
            expected_ctx,
            expected_budget,
            expected_tier,
            expected_supported,
        ) in cases:
            with self.subTest(total_gb=total_gb):
                sel = select_gemma_model(total_memory_gb=total_gb)
                self.assertEqual(sel.total_memory_gb, total_gb)
                self.assertEqual(sel.os_headroom_gb, OS_HEADROOM_GB)
                self.assertEqual(sel.model_budget_gb, expected_budget)
                self.assertEqual(sel.model, expected_model)
                self.assertEqual(sel.num_ctx, expected_ctx)
                self.assertEqual(sel.kv_cache_type, "q8_0")
                self.assertTrue(sel.flash_attention)
                self.assertEqual(sel.tier, expected_tier)
                self.assertEqual(sel.supported, expected_supported)
                self.assertFalse(sel.overridden)
                if not expected_supported:
                    self.assertIn("at least 8 GB RAM", sel.reason)

    def test_none_memory_falls_back_to_e2b(self):
        with mock.patch("swainiti.local_model_selector.detect_total_memory_gb", return_value=None):
            sel = select_gemma_model(total_memory_gb=None)
        self.assertIsNone(sel.total_memory_gb)
        self.assertEqual(sel.os_headroom_gb, OS_HEADROOM_GB)
        self.assertEqual(sel.model_budget_gb, 0.0)
        self.assertEqual(sel.model, MODEL_E2B)
        self.assertEqual(sel.num_ctx, 16384)
        self.assertEqual(sel.kv_cache_type, "q8_0")
        self.assertTrue(sel.flash_attention)
        self.assertTrue(sel.supported)
        self.assertFalse(sel.overridden)

    def test_custom_headroom_adjusts_budget_and_tier(self):
        sel = select_gemma_model(total_memory_gb=40.0, headroom_gb=16.0)
        self.assertEqual(sel.os_headroom_gb, 16.0)
        self.assertEqual(sel.model_budget_gb, 24.0)
        self.assertEqual(sel.model, MODEL_26B)
        self.assertEqual(sel.num_ctx, 65536)

    def test_override_model_sets_overridden_flag_and_context(self):
        sel_known = select_gemma_model(total_memory_gb=32.0, override_model="gemma4:custom")
        self.assertTrue(sel_known.overridden)
        self.assertTrue(sel_known.supported)
        self.assertEqual(sel_known.model, "gemma4:custom")
        self.assertEqual(sel_known.num_ctx, 65536)
        self.assertEqual(sel_known.kv_cache_type, "q8_0")
        self.assertTrue(sel_known.flash_attention)

        sel_low = select_gemma_model(total_memory_gb=4.0, override_model="gemma4:custom")
        self.assertTrue(sel_low.overridden)
        self.assertTrue(sel_low.supported)
        self.assertEqual(sel_low.num_ctx, 16384)

        with mock.patch("swainiti.local_model_selector.detect_total_memory_gb", return_value=None):
            sel_unknown = select_gemma_model(total_memory_gb=None, override_model="gemma4:custom")
        self.assertTrue(sel_unknown.overridden)
        self.assertEqual(sel_unknown.model, "gemma4:custom")
        self.assertEqual(sel_unknown.num_ctx, 16384)


class TestMemoryDetectionProbes(unittest.TestCase):
    def test_proc_meminfo_parser(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            meminfo = Path(tmpdir) / "meminfo"
            meminfo.write_text(
                "MemTotal:       33554432 kB\nMemFree:        16777216 kB\n",
                encoding="utf-8",
            )
            detected_bytes = _detect_proc_meminfo_bytes(meminfo)
            self.assertEqual(detected_bytes, 33554432 * 1024)

    def test_detect_total_memory_gb_sysconf_and_sysctl_fallbacks(self):
        with ExitStack() as stack:
            stack.enter_context(mock.patch("swainiti.local_model_selector.os.name", "posix"))
            stack.enter_context(mock.patch("swainiti.local_model_selector.sys.platform", "linux"))
            stack.enter_context(
                mock.patch(
                    "swainiti.local_model_selector._detect_proc_meminfo_bytes",
                    return_value=None,
                )
            )
            stack.enter_context(
                mock.patch(
                    "swainiti.local_model_selector._detect_sysconf_memory_bytes",
                    return_value=16 * (1024**3),
                )
            )
            self.assertEqual(detect_total_memory_gb(), 16.0)

        sysctl_ok = subprocess.CompletedProcess(
            args=["sysctl", "-n", "hw.memsize"],
            returncode=0,
            stdout=str(32 * (1024**3)) + "\n",
            stderr="",
        )
        with ExitStack() as stack:
            stack.enter_context(mock.patch("swainiti.local_model_selector.os.name", "posix"))
            stack.enter_context(mock.patch("swainiti.local_model_selector.sys.platform", "unix"))
            stack.enter_context(
                mock.patch(
                    "swainiti.local_model_selector._detect_proc_meminfo_bytes",
                    return_value=None,
                )
            )
            stack.enter_context(
                mock.patch(
                    "swainiti.local_model_selector._detect_sysconf_memory_bytes",
                    return_value=None,
                )
            )
            stack.enter_context(mock.patch("shutil.which", return_value="/usr/sbin/sysctl"))
            stack.enter_context(mock.patch("subprocess.run", return_value=sysctl_ok))
            self.assertEqual(detect_total_memory_gb(), 32.0)

    def test_detect_total_memory_gb_windows_branch(self):
        with ExitStack() as stack:
            stack.enter_context(mock.patch("swainiti.local_model_selector.os.name", "nt"))
            stack.enter_context(
                mock.patch(
                    "swainiti.local_model_selector._detect_windows_memory_bytes",
                    return_value=24 * (1024**3),
                )
            )
            self.assertEqual(detect_total_memory_gb(), 24.0)


class TestConfigPersistenceAndCli(unittest.TestCase):
    def test_config_write_and_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "nested" / "local_model.env"
            sel = select_gemma_model(total_memory_gb=32.0)
            written = write_local_model_config(sel, path=cfg_path)
            self.assertEqual(written, cfg_path)
            self.assertTrue(cfg_path.is_file())

            loaded = load_local_model_config(path=cfg_path)
            self.assertEqual(loaded["OLLAMA_MODEL"], MODEL_26B)
            self.assertEqual(loaded["OLLAMA_NUM_CTX"], "65536")
            self.assertEqual(loaded["OLLAMA_KV_CACHE_TYPE"], "q8_0")
            self.assertEqual(loaded["OLLAMA_FLASH_ATTENTION"], "1")

            with mock.patch.dict(os.environ, {"SWAINITI_LOCAL_MODEL_CONFIG": str(cfg_path)}):
                self.assertEqual(default_local_model_config_path(), cfg_path)
                self.assertEqual(load_local_model_config()["OLLAMA_MODEL"], MODEL_26B)

    def test_load_missing_config_returns_empty_dict(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            missing = Path(tmpdir) / "does_not_exist.env"
            self.assertEqual(load_local_model_config(path=missing), {})

    def test_cli_formats_and_write_config(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "out.env"

            # JSON format + write-config
            buf_json = io.StringIO()
            with redirect_stdout(buf_json):
                rc = main(
                    [
                        "--memory-gb",
                        "40",
                        "--format",
                        "json",
                        "--write-config",
                        "--config-path",
                        str(cfg_path),
                    ]
                )
            self.assertEqual(rc, 0)
            data = json.loads(buf_json.getvalue())
            self.assertEqual(data["model"], MODEL_31B)
            self.assertEqual(data["num_ctx"], 131072)
            self.assertEqual(data["model_budget_gb"], 30.0)
            self.assertEqual(load_local_model_config(cfg_path)["OLLAMA_MODEL"], MODEL_31B)

            # Shell format (18 GB -> 12B Q4_K_M @ 32K ctx)
            buf_shell = io.StringIO()
            with redirect_stdout(buf_shell):
                rc_shell = main(["--memory-gb", "18", "--format", "shell"])
            self.assertEqual(rc_shell, 0)
            shell_out = buf_shell.getvalue()
            self.assertIn("SELECTED_OLLAMA_MODEL=", shell_out)
            self.assertIn(MODEL_12B, shell_out)
            self.assertIn("SELECTED_OLLAMA_NUM_CTX=32768", shell_out)
            self.assertIn("SELECTED_OLLAMA_KV_CACHE_TYPE=q8_0", shell_out)
            self.assertIn("SELECTED_OLLAMA_FLASH_ATTENTION=1", shell_out)
            self.assertIn("SELECTED_TOTAL_MEM_GB=18.0", shell_out)
            self.assertIn("SELECTED_OS_HEADROOM_GB=10.0", shell_out)
            self.assertIn("SELECTED_MODEL_BUDGET_GB=8.0", shell_out)
            self.assertIn("SELECTED_SUPPORTED=1", shell_out)

            # Unsupported <6 GB returns exit code 2 and does not write config
            low_cfg = Path(tmpdir) / "low_ram.env"
            buf_low = io.StringIO()
            with redirect_stdout(buf_low):
                rc_low = main(
                    [
                        "--memory-gb",
                        "4",
                        "--format",
                        "json",
                        "--write-config",
                        "--config-path",
                        str(low_cfg),
                    ]
                )
            self.assertEqual(rc_low, 2)
            low_data = json.loads(buf_low.getvalue())
            self.assertFalse(low_data["supported"])
            self.assertIn("at least 8 GB RAM", low_data["reason"])
            self.assertFalse(low_cfg.exists())

            # Human format + CLI --model override
            buf_human = io.StringIO()
            with redirect_stdout(buf_human):
                rc_human = main(
                    ["--memory-gb", "16", "--model", "gemma4:override", "--format", "human"]
                )
            self.assertEqual(rc_human, 0)
            human_out = buf_human.getvalue()
            self.assertIn("gemma4:override", human_out)
            self.assertIn("10.0 GB", human_out)
            self.assertIn("6.0 GB", human_out)

    def test_swainiti_config_precedence_and_local_gemma_num_ctx_option(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "local_model.env"
            write_local_model_config(select_gemma_model(total_memory_gb=28.0), path=cfg_path)

            # 1. Env var beats persisted config
            env_override = {
                "SWAINITI_LOCAL_MODEL_CONFIG": str(cfg_path),
                "OLLAMA_MODEL": "gemma4:env-override",
                "OLLAMA_NUM_CTX": "24576",
            }
            with mock.patch.dict(os.environ, env_override, clear=False):
                model, num_ctx, _, _ = config._resolve_ollama_settings()
                self.assertEqual(model, "gemma4:env-override")
                self.assertEqual(num_ctx, 24576)

            # 2. Persisted config beats auto-detection when env vars are unset
            excluded_env = {
                "OLLAMA_MODEL",
                "OLLAMA_NUM_CTX",
                "OLLAMA_KV_CACHE_TYPE",
                "OLLAMA_FLASH_ATTENTION",
                "SWAINITI_OS_HEADROOM_GB",
            }
            clean_env = {k: v for k, v in os.environ.items() if k not in excluded_env}
            clean_env["SWAINITI_LOCAL_MODEL_CONFIG"] = str(cfg_path)
            with mock.patch.dict(os.environ, clean_env, clear=True):
                model, num_ctx, kv, flash = config._resolve_ollama_settings()
                self.assertEqual(model, MODEL_26B)
                self.assertEqual(num_ctx, 65536)
                self.assertEqual(kv, "q8_0")
                self.assertTrue(flash)

            # 3. Auto-selection when neither env nor persisted config exists
            clean_env["SWAINITI_LOCAL_MODEL_CONFIG"] = str(Path(tmpdir) / "missing.env")
            with ExitStack() as stack:
                stack.enter_context(mock.patch.dict(os.environ, clean_env, clear=True))
                stack.enter_context(
                    mock.patch(
                        "swainiti.local_model_selector.detect_total_memory_gb",
                        return_value=12.0,
                    )
                )
                model, num_ctx, _, _ = config._resolve_ollama_settings()
                self.assertEqual(model, MODEL_12B)
                self.assertEqual(num_ctx, 32768)

    def test_local_gemma_client_forwards_num_ctx_option(self):
        captured_payloads = []

        class _FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_val, exc_tb):
                return None

            def read(self):
                return json.dumps({"response": "ok"}).encode("utf-8")

        def _fake_urlopen(req, timeout=10):
            captured_payloads.append(json.loads(req.data.decode("utf-8")))
            return _FakeResponse()

        old_ctx = config.OLLAMA_NUM_CTX
        try:
            config.OLLAMA_NUM_CTX = 32768
            client = LocalOllamaClient()
            with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
                res = client.generate("hello")
            self.assertEqual(res, "ok")
            self.assertEqual(
                captured_payloads[-1]["options"],
                {
                    "num_ctx": 32768,
                    "temperature": config.LLM_TEMPERATURE,
                    "repeat_penalty": config.OLLAMA_REPEAT_PENALTY,
                },
            )

            config.OLLAMA_NUM_CTX = 0
            with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
                client.generate("hello again")
            self.assertNotIn("num_ctx", captured_payloads[-1]["options"])
            self.assertEqual(
                captured_payloads[-1]["options"]["temperature"], config.LLM_TEMPERATURE
            )
        finally:
            config.OLLAMA_NUM_CTX = old_ctx

    def test_open_ollama_url_skips_proxy_only_for_loopback_hosts(self):
        import urllib.request

        from swainiti.models.local_llm import open_ollama_url

        fake_opener = mock.MagicMock()
        fake_opener.open.return_value = "direct_response"

        with (
            mock.patch.dict(os.environ, {"HTTP_PROXY": "http://127.0.0.1:9999"}, clear=False),
            mock.patch("urllib.request.build_opener", return_value=fake_opener) as mock_build,
        ):
            req_local = urllib.request.Request("http://localhost:11434/api/tags", method="GET")
            res = open_ollama_url(req_local, timeout=3)
            self.assertEqual(res, "direct_response")
            mock_build.assert_called_once()
            fake_opener.open.assert_called_once_with(req_local, timeout=3)

        with (
            mock.patch.dict(os.environ, {"HTTP_PROXY": "http://127.0.0.1:9999"}, clear=False),
            mock.patch("urllib.request.build_opener") as mock_build,
            mock.patch("urllib.request.urlopen", return_value="proxied_response") as mock_open,
        ):
            req_remote = urllib.request.Request("http://ollama.corp.internal:11434/api/tags")
            res_remote = open_ollama_url(req_remote, timeout=3)
            self.assertEqual(res_remote, "proxied_response")
            mock_build.assert_not_called()
            mock_open.assert_called_once_with(req_remote, timeout=3)

    def test_ollama_repetition_loop_detector_and_auto_retry(self):
        import io

        from swainiti.models.local_llm import (
            LocalGemmaClient,
            _detect_repetition_loop,
            _trim_repetition_tail,
        )

        normal_code = (
            "def add(a, b):\n    return a + b\n\ndef subtract(a, b):\n    return a - b\n\n" * 10
        )
        # Distinct lines shouldn't trigger false positives
        distinct_code = "\n".join(f"def helper_{i}(x): return x + {i}" for i in range(40))
        self.assertFalse(_detect_repetition_loop(distinct_code))

        # Repeated line loop triggers cleanly and trims back
        looped = "def ok():\n    return 1\n" + ("# repeating comment line here\n" * 30)
        self.assertTrue(_detect_repetition_loop(looped))
        self.assertLess(len(_trim_repetition_tail(looped)), len(looped))
        self.assertTrue(_detect_repetition_loop(normal_code))

        # End-to-end client retry on streaming repetition loop
        sent_options = []
        attempt = {"n": 0}

        class _FakeStreamResp:
            def __init__(self, lines):
                self._buf = io.BytesIO("".join(lines).encode("utf-8"))

            def readline(self):
                return self._buf.readline()

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def _fake_open(req, timeout=30.0):
            body = json.loads(req.data.decode("utf-8"))
            sent_options.append(body["options"])
            attempt["n"] += 1
            if attempt["n"] == 1:
                chunks = [
                    json.dumps({"response": "# repeating loop line forever\n", "done": False})
                    + "\n"
                    for _ in range(48)
                ]
                return _FakeStreamResp(chunks)
            return _FakeStreamResp([json.dumps({"response": "clean answer", "done": True}) + "\n"])

        client = LocalGemmaClient(model="qwen2.5-coder:3b-instruct-q4_K_M")
        old_np = config.OLLAMA_NUM_PREDICT
        try:
            config.OLLAMA_NUM_PREDICT = 1024
            with mock.patch("swainiti.models.local_llm.open_ollama_url", side_effect=_fake_open):
                out = client.generate("Write code", "Sys", think=False)
        finally:
            config.OLLAMA_NUM_PREDICT = old_np

        self.assertEqual(out, "clean answer")
        self.assertEqual(len(sent_options), 2)
        self.assertEqual(sent_options[0]["num_predict"], 1024)
        self.assertGreater(sent_options[1]["repeat_penalty"], sent_options[0]["repeat_penalty"])
        self.assertGreaterEqual(sent_options[1]["temperature"], 0.25)


class TestMultiFamilyLocalModelAbstraction(unittest.TestCase):
    def test_select_local_model_across_gemma_qwen_and_phi_families(self):
        from swainiti.local_model_selector import (
            MODEL_PHI_14B,
            MODEL_PHI_MINI,
            MODEL_PHI_MINI_REASONING,
            MODEL_PHI_REASONING_14B,
            MODEL_PHI_REASONING_PLUS,
            MODEL_QWEN3_8B,
            MODEL_QWEN3_14B,
            MODEL_QWEN4_35B,
            select_local_model,
        )

        qwen_48 = select_local_model(total_memory_gb=48.0, family="qwen")
        self.assertEqual(qwen_48.family, "qwen")
        self.assertEqual(qwen_48.model, MODEL_QWEN4_35B)
        self.assertEqual(qwen_48.num_ctx, 131072)

        qwen_32 = select_local_model(total_memory_gb=32.0, family="qwen")
        self.assertEqual(qwen_32.model, MODEL_QWEN4_35B)
        self.assertEqual(qwen_32.num_ctx, 65536)

        qwen_16 = select_local_model(total_memory_gb=16.0, family="qwen")
        self.assertEqual(qwen_16.model, MODEL_QWEN3_14B)

        qwen_8 = select_local_model(total_memory_gb=8.0, family="qwen")
        self.assertEqual(qwen_8.model, MODEL_QWEN3_8B)

        phi_40 = select_local_model(total_memory_gb=40.0, family="phi")
        self.assertEqual(phi_40.family, "phi")
        self.assertEqual(phi_40.model, MODEL_PHI_REASONING_PLUS)

        phi_32 = select_local_model(total_memory_gb=32.0, family="phi")
        self.assertEqual(phi_32.model, MODEL_PHI_REASONING_14B)

        phi_16 = select_local_model(total_memory_gb=16.0, family="phi")
        self.assertEqual(phi_16.model, MODEL_PHI_14B)

        phi_8 = select_local_model(total_memory_gb=8.0, family="phi")
        self.assertEqual(phi_8.model, MODEL_PHI_MINI_REASONING)

        phi_6 = select_local_model(total_memory_gb=6.0, family="phi")
        self.assertEqual(phi_6.model, MODEL_PHI_MINI)

    def test_select_local_model_prefers_best_fitting_installed_open_model(self):
        from swainiti.local_model_selector import select_local_model

        # On 48 GB with qwen3-coder:30b installed (and no Gemma), auto picks installed Qwen 3 Coder
        sel_48 = select_local_model(
            total_memory_gb=48.0,
            family="auto",
            installed_models=["phi4:14b", "qwen3-coder:30b"],
        )
        self.assertEqual(sel_48.model, "qwen3-coder:30b")
        self.assertEqual(sel_48.family, "qwen")

        # On 16 GB, qwen3-coder:30b does not fit -> selects fitting installed phi4:14b instead
        sel_16 = select_local_model(
            total_memory_gb=16.0,
            family="auto",
            installed_models=["qwen3-coder:30b", "phi4:14b"],
        )
        self.assertEqual(sel_16.model, "phi4:14b")
        self.assertEqual(sel_16.family, "phi")

    def test_profile_driven_thinking_flag_and_cutoffs(self):
        from swainiti.local_model_selector import resolve_local_model_profile
        from swainiti.model_knowledge import resolve_model_knowledge_cutoff
        from swainiti.models.local_llm import LocalOllamaClient

        self.assertTrue(resolve_local_model_profile("gemma4:26b-a4b-it-q8_0").supports_think)
        self.assertTrue(resolve_local_model_profile("qwen4:35b-a3b").supports_think)
        self.assertTrue(resolve_local_model_profile("qwen3.6:35b-a3b").supports_think)
        self.assertTrue(resolve_local_model_profile("qwen3-coder:30b").supports_think)
        self.assertFalse(resolve_local_model_profile("qwen2.5-coder:14b").supports_think)
        self.assertTrue(resolve_local_model_profile("phi4-reasoning:14b").supports_think)
        self.assertFalse(resolve_local_model_profile("phi4:14b").supports_think)

        self.assertIsNotNone(resolve_model_knowledge_cutoff("qwen4:35b-a3b"))
        self.assertIsNotNone(resolve_model_knowledge_cutoff("qwen3-coder:30b"))
        self.assertIsNotNone(resolve_model_knowledge_cutoff("qwen2.5-coder:14b"))
        self.assertIsNotNone(resolve_model_knowledge_cutoff("phi4-reasoning:14b"))

        captured = []

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return None

            def read(self):
                return json.dumps({"response": "ok"}).encode("utf-8")

        def _fake_open(req, timeout=10):
            captured.append(json.loads(req.data.decode("utf-8")))
            return _FakeResp()

        # Non-thinking open model (qwen2.5-coder:14b) omits `think` when no global override is set
        qwen_client = LocalOllamaClient(model="qwen2.5-coder:14b")
        with (
            mock.patch.object(config, "OLLAMA_THINK", None),
            mock.patch("urllib.request.urlopen", side_effect=_fake_open),
        ):
            qwen_client.generate("hello", think="medium")
        self.assertNotIn("think", captured[-1])

        # Thinking-capable open model (qwen3-coder:30b) forwards `think`
        qwen3_client = LocalOllamaClient(model="qwen3-coder:30b")
        with (
            mock.patch.object(config, "OLLAMA_THINK", None),
            mock.patch("urllib.request.urlopen", side_effect=_fake_open),
        ):
            qwen3_client.generate("hello", think="medium")
        self.assertEqual(captured[-1].get("think"), "medium")

    def test_cli_and_slash_command_accept_local_and_open_model_families(self):
        from swainiti.main import _build_arg_parser, _handle_slash_command

        parser = _build_arg_parser()
        for choice in (
            "local",
            "gemma",
            "qwen",
            "phi",
            "gemini",
            "claude",
            "qwen4:35b-a3b",
            "gemma4:26b-a4b-it-q8_0",
            "phi4-reasoning:14b",
        ):
            args = parser.parse_args(["--model", choice, "fix bug"])
            self.assertEqual(args.model, choice)

        with self.assertRaises(SystemExit):
            parser.parse_args(["--model", "nonexistent_backend", "fix bug"])

        mock_orch = mock.MagicMock()
        should_exit, updated = _handle_slash_command("/model local", mock_orch, None)
        self.assertFalse(should_exit)
        self.assertEqual(updated, "local")

        _, updated_qwen = _handle_slash_command("/model qwen", mock_orch, None)
        self.assertEqual(updated_qwen, "qwen")

        _, updated_phi = _handle_slash_command("/model phi", mock_orch, None)
        self.assertEqual(updated_phi, "phi")

        _, updated_tag = _handle_slash_command("/model qwen4:35b-a3b", mock_orch, None)
        self.assertEqual(updated_tag, "qwen4:35b-a3b")

        _, updated_auto = _handle_slash_command("/model auto", mock_orch, "local")
        self.assertIsNone(updated_auto)

    def test_selector_cli_family_flag_outputs_family_json(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--memory-gb", "32", "--family", "qwen", "--format", "json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["family"], "qwen")
        self.assertEqual(data["model"], "qwen4:35b-a3b")

    def test_qwen_installed_variants_and_inline_think_extraction(self):
        from swainiti.local_model_selector import resolve_local_model_profile, select_local_model
        from swainiti.model_knowledge import resolve_model_knowledge_cutoff
        from swainiti.models.local_llm import LocalOllamaClient, _extract_inline_think_blocks

        # Latest Qwen 3.8 / 3.5 / 3-coder tags are recognized and matched against installed models
        self.assertTrue(resolve_local_model_profile("qwen3.8:27b-q8_0").supports_think)
        self.assertIsNotNone(resolve_model_knowledge_cutoff("qwen3.8:27b-q8_0"))
        sel_qwen_installed = select_local_model(
            total_memory_gb=48.0,
            family="qwen",
            installed_models=["gemma4:31b", "qwen3.8:27b-q8_0", "qwen3-coder:30b"],
        )
        self.assertEqual(sel_qwen_installed.family, "qwen")
        self.assertIn(sel_qwen_installed.model, ("qwen3.8:27b-q8_0", "qwen3-coder:30b"))

        # Inline <think>...</think> blocks are stripped from response text and counted in thinking_tokens
        cleaned, thoughts = _extract_inline_think_blocks(
            '<think>plan step 1\ncheck edge cases</think>\n{"verdict": "PASS"}'
        )
        self.assertEqual(cleaned, '{"verdict": "PASS"}')
        self.assertEqual(len(thoughts), 1)
        self.assertIn("check edge cases", thoughts[0])

        # Unclosed <think> block does not leak raw thought tags into structured response
        cleaned_unclosed, unclosed_thoughts = _extract_inline_think_blocks(
            "<think>still reasoning about solution"
        )
        self.assertEqual(cleaned_unclosed, "")
        self.assertEqual(len(unclosed_thoughts), 1)

        # End-to-end client.generate() strips <think> and populates thinking_tokens
        class _FakeThinkResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return None

            def read(self):
                return json.dumps(
                    {
                        "response": "<think>analyzing routes and schemas carefully</think>\n[FILE: app.py]\nprint('hi')\n",
                        "prompt_eval_count": 40,
                        "eval_count": 25,
                    }
                ).encode("utf-8")

        qwen_client = LocalOllamaClient(model="qwen4:35b-a3b")
        with mock.patch("urllib.request.urlopen", return_value=_FakeThinkResp()):
            out = qwen_client.generate("write app.py", think="medium")
        self.assertNotIn("<think>", out)
        self.assertIn("[FILE: app.py]", out)
        self.assertIsNotNone(qwen_client.last_usage)
        assert qwen_client.last_usage is not None
        self.assertGreater(qwen_client.last_usage.thinking_tokens, 0)

    def test_microsoft_phi_profiles_cutoffs_and_reasoning_behavior(self):
        from swainiti.local_model_selector import resolve_local_model_profile, select_local_model
        from swainiti.model_knowledge import resolve_model_knowledge_cutoff
        from swainiti.models.local_llm import LocalOllamaClient

        self.assertTrue(
            resolve_local_model_profile("phi4-reasoning:14b-plus-q4_K_M").supports_think
        )
        self.assertTrue(resolve_local_model_profile("phi4-reasoning:14b-q4_K_M").supports_think)
        self.assertTrue(
            resolve_local_model_profile("phi4-mini-reasoning:3.8b-q4_K_M").supports_think
        )
        self.assertFalse(resolve_local_model_profile("phi4:14b-q4_K_M").supports_think)
        self.assertFalse(resolve_local_model_profile("phi4-mini:3.8b-q4_K_M").supports_think)

        self.assertIsNotNone(resolve_model_knowledge_cutoff("phi4-reasoning:14b-plus-q4_K_M"))
        self.assertIsNotNone(resolve_model_knowledge_cutoff("phi4-mini-reasoning:3.8b-q4_K_M"))
        self.assertIsNotNone(resolve_model_knowledge_cutoff("phi4-mini:3.8b-q4_K_M"))

        sel_installed = select_local_model(
            total_memory_gb=16.0,
            family="phi",
            installed_models=["gemma4:26b", "phi4-mini:3.8b-q4_K_M", "phi4:14b-q4_K_M"],
        )
        self.assertEqual(sel_installed.family, "phi")
        self.assertEqual(sel_installed.model, "phi4:14b-q4_K_M")

        captured = []

        class _FakePhiResp:
            def __init__(self, body: str):
                self._body = body

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return None

            def read(self):
                return self._body.encode("utf-8")

        def _fake_open(req, timeout=10):
            payload = json.loads(req.data.decode("utf-8"))
            captured.append(payload)
            if "reasoning" in payload["model"]:
                return _FakePhiResp(
                    json.dumps(
                        {
                            "response": '<think>verifying phi reasoning steps</think>\n{"approved": true}',
                            "prompt_eval_count": 30,
                            "eval_count": 20,
                        }
                    )
                )
            return _FakePhiResp(json.dumps({"response": "ok"}))

        # Non-reasoning phi4-mini omits `think`
        phi_mini = LocalOllamaClient(model="phi4-mini:3.8b")
        with (
            mock.patch.object(config, "OLLAMA_THINK", None),
            mock.patch("urllib.request.urlopen", side_effect=_fake_open),
        ):
            self.assertEqual(phi_mini.generate("hello", think="medium"), "ok")
        self.assertNotIn("think", captured[-1])

        # Reasoning phi4-reasoning:plus forwards `think` and strips <think> tags cleanly
        phi_reason = LocalOllamaClient(model="phi4-reasoning:plus")
        with (
            mock.patch.object(config, "OLLAMA_THINK", None),
            mock.patch("urllib.request.urlopen", side_effect=_fake_open),
        ):
            res = phi_reason.generate("review", think="low")
        self.assertEqual(captured[-1].get("think"), "low")
        self.assertEqual(res, '{"approved": true}')
        assert phi_reason.last_usage is not None
        self.assertGreater(phi_reason.last_usage.thinking_tokens, 0)

    def test_local_llm_canonical_module_and_backwards_compat_aliases(self):
        from swainiti.models.local_llm import (
            LocalGemmaClient,
            LocalLLMClient,
            LocalOllamaClient,
        )

        self.assertIs(LocalGemmaClient, LocalOllamaClient)
        self.assertIs(LocalLLMClient, LocalOllamaClient)
        legacy_path = (
            Path(__file__).resolve().parents[1] / "src" / "swainiti" / "models" / "local_gemma.py"
        )
        self.assertFalse(legacy_path.exists())


if __name__ == "__main__":
    unittest.main()
