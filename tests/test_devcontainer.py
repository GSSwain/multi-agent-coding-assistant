import json
import os
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from maca import maca_config as config
from maca.container_env import (
    detect_cgroup_memory_limit_bytes,
    is_loopback_ollama_url,
    is_remote_ollama_url,
    is_running_in_container,
    normalize_ollama_url,
    resolve_ollama_api_url,
    should_bypass_proxy_for_ollama_url,
)
from maca.health import BackendHealthService
from maca.local_model_selector import (
    MODEL_26B,
    MODEL_E2B,
    detect_total_memory_gb,
    select_local_model,
)
from maca.main import _build_arg_parser, launch_adk_web_ui
from maca.models.local_gemma import open_ollama_url


class TestContainerDetectionAndCgroupMemory(unittest.TestCase):
    def test_is_running_in_container_env_and_marker_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = root / "missing"

            # Explicit override takes precedence
            self.assertTrue(
                is_running_in_container(
                    env={"MACA_IN_CONTAINER": "true"},
                    dockerenv_path=missing,
                    containerenv_path=missing,
                    cgroup_path=missing,
                )
            )
            self.assertFalse(
                is_running_in_container(
                    env={"MACA_IN_CONTAINER": "0", "REMOTE_CONTAINERS": "true"},
                    dockerenv_path=missing,
                    containerenv_path=missing,
                    cgroup_path=missing,
                )
            )

            # Standard Dev Container / Codespaces / Podman env hints
            for marker_key, marker_val in (
                ("REMOTE_CONTAINERS", "true"),
                ("CODESPACES", "true"),
                ("DEVCONTAINER", "1"),
                ("DEVPOD", "true"),
                ("container", "podman"),
            ):
                self.assertTrue(
                    is_running_in_container(
                        env={marker_key: marker_val},
                        dockerenv_path=missing,
                        containerenv_path=missing,
                        cgroup_path=missing,
                    ),
                    f"Expected container detection for {marker_key}={marker_val}",
                )

            # /.dockerenv marker file
            dockerenv = root / ".dockerenv"
            dockerenv.write_text("", encoding="utf-8")
            self.assertTrue(
                is_running_in_container(
                    env={},
                    dockerenv_path=dockerenv,
                    containerenv_path=missing,
                    cgroup_path=missing,
                )
            )

            # /proc/1/cgroup docker/containerd token
            cgroup = root / "cgroup"
            cgroup.write_text("0::/system.slice/docker-abc123.scope\n", encoding="utf-8")
            self.assertTrue(
                is_running_in_container(
                    env={},
                    dockerenv_path=missing,
                    containerenv_path=missing,
                    cgroup_path=cgroup,
                )
            )

            # Clean host environment returns False
            plain_cgroup = root / "plain_cgroup"
            plain_cgroup.write_text("0::/init.scope\n", encoding="utf-8")
            self.assertFalse(
                is_running_in_container(
                    env={},
                    dockerenv_path=missing,
                    containerenv_path=missing,
                    cgroup_path=plain_cgroup,
                )
            )

    def test_detect_cgroup_memory_v2_and_v1_and_sentinels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = root / "missing"

            # cgroup v2 numeric limit (8 GiB)
            v2_file = root / "memory.max"
            v2_file.write_text("8589934592\n", encoding="utf-8")
            self.assertEqual(
                detect_cgroup_memory_limit_bytes(
                    cgroup_v2_path=v2_file,
                    cgroup_v1_path=missing,
                    proc_self_cgroup=missing,
                ),
                8 * 1024**3,
            )

            # cgroup v2 unlimited ("max")
            v2_file.write_text("max\n", encoding="utf-8")
            self.assertIsNone(
                detect_cgroup_memory_limit_bytes(
                    cgroup_v2_path=v2_file,
                    cgroup_v1_path=missing,
                    proc_self_cgroup=missing,
                )
            )

            # cgroup v1 numeric limit (12 GiB)
            v1_file = root / "memory.limit_in_bytes"
            v1_file.write_text(str(12 * 1024**3) + "\n", encoding="utf-8")
            self.assertEqual(
                detect_cgroup_memory_limit_bytes(
                    cgroup_v2_path=missing,
                    cgroup_v1_path=v1_file,
                    proc_self_cgroup=missing,
                ),
                12 * 1024**3,
            )

            # cgroup v1 unlimited sentinel (~LONG_MAX)
            v1_file.write_text("9223372036854771712\n", encoding="utf-8")
            self.assertIsNone(
                detect_cgroup_memory_limit_bytes(
                    cgroup_v2_path=missing,
                    cgroup_v1_path=v1_file,
                    proc_self_cgroup=missing,
                )
            )

    def test_detect_total_memory_gb_takes_min_of_host_and_cgroup_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = root / "missing"
            meminfo = root / "meminfo"
            # Host reports 64 GiB
            meminfo.write_text(f"MemTotal:       {64 * 1024 * 1024} kB\n", encoding="utf-8")

            # Container capped at 8 GiB via cgroup v2 -> reports 8.0 GiB
            v2_file = root / "memory.max"
            v2_file.write_text(str(8 * 1024**3) + "\n", encoding="utf-8")

            with mock.patch("os.name", "posix"), mock.patch("sys.platform", "linux"):
                detected = detect_total_memory_gb(
                    proc_meminfo=meminfo,
                    cgroup_v2_path=v2_file,
                    cgroup_v1_path=missing,
                    proc_self_cgroup=missing,
                )
            self.assertEqual(detected, 8.0)

            # Container cgroup cap larger than host (128 GiB vs 64 GiB) -> reports 64.0 GiB
            v2_file.write_text(str(128 * 1024**3) + "\n", encoding="utf-8")
            with mock.patch("os.name", "posix"), mock.patch("sys.platform", "linux"):
                detected_host_bound = detect_total_memory_gb(
                    proc_meminfo=meminfo,
                    cgroup_v2_path=v2_file,
                    cgroup_v1_path=missing,
                    proc_self_cgroup=missing,
                )
            self.assertEqual(detected_host_bound, 64.0)


class TestOllamaUrlResolutionAndProxyBypass(unittest.TestCase):
    def test_normalize_ollama_url_variants(self):
        self.assertEqual(
            normalize_ollama_url("http://host.docker.internal:11434/"),
            "http://host.docker.internal:11434",
        )
        self.assertEqual(
            normalize_ollama_url("host.docker.internal:11434"),
            "http://host.docker.internal:11434",
        )
        self.assertEqual(
            normalize_ollama_url("host.containers.internal"),
            "http://host.containers.internal:11434",
        )
        self.assertEqual(normalize_ollama_url("0.0.0.0:11434"), "http://127.0.0.1:11434")
        self.assertEqual(normalize_ollama_url(":11434"), "http://127.0.0.1:11434")
        self.assertEqual(
            normalize_ollama_url("https://ollama.example.com/"),
            "https://ollama.example.com",
        )
        self.assertTrue(is_loopback_ollama_url("http://127.0.0.1:11434"))
        self.assertTrue(is_remote_ollama_url("http://host.docker.internal:11434"))

    def test_resolve_ollama_api_url_precedence_and_container_probe(self):
        # 1. OLLAMA_API_URL overrides OLLAMA_HOST
        self.assertEqual(
            resolve_ollama_api_url(
                env={
                    "OLLAMA_API_URL": "http://host.docker.internal:11434/",
                    "OLLAMA_HOST": "ollama:11434",
                },
                in_container=True,
                probe_container_hosts=False,
            ),
            "http://host.docker.internal:11434",
        )

        # 2. OLLAMA_HOST fallback when OLLAMA_API_URL is absent
        self.assertEqual(
            resolve_ollama_api_url(
                env={"OLLAMA_HOST": "host.containers.internal:11434"},
                in_container=True,
                probe_container_hosts=False,
            ),
            "http://host.containers.internal:11434",
        )

        # 3. Persisted local_model.env fallback
        self.assertEqual(
            resolve_ollama_api_url(
                env={},
                persisted={"OLLAMA_API_URL": "http://ollama:11434"},
                in_container=True,
                probe_container_hosts=False,
            ),
            "http://ollama:11434",
        )

        # 4. In container without explicit env: probes localhost then host.docker.internal
        probed = []

        def _fake_probe(url: str, timeout: float = 0.5) -> bool:
            probed.append(url)
            return "host.docker.internal" in url

        with mock.patch("maca.container_env._probe_ollama_endpoint", side_effect=_fake_probe):
            resolved = resolve_ollama_api_url(env={}, in_container=True, probe_container_hosts=True)
        self.assertEqual(resolved, "http://host.docker.internal:11434")
        self.assertEqual(probed, ["http://localhost:11434", "http://host.docker.internal:11434"])

    def test_open_ollama_url_bypasses_proxy_for_container_hosts_and_sidecars(self):
        self.assertTrue(
            should_bypass_proxy_for_ollama_url(
                "http://host.docker.internal:11434/api/tags", in_container=False
            )
        )
        self.assertTrue(
            should_bypass_proxy_for_ollama_url(
                "http://host.containers.internal:11434/api/tags", in_container=False
            )
        )
        self.assertTrue(
            should_bypass_proxy_for_ollama_url("http://ollama:11434/api/tags", in_container=True)
        )
        self.assertFalse(
            should_bypass_proxy_for_ollama_url(
                "http://ollama.corp.internal:11434/api/tags", in_container=True
            )
        )

        fake_opener = mock.MagicMock()
        fake_opener.open.return_value = "direct_host_response"
        with (
            mock.patch.dict(os.environ, {"HTTP_PROXY": "http://127.0.0.1:9999"}, clear=False),
            mock.patch("urllib.request.build_opener", return_value=fake_opener) as mock_build,
        ):
            req = urllib.request.Request("http://host.docker.internal:11434/api/tags", method="GET")
            res = open_ollama_url(req, timeout=3)
            self.assertEqual(res, "direct_host_response")
            mock_build.assert_called_once()
            fake_opener.open.assert_called_once_with(req, timeout=3)

    def test_health_service_handles_remote_and_container_host_ollama(self):
        # Unreachable remote Ollama does NOT fall back to local pgrep/ollama CLI
        with (
            mock.patch("maca.models.local_gemma.open_ollama_url", side_effect=OSError("refused")),
            mock.patch("subprocess.run") as mock_run,
        ):
            status = BackendHealthService._detect_ollama(
                "http://host.docker.internal:11434", "gemma4:12b-it-q4_K_M"
            )
        self.assertIn("OFFLINE", status)
        self.assertIn("host.docker.internal:11434", status)
        mock_run.assert_not_called()

        # In container with loopback default failing, falls back to reachable host.docker.internal
        fake_ok = mock.MagicMock()
        fake_ok.__enter__.return_value.status = 200

        def _fake_open(req, timeout=2):
            if "host.docker.internal" in req.full_url:
                return fake_ok
            raise OSError("connection refused")

        old_url = config.OLLAMA_API_URL
        try:
            with (
                mock.patch("maca.health.is_running_in_container", return_value=True),
                mock.patch("maca.models.local_gemma.open_ollama_url", side_effect=_fake_open),
            ):
                status = BackendHealthService._detect_ollama(
                    "http://localhost:11434", "gemma4:12b-it-q4_K_M"
                )
            self.assertIn("ONLINE", status)
            self.assertIn("host.docker.internal:11434", status)
            self.assertEqual(config.OLLAMA_API_URL, "http://host.docker.internal:11434")
        finally:
            config.OLLAMA_API_URL = old_url


class TestContainerRemoteModelSelectionAndUiHost(unittest.TestCase):
    def test_remote_ollama_does_not_fail_or_cap_by_small_container_ram(self):
        # 4 GB container connecting to host Ollama with 26B installed -> selects 26B, supported=True
        sel = select_local_model(
            total_memory_gb=4.0,
            ollama_url="http://host.docker.internal:11434",
            installed_models=[MODEL_26B],
        )
        self.assertTrue(sel.supported)
        self.assertEqual(sel.model, MODEL_26B)
        self.assertTrue(sel.tier.startswith("remote:"))

        # 4 GB container connecting to host Ollama with no models discovered yet -> supported=True
        sel_empty = select_local_model(
            total_memory_gb=4.0,
            ollama_url="http://host.docker.internal:11434",
            installed_models=[],
        )
        self.assertTrue(sel_empty.supported)
        self.assertEqual(sel_empty.model, MODEL_E2B)
        self.assertEqual(sel_empty.tier, "remote_default")

    def test_cli_ui_host_flag_and_launch_adk_web_ui(self):
        with mock.patch.dict(os.environ, {"MACA_UI_HOST": ""}, clear=False):
            parser = _build_arg_parser()
            default_args = parser.parse_args(["--ui"])
            self.assertEqual(default_args.ui_host, "127.0.0.1")
            self.assertEqual(default_args.ui_port, 8000)

            explicit_args = parser.parse_args(["--ui", "--ui-host", "0.0.0.0", "--ui-port", "9000"])
            self.assertEqual(explicit_args.ui_host, "0.0.0.0")
            self.assertEqual(explicit_args.ui_port, 9000)

        with mock.patch.dict(os.environ, {"MACA_UI_HOST": "0.0.0.0"}, clear=False):
            env_parser = _build_arg_parser()
            env_args = env_parser.parse_args(["--ui"])
            self.assertEqual(env_args.ui_host, "0.0.0.0")

        completed = mock.MagicMock(returncode=0)
        with mock.patch("subprocess.run", return_value=completed) as mock_run:
            rc = launch_adk_web_ui(".", port=8080, host="0.0.0.0")
        self.assertEqual(rc, 0)
        cmd = mock_run.call_args.args[0]
        self.assertIn("--host", cmd)
        self.assertEqual(cmd[cmd.index("--host") + 1], "0.0.0.0")
        self.assertIn("--port", cmd)
        self.assertEqual(cmd[cmd.index("--port") + 1], "8080")

    def test_devcontainer_json_configuration_is_valid_and_complete(self):
        repo_root = Path(__file__).resolve().parent.parent
        dc_json = repo_root / ".devcontainer" / "devcontainer.json"
        post_create = repo_root / ".devcontainer" / "post-create.sh"

        self.assertTrue(dc_json.is_file(), ".devcontainer/devcontainer.json must exist")
        self.assertTrue(post_create.is_file(), ".devcontainer/post-create.sh must exist")

        data = json.loads(dc_json.read_text(encoding="utf-8"))
        self.assertIn("python:3.1", data.get("image", ""))
        self.assertIn("--add-host=host.docker.internal:host-gateway", data.get("runArgs", []))
        self.assertEqual(
            data.get("containerEnv", {}).get("OLLAMA_API_URL"),
            "http://host.docker.internal:11434",
        )
        self.assertEqual(data.get("containerEnv", {}).get("MACA_UI_HOST"), "0.0.0.0")
        self.assertIn(8000, data.get("forwardPorts", []))
        self.assertTrue(
            any("/.maca" in str(m) for m in data.get("mounts", [])),
            "Expected persistent ~/.maca volume mount",
        )
        self.assertIn("GEMINI_API_KEY", data.get("remoteEnv", {}))
        self.assertIn("CLAUDE_API_KEY", data.get("remoteEnv", {}))
        self.assertIn("post-create.sh", data.get("postCreateCommand", ""))


if __name__ == "__main__":
    unittest.main()
