"""Unit and loopback integration tests for Dev Container mediator, hardened host bridge, and Docker config."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from swainiti import command_executor, swainiti_config, test_runner, toolchain_probe
from swainiti.host_exec_bridge import (
    _harden_host_command_args,
    build_macos_seatbelt_profile,
    create_host_exec_server,
    resolve_contained_cwd,
)
from swainiti.models.local_llm import _is_loopback_url


def _http_json(
    url: str,
    *,
    method: str = "POST",
    payload: dict | None = None,
    token: str | None = None,
) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return exc.code, json.loads(body) if body.strip() else {}


class TestHostExecBridgeSecurityAndExecution(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="swainiti-bridge-test-")
        self.workspace = Path(self._tmpdir.name).resolve()
        (self.workspace / "subdir").mkdir()
        self.server, self.token = create_host_exec_server(self.workspace, host="127.0.0.1", port=0)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=3)
        self._tmpdir.cleanup()
        command_executor.clear_executor_caches()
        toolchain_probe.clear_toolchain_cache()

    def test_rejects_missing_or_wrong_bearer_token(self) -> None:
        status_no_auth, _ = _http_json(f"{self.base_url}/health", method="GET")
        self.assertEqual(status_no_auth, 401)

        status_bad_auth, _ = _http_json(
            f"{self.base_url}/which",
            payload={"executable": "python3"},
            token="wrong-token",
        )
        self.assertEqual(status_bad_auth, 401)

        status_ok, body = _http_json(f"{self.base_url}/health", method="GET", token=self.token)
        self.assertEqual(status_ok, 200)
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["mode"], "host")

    def test_rejects_disallowed_binaries_and_inline_eval_flags(self) -> None:
        for bad_bin in ("sh", "bash", "rm", "curl", "/bin/sh", "../evil"):
            status, body = _http_json(
                f"{self.base_url}/exec",
                payload={"cmd": [bad_bin, "-c", "echo hi"], "rel_cwd": "."},
                token=self.token,
            )
            self.assertEqual(status, 403, f"Expected 403 for {bad_bin}, got {status}: {body}")

            w_status, w_body = _http_json(
                f"{self.base_url}/which",
                payload={"executable": bad_bin, "rel_cwd": "."},
                token=self.token,
            )
            self.assertEqual(w_status, 200)
            self.assertFalse(w_body["found"])

        # Hardened host mode blocks inline eval (-c / -e) and global npm installs (-g).
        for dangerous_cmd in (
            ["python3", "-c", "print(1)"],
            ["node", "-e", "console.log(1)"],
            ["npm", "install", "-g", "left-pad"],
        ):
            status, body = _http_json(
                f"{self.base_url}/exec",
                payload={"cmd": dangerous_cmd, "rel_cwd": "."},
                token=self.token,
            )
            self.assertEqual(status, 403, f"Expected 403 for {dangerous_cmd}, got {status}: {body}")

    def test_rejects_workspace_path_escape(self) -> None:
        for bad_rel in ("..", "../outside", "/tmp", "subdir/../../outside"):
            with self.assertRaises(PermissionError):
                resolve_contained_cwd(self.workspace, bad_rel)
            status, _ = _http_json(
                f"{self.base_url}/exec",
                payload={"cmd": ["python3", "--version"], "rel_cwd": bad_rel},
                token=self.token,
            )
            self.assertEqual(status, 403)

    def test_executes_allowlisted_python_script_and_enforces_timeout(self) -> None:
        py_bin = "python" if os.name == "nt" else "python3"
        (self.workspace / "subdir" / "print_cwd.py").write_text(
            "import os; print(os.path.basename(os.getcwd()))\n",
            encoding="utf-8",
        )
        (self.workspace / "sleep_script.py").write_text(
            "import time; time.sleep(5)\n",
            encoding="utf-8",
        )

        status, body = _http_json(
            f"{self.base_url}/exec",
            payload={
                "cmd": [py_bin, "print_cwd.py"],
                "rel_cwd": "subdir",
                "timeout_seconds": 10,
            },
            token=self.token,
        )
        self.assertEqual(status, 200)
        self.assertEqual(body["returncode"], 0)
        self.assertFalse(body["timed_out"])
        self.assertEqual(body["stdout"].strip(), "subdir")

        # Verify project-local wrapper resolution stays contained and reconstructs clean paths.
        from swainiti.host_exec_bridge import _resolve_allowed_binary

        wrapper_path = self.workspace / "subdir" / ("gradlew.bat" if os.name == "nt" else "gradlew")
        wrapper_path.write_text("#!/bin/sh\necho wrapper-ok\n", encoding="utf-8")
        if os.name != "nt":
            wrapper_path.chmod(0o755)
        resolved_wrapper = _resolve_allowed_binary(
            "./gradlew", self.workspace / "subdir", self.workspace
        )
        self.assertEqual(resolved_wrapper, str(wrapper_path.resolve()))

        t_status, t_body = _http_json(
            f"{self.base_url}/exec",
            payload={
                "cmd": [py_bin, "sleep_script.py"],
                "rel_cwd": ".",
                "timeout_seconds": 1.0,
            },
            token=self.token,
        )
        self.assertEqual(t_status, 200)
        self.assertTrue(t_body["timed_out"])
        self.assertEqual(t_body["returncode"], 124)

    def test_test_runner_and_toolchain_probe_end_to_end_via_token_file(self) -> None:
        token_file = self.workspace / ".swainiti" / "test.token"
        token_file.parent.mkdir(parents=True, exist_ok=True)
        token_file.write_text(self.token, encoding="utf-8")

        env_patch = {
            "SWAINITI_EXEC_MODE": "auto",
            "SWAINITI_HOST_EXEC_URL": self.base_url,
            "SWAINITI_HOST_EXEC_TOKEN": "",
            "SWAINITI_HOST_EXEC_TOKEN_FILE": str(token_file),
            "SWAINITI_CONTAINER_WORKSPACE": str(self.workspace),
        }
        with mock.patch.dict(os.environ, env_patch, clear=False):
            command_executor.clear_executor_caches()
            toolchain_probe.clear_toolchain_cache()

            self.assertEqual(command_executor.get_exec_mode(), "host-bridge")
            self.assertTrue(command_executor.uses_external_executor())
            self.assertIsNotNone(command_executor.which_tool(sys.executable))
            self.assertIsNone(command_executor.which_tool("bash"))

            # Probe host Python toolchain over the HTTP bridge.
            orig_cwd = os.getcwd()
            try:
                os.chdir(self.workspace)
                versions = toolchain_probe.probe_local_toolchain(["python"])
            finally:
                os.chdir(orig_cwd)
            self.assertIn("python", versions)
            self.assertIn("Python", versions["python"])

            # Run full QA compile/build/test gate via shared .swainiti/.qa-sandbox over the bridge.
            generated = {
                "math_ops.py": "def add(a: int, b: int) -> int:\n    return a + b\n",
                "tests/test_math_ops.py": (
                    "import unittest\n"
                    "from math_ops import add\n\n"
                    "class TestMathOps(unittest.TestCase):\n"
                    "    def test_add(self):\n"
                    "        self.assertEqual(add(2, 3), 5)\n"
                ),
            }
            result = test_runner.run_build_and_tests(
                str(self.workspace),
                generated,
                timeout_seconds=30.0,
            )
            self.assertTrue(result.compiled, result.summary)
            self.assertTrue(result.built, result.summary)
            self.assertTrue(
                result.tests_passed, f"{result.summary}\n{result.stdout}\n{result.stderr}"
            )
            self.assertEqual(result.tests_run, 1)

            # Verify temporary sandbox under .swainiti/.qa-sandbox was cleaned up.
            sandbox_parent = self.workspace / ".swainiti" / ".qa-sandbox"
            self.assertTrue(sandbox_parent.is_dir())
            self.assertEqual(list(sandbox_parent.iterdir()), [])


class TestDevContainerMediatorAndHardening(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="swainiti-dc-bridge-test-")
        self.workspace = Path(self._tmpdir.name).resolve()
        (self.workspace / ".swainiti" / ".qa-sandbox" / "run-1").mkdir(parents=True)
        self.server, self.token = create_host_exec_server(
            self.workspace,
            host="127.0.0.1",
            port=0,
            target_container="swainiti-dev-test",
            target_workdir="/workspace",
        )
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=3)
        self._tmpdir.cleanup()

    def test_devcontainer_bridge_reports_mode_and_mediates_docker_exec(self) -> None:
        status, body = _http_json(f"{self.base_url}/health", method="GET", token=self.token)
        self.assertEqual(status, 200)
        self.assertEqual(body["mode"], "devcontainer")
        self.assertFalse(body["sandbox_host"])

        captured_cmds: list[list[str]] = []

        def fake_popen(exec_cmd, **_kwargs):
            captured_cmds.append(list(exec_cmd))
            return {
                "returncode": 0,
                "stdout": "BUILD SUCCESSFUL\n",
                "stderr": "",
                "timed_out": False,
            }

        with (
            mock.patch("swainiti.host_exec_bridge.shutil.which", return_value="/usr/bin/docker"),
            mock.patch("swainiti.host_exec_bridge._run_popen_captured", side_effect=fake_popen),
        ):
            e_status, e_body = _http_json(
                f"{self.base_url}/exec",
                payload={
                    "cmd": ["gradle", "test"],
                    "rel_cwd": ".swainiti/.qa-sandbox/run-1",
                    "timeout_seconds": 60,
                },
                token=self.token,
            )

        self.assertEqual(e_status, 200)
        self.assertEqual(e_body["returncode"], 0)
        self.assertEqual(len(captured_cmds), 1)
        cmd = captured_cmds[0]
        self.assertEqual(
            cmd[:4], ["/usr/bin/docker", "exec", "-w", "/workspace/.swainiti/.qa-sandbox/run-1"]
        )
        self.assertIn("swainiti-dev-test", cmd)
        self.assertEqual(cmd[-2:], ["gradle", "test"])

    def test_hardened_host_command_args_and_seatbelt_profile(self) -> None:
        from swainiti.host_exec_bridge import _sanitize_cli_args

        self.assertEqual(
            _sanitize_cli_args(["tests\\test_math_ops.py"]), ["tests/test_math_ops.py"]
        )
        self.assertIn("--no-daemon", _harden_host_command_args("gradle", ["test"]))
        self.assertNotIn("--no-daemon", _harden_host_command_args("gradle", ["--version"]))
        self.assertIn("--ignore-scripts", _harden_host_command_args("npm", ["install"]))
        self.assertNotIn("--ignore-scripts", _harden_host_command_args("npm", ["test"]))

        profile = build_macos_seatbelt_profile(
            self.workspace,
            self.workspace / ".swainiti" / ".tool-cache",
            self.workspace / ".swainiti" / ".tool-cache" / "tmp",
        )
        self.assertIn("(deny file-write*)", profile)
        self.assertIn(".ssh", profile)
        self.assertIn(".aws", profile)
        self.assertIn(".gnupg", profile)
        self.assertIn("Keychains", profile)


class TestDockerNetworkingAndModes(unittest.TestCase):
    def tearDown(self) -> None:
        command_executor.clear_executor_caches()

    def test_ollama_api_url_resolution_supports_ollama_host(self) -> None:
        with mock.patch.dict(os.environ, {"OLLAMA_HOST": "ollama:11434"}, clear=True):
            self.assertEqual(swainiti_config._resolve_ollama_api_url(), "http://ollama:11434")

        with mock.patch.dict(
            os.environ,
            {"OLLAMA_API_URL": "http://host.docker.internal:11434/", "OLLAMA_HOST": "ignored:1"},
            clear=True,
        ):
            self.assertEqual(
                swainiti_config._resolve_ollama_api_url(), "http://host.docker.internal:11434"
            )

        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(swainiti_config._resolve_ollama_api_url(), "http://localhost:11434")

    def test_docker_ollama_hosts_bypass_proxy(self) -> None:
        self.assertTrue(_is_loopback_url("http://ollama:11434/api/tags"))
        self.assertTrue(_is_loopback_url("http://host.docker.internal:11434/api/generate"))
        self.assertTrue(_is_loopback_url("http://127.0.0.1:11434/api/tags"))
        self.assertFalse(_is_loopback_url("https://example.com/api/tags"))

    def test_node_spec_reporter_unicode_counts_parsed(self) -> None:
        sample = "✔ sum works (0.3ms)\nℹ tests 3\nℹ pass 3\nℹ fail 0\nℹ skipped 0\n"
        run, failures, errors, skipped = test_runner._parse_test_counts(sample)
        self.assertEqual((run, failures, errors, skipped), (3, 0, 0, 0))

    def test_host_memory_gb_override_for_containerized_host_ollama(self) -> None:
        from swainiti.local_model_selector import detect_total_memory_gb

        with mock.patch.dict(os.environ, {"SWAINITI_HOST_MEMORY_GB": "64.0"}, clear=False):
            self.assertEqual(detect_total_memory_gb(), 64.0)

    def test_devcontainer_mode_detection_and_command_prefix(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "SWAINITI_EXEC_MODE": "auto",
                "SWAINITI_DEVCONTAINER_CONTAINER": "my-app-dev",
                "SWAINITI_DEVCONTAINER_WORKDIR": "/workspaces/my-app",
            },
            clear=True,
        ):
            self.assertEqual(command_executor.get_exec_mode(), "devcontainer")
            with mock.patch(
                "swainiti.command_executor.shutil.which", return_value="/usr/bin/docker"
            ):
                prefix = command_executor._devcontainer_exec_prefix(".swainiti/.qa-sandbox/run-1")
            self.assertEqual(
                prefix,
                [
                    "/usr/bin/docker",
                    "exec",
                    "-w",
                    "/workspaces/my-app/.swainiti/.qa-sandbox/run-1",
                    "my-app-dev",
                ],
            )


if __name__ == "__main__":
    unittest.main()
