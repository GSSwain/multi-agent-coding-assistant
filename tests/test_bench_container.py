"""Tests for the benchmark's container setup. No container engine is needed."""

from __future__ import annotations

import http.server
import importlib.util
import json
import os
import re
import socket
import subprocess
import sys
import threading
import types
import unittest
import urllib.parse
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCKER_DIR = REPO_ROOT / "eval" / "bench" / "docker"
REPO, STATUS = Path("host-repo"), Path("host-status")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


container = _load("bench_container", REPO_ROOT / "local" / "scripts" / "bench_container.py")


class TestEngine(unittest.TestCase):
    def find(self, installed, exit_codes, preferred=""):
        def run(command, **_kwargs):
            return subprocess.CompletedProcess(command, exit_codes.get(command[0], 1), "", "")

        with (
            mock.patch.object(container.shutil, "which", lambda n: n if n in installed else None),
            mock.patch.object(container.subprocess, "run", run),
        ):
            return container.find_engine(preferred)

    def test_uses_podman_when_docker_is_not_running(self):
        self.assertEqual(self.find({"docker", "podman"}, {"podman": 0}), "podman")

    def test_missing_engine_explains_setup(self):
        with self.assertRaises(container.ContainerError) as caught:
            self.find(set(), {})
        for text in ("Install Docker", "podman machine start", "docker: not installed"):
            self.assertIn(text, str(caught.exception))

    def test_requested_engine_is_not_replaced(self):
        with self.assertRaises(container.ContainerError):
            self.find({"docker", "podman"}, {"docker": 0}, preferred="podman")


class TestCommands(unittest.TestCase):
    def setUp(self):
        self.sandbox = container.Sandbox("docker", "python", "http://127.0.0.1:11434")
        self.sandbox.image = "image-id"

    def agent(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "fake-key"}):
            return self.sandbox.agent_command(
                "name", REPO, STATUS, {"OLLAMA_MODEL": "m"}, ["agent"]
            )

    def test_containers_have_no_network_or_privileges(self):
        check = self.sandbox.check_command("name", REPO, ["python", "-V"])
        for command in (self.agent(), check):
            options = command[: command.index("image-id")]
            for option in (
                "--network=none",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--rm",
            ):
                self.assertIn(option, options)
            self.assertNotIn("--privileged", options)

    def test_agent_gets_only_the_repo_status_and_sockets(self):
        command = self.agent()
        mounts = [command[i + 1] for i, part in enumerate(command) if part == "-v"]
        self.assertEqual(
            mounts,
            [f"{REPO}:/workspace", f"{STATUS}:/status", f"{self.sandbox.id}:/run/bench:ro"],
        )
        self.assertNotIn("fake-key", " ".join(command))
        self.assertNotIn("ANTHROPIC_API_KEY", " ".join(command))

    def test_graded_code_cannot_reach_the_gateway(self):
        command = self.sandbox.check_command("name", REPO, ["python"])
        mounts = [command[i + 1] for i, part in enumerate(command) if part == "-v"]
        self.assertEqual(mounts, [f"{REPO}:/workspace"])

    def test_language_without_an_image_is_rejected(self):
        with self.assertRaises(container.ContainerError):
            container.Sandbox("docker", "cobol", "http://127.0.0.1:11434")

    def test_every_task_language_has_an_image_and_registry(self):
        dockerfile = container.DOCKERFILE.read_text(encoding="utf-8")
        targets = set(re.findall(r"^FROM \S+ AS (\S+)$", dockerfile, re.MULTILINE))
        tasks = (REPO_ROOT / "eval" / "bench" / "tasks").glob("*/task.json")
        languages = {json.loads(t.read_text(encoding="utf-8"))["language"] for t in tasks}
        for supported in (targets, set(container.REGISTRIES), set(container.REGISTRY_TEST_URLS)):
            self.assertEqual(languages - supported, set())

    def test_local_ollama_address_is_translated(self):
        translate = container.url_from_container
        self.assertEqual(translate("http://localhost:11434"), "http://host.docker.internal:11434")
        # An address from the documentation range, so it never belongs to this machine.
        self.assertEqual(translate("http://192.0.2.5:1234"), "http://192.0.2.5:1234")

    def test_finds_the_address_containers_arrive_on(self):
        real_command = self.sandbox.callback_command

        def run_locally(name, port, token):
            # Run the container's code here, connecting to localhost instead of the host alias.
            _python, flag, code, _host, *rest = real_command(name, port, token)[-6:]
            return [sys.executable, flag, code, "127.0.0.1", *rest]

        with (
            mock.patch.object(self.sandbox, "callback_command", run_locally),
            mock.patch.object(self.sandbox, "remove"),
        ):
            self.assertEqual(self.sandbox.find_host_address(), "127.0.0.1")

    def test_blocked_container_is_explained(self):
        failing = [sys.executable, "-c", "raise SystemExit('no route')"]
        with (
            mock.patch.object(self.sandbox, "callback_command", return_value=failing),
            mock.patch.object(self.sandbox, "remove"),
            self.assertRaisesRegex(container.ContainerError, "firewall(.|\n)*no route"),
        ):
            self.sandbox.find_host_address(timeout=1)

    def test_setup_steps_use_the_address_found(self):
        steps = container.ollama_setup_steps("192.0.2.1", 1234)
        self.assertIn("OLLAMA_HOST=192.0.2.1:1234", steps)
        self.assertIn("--ollama-url http://192.0.2.1:1234", steps)
        self.assertNotIn("OLLAMA_HOST", container.ollama_setup_steps("127.0.0.1"))

    def test_image_never_receives_tasks(self):
        text = (DOCKER_DIR / "Dockerfile").read_text(encoding="utf-8")
        sources = [
            source
            for line in text.splitlines()
            if line.startswith("COPY ")
            for source in line.split()[1:-1]
        ]
        self.assertTrue(sources)
        for source in sources:
            self.assertNotIn("tasks", source)
            self.assertNotIn(source.rstrip("/"), {".", "eval", "eval/bench"})

    def test_failed_start_cleans_up(self):
        calls = []

        def run(*args, **_kwargs):
            calls.append(args)
            return subprocess.CompletedProcess(args, int(args[0] == "run"), "id\n", "disk full")

        with mock.patch.object(self.sandbox, "engine_run", run):
            with self.assertRaisesRegex(container.ContainerError, "disk full"):
                self.sandbox.__enter__()
        self.assertIn(("rm", "-f", "id"), calls)
        self.assertIn(("volume", "rm", "-f", self.sandbox.id), calls)


class FakeOllama(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.reply(b'{"version": "1"}')

    def do_POST(self):
        self.reply(self.rfile.read(int(self.headers["Content-Length"])))

    def reply(self, body: bytes):
        self.server.seen.append((self.command, self.path))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


@unittest.skipUnless(os.name == "posix", "the gateway runs only in Linux containers")
class TestGateway(unittest.TestCase):
    def setUp(self):
        self.net = _load("bench_net", DOCKER_DIR / "net.py")
        self.ollama = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
        self.ollama.seen = []
        self.start(self.ollama)
        self.ollama_port = self.ollama.server_address[1]
        quiet = mock.patch.object(self.net.GatewayHandler, "log_message")
        quiet.start()
        self.addCleanup(quiet.stop)

    def start(self, server):
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

    def connect(self, *registries: str) -> socket.socket:
        """Connect in memory to the registry gateway, or to the Ollama one without arguments.

        The container check covers the real sockets.
        """
        client, gateway = socket.socketpair()
        client.settimeout(10)
        self.addCleanup(client.close)
        ollama = urllib.parse.urlsplit(f"http://127.0.0.1:{self.ollama_port}")
        server = types.SimpleNamespace(
            upstream=None if registries else ollama, registries=frozenset(registries)
        )

        def serve():
            with gateway:
                self.net.GatewayHandler(gateway, "", server)

        threading.Thread(target=serve, daemon=True).start()
        return client

    def ask(self, request: bytes, *registries: str) -> bytes:
        """Send raw bytes and return everything that comes back."""
        client = self.connect(*registries)
        client.sendall(request)
        answer = b""
        while data := client.recv(65536):
            answer += data
        return answer

    def test_allowed_ollama_calls_are_forwarded(self):
        answer = self.ask(b"GET /api/version HTTP/1.1\r\nHost: x\r\n\r\n")
        self.assertIn(b" 200 ", answer)
        self.assertIn(b'{"version": "1"}', answer)
        answer = self.ask(
            b"POST /api/generate HTTP/1.1\r\nHost: x\r\nContent-Length: 11\r\n\r\nhello world"
        )
        self.assertTrue(answer.endswith(b"hello world"), answer)

    def test_other_ollama_calls_are_refused(self):
        for line in (
            "DELETE /api/delete",
            "POST /api/pull",
            "POST /api/create",
            "POST /api/tags",
            "GET /api/../api/tags",
            "GET http://127.0.0.1/api/tags",
            "CONNECT 127.0.0.1:22",
        ):
            with self.subTest(line):
                answer = self.ask(f"{line} HTTP/1.1\r\nHost: x\r\n\r\n".encode())
                self.assertIn(b" 403 ", answer)
        self.assertEqual(self.ollama.seen, [])

    def test_second_request_on_a_connection_is_not_forwarded(self):
        first = b"GET /api/version HTTP/1.1\r\nHost: x\r\n\r\n"
        second = b"GET /api/tags HTTP/1.1\r\nHost: x\r\n\r\n"
        self.ask(first + second)
        self.assertEqual(self.ollama.seen, [("GET", "/api/version")])

    def test_only_listed_registries_can_be_reached(self):
        allowed = f"127.0.0.1:{self.ollama_port}"
        client = self.connect(allowed)
        client.sendall(f"CONNECT {allowed} HTTP/1.1\r\n\r\n".encode())
        self.assertIn(b" 200 ", client.recv(65536))
        client.sendall(b"GET /through-tunnel HTTP/1.1\r\nHost: x\r\n\r\n")
        self.assertIn(b" 200 ", client.recv(65536))
        self.assertEqual(self.ollama.seen, [("GET", "/through-tunnel")])

        for other in ("example.com:443", "127.0.0.1:22", f"{allowed}.example.com:443", "x"):
            with self.subTest(other):
                answer = self.ask(f"CONNECT {other} HTTP/1.1\r\n\r\n".encode(), allowed)
                self.assertIn(b" 403 ", answer)
        answer = self.ask(b"GET http://example.com/ HTTP/1.1\r\nHost: x\r\n\r\n", allowed)
        self.assertIn(b" 403 ", answer)


if __name__ == "__main__":
    unittest.main()
