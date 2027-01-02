"""Run benchmark agents and graded code in Docker or Podman containers.

Agent containers have no network of their own; see ``eval/bench/docker/net.py``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = REPO_ROOT / "eval" / "bench" / "docker" / "Dockerfile"
ENGINES = ("docker", "podman")
HOST_ALIAS = "host.docker.internal"
PYTHON = "/opt/swainiti/.venv/bin/python"
NET_SCRIPT = "/opt/swainiti/bench/net.py"
RUNNER_SCRIPT = "/opt/swainiti/local/scripts/run_benchmark.py"
AGENT_COMMAND = (PYTHON, RUNNER_SCRIPT, "--internal-agent", "/status/status.json")
PROBE_COMMAND = (PYTHON, "/opt/swainiti/bench/probe.py", "/status/probe.json")
# Package registries the agent may use, for each language that has an image.
REGISTRIES = {"python": ("pypi.org:443", "files.pythonhosted.org:443")}
REGISTRY_TEST_URLS = {"python": "https://pypi.org/simple/pip/"}
LIMITS = ("--memory=4g", "--cpus=4", "--pids-limit=512")
SETUP_STEPS = (
    "The benchmark runs model-written code in containers, so it needs Docker or Podman.\n"
    "  1. Install Docker (https://docs.docker.com/get-docker/) or Podman (https://podman.io).\n"
    "  2. Start it: open Docker Desktop, or run 'podman machine start' on macOS and Windows.\n"
    "  3. Check that 'docker info' or 'podman info' works, then run this command again."
)


class ContainerError(RuntimeError):
    """A container could not be prepared or started."""


def find_engine(preferred: str = "") -> str:
    """Return a working container engine, or explain how to set one up."""
    problems = []
    for name in (preferred,) if preferred else ENGINES:
        if shutil.which(name) is None:
            problems.append(f"{name}: not installed")
            continue
        try:
            proc = subprocess.run([name, "info"], capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            problems.append(f"{name}: did not answer")
            continue
        if proc.returncode == 0:
            return name
        problems.append(f"{name}: installed, but not running or not allowed")
    raise ContainerError(f"{SETUP_STEPS}\n({'; '.join(problems)})")


def url_from_container(url: str) -> str:
    """Point an address on this machine at the host, as seen from a container."""
    parts = urllib.parse.urlsplit(url)
    if parts.hostname not in {"localhost", "127.0.0.1", "::1"}:
        return url
    return f"{parts.scheme}://{HOST_ALIAS}:{parts.port or 80}"


class Sandbox:
    """One language's image and gateway. Use as a context manager."""

    def __init__(self, engine: str, language: str, ollama_url: str):
        if language not in REGISTRIES:
            raise ContainerError(f"There is no benchmark image for {language!r} yet.")
        self.engine = engine
        self.language = language
        self.ollama_url = ollama_url
        self.image = ""
        self.id = f"swainiti-bench-{uuid.uuid4().hex[:8]}"
        self.gateway = f"{self.id}-gateway"

    def engine_run(self, *args: str, timeout: float = 120) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [self.engine, *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )

    def build(self) -> None:
        tag = f"swainiti-bench-{self.language}"
        proc = self.engine_run(
            "build", "-q", "-f", str(DOCKERFILE), "--target", self.language, "-t", tag,
            str(REPO_ROOT), timeout=1800,
        )  # fmt: skip
        if proc.returncode != 0:
            raise ContainerError(f"Could not build the {self.language} image:\n{proc.stderr}")
        self.image = proc.stdout.strip().splitlines()[-1]

    def base_args(self, name: str) -> list[str]:
        """Restrictions shared by every container."""
        args = [
            "run", "--rm", "--init", "--name", name, "--cap-drop=ALL",
            "--security-opt=no-new-privileges", *LIMITS,
        ]  # fmt: skip
        if hasattr(os, "getuid"):
            # Files written to mounted folders then belong to the current user.
            args.append(f"--user={os.getuid()}:{os.getgid()}")
            if self.engine == "podman":
                args.append("--userns=keep-id")
        if self.engine == "podman":
            args.append("--http-proxy=false")
        return args

    def agent_command(
        self,
        name: str,
        repo: Path,
        status_dir: Path,
        env: Mapping[str, str],
        command: Sequence[str],
    ) -> list[str]:
        """Command line that runs ``command`` in the agent container."""
        proxy = "http://127.0.0.1:3128"
        full_env = {
            **env,
            "OLLAMA_API_URL": "http://127.0.0.1:11434",
            "HTTPS_PROXY": proxy,
            "https_proxy": proxy,
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
        }
        return [
            self.engine, *self.base_args(name), "-i", "--network=none",
            "-v", f"{repo}:/workspace", "-v", f"{status_dir}:/status",
            "-v", f"{self.id}:/run/bench:ro",
            *(arg for key, value in full_env.items() for arg in ("-e", f"{key}={value}")),
            self.image, PYTHON, NET_SCRIPT, "relay", *command,
        ]  # fmt: skip

    def check_command(self, name: str, repo: Path, command: Sequence[str]) -> list[str]:
        """Command line that grades ``repo`` with no network at all."""
        return [
            self.engine, *self.base_args(name), "--network=none", "-v", f"{repo}:/workspace",
            self.image, *command,
        ]  # fmt: skip

    def new_name(self) -> str:
        return f"{self.id}-{uuid.uuid4().hex[:8]}"

    def remove(self, name: str) -> None:
        self.engine_run("rm", "-f", name)

    def start_gateway(self) -> None:
        volume = self.engine_run("volume", "create", self.id)
        if volume.returncode != 0:
            raise ContainerError(f"Could not create a volume:\n{volume.stderr}")
        args = self.base_args(self.gateway)
        proc = self.engine_run(
            *args, "-d", f"--add-host={HOST_ALIAS}:host-gateway", "-v", f"{self.id}:/run/bench",
            self.image, PYTHON, NET_SCRIPT, "gateway",
            "--ollama-url", url_from_container(self.ollama_url),
            *(arg for host in REGISTRIES[self.language] for arg in ("--allow", host)),
        )  # fmt: skip
        if proc.returncode != 0:
            raise ContainerError(f"Could not start the gateway:\n{proc.stderr}")
        self.wait_for_ollama()

    def wait_for_ollama(self) -> None:
        url = f"{url_from_container(self.ollama_url)}/api/version"
        code = f"import urllib.request; urllib.request.urlopen({url!r}, timeout=5)"
        for _ in range(5):
            proc = self.engine_run("exec", self.gateway, PYTHON, "-c", code)
            if proc.returncode == 0:
                return
            time.sleep(1)
        reason = (proc.stderr.strip().splitlines() or ["no answer"])[-1]
        raise ContainerError(
            f"Containers cannot reach Ollama at {url}: {reason}\n"
            "Check that Ollama is running. On Linux it accepts only local connections by default: "
            "restart it with OLLAMA_HOST set to the container bridge address (often 172.17.0.1), and "
            "pass that address here too, for example --ollama-url http://172.17.0.1:11434."
        )

    def __enter__(self) -> "Sandbox":
        try:
            self.build()
            self.start_gateway()
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Remove everything this run created, except the image, which is kept as a cache."""
        listed = self.engine_run("ps", "-aq", "--filter", f"name={self.id}")
        for container in listed.stdout.split():
            self.remove(container)
        self.engine_run("volume", "rm", "-f", self.id)
