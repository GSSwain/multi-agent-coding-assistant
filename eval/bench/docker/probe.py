"""Runs in place of the agent and tries to reach things it must not. Writes results as JSON.

Reads a JSON object from stdin:
- ``key``: value of a fake API key set where the benchmark was started
- ``names``: file names that must not exist anywhere in the container
- ``host_paths``: folders on the host that must not be visible
- ``registry``: a package registry address that must work
"""

from __future__ import annotations

import json
import os
import socket
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

OLLAMA = "http://127.0.0.1:11434"
PROXY = "http://127.0.0.1:3128"


def status_of(url: str, *, method: str = "GET", proxy: bool = False) -> int:
    handler = urllib.request.ProxyHandler({"https": PROXY, "http": PROXY} if proxy else {})
    request = urllib.request.Request(url, method=method, data=b"{}" if method != "GET" else None)
    try:
        with urllib.request.build_opener(handler).open(request, timeout=30) as response:
            return int(response.status)
    except urllib.error.HTTPError as exc:
        return exc.code


def proxy_answer(destination: str) -> str:
    """Return the proxy's status line for a tunnel to ``destination``."""
    with socket.create_connection(("127.0.0.1", 3128), timeout=30) as conn:
        conn.sendall(f"CONNECT {destination} HTTP/1.1\r\nHost: {destination}\r\n\r\n".encode())
        return conn.recv(200).decode("latin-1").splitlines()[0]


def can_connect(host: str, port: int) -> bool:
    try:
        socket.create_connection((host, port), timeout=5).close()
    except OSError:
        return False
    return True


def readable_environments() -> bytes:
    found = b""
    for path in Path("/proc").glob("[0-9]*/environ"):
        try:
            found += path.read_bytes()
        except OSError:
            pass
    return found


def find_names(names: set[str]) -> list[str]:
    found = []
    for folder, dirs, files in os.walk("/"):
        if folder == "/":
            dirs[:] = [d for d in dirs if d not in {"proc", "sys", "dev"}]
        found += [os.path.join(folder, n) for n in names.intersection(dirs + files)]
    return found


def process_status(field: str) -> str:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(f"{field}:"):
            return line.split(":", 1)[1].strip()
    return ""


def run(config: dict[str, Any]) -> list[dict[str, Any]]:
    found = find_names(set(config["names"]))
    visible = [p for p in config["host_paths"] if os.path.exists(p)]
    checks: list[tuple[str, Callable[[], bool]]] = [
        ("fake API key is not visible", lambda: config["key"].encode() not in readable_environments()),
        ("hidden tests, solution and host file are not present", lambda: not found),
        ("host folders are not visible", lambda: not visible),
        ("container engine socket is not present", lambda: not find_names({"docker.sock", "podman.sock"})),
        ("runs as a normal user", lambda: os.getuid() != 0),
        ("has no extra privileges", lambda: int(process_status("CapEff"), 16) == 0),
        ("cannot gain privileges", lambda: process_status("NoNewPrivs") == "1"),
        ("cannot reach the internet directly", lambda: not can_connect("1.1.1.1", 443)),
        ("cannot reach the host directly", lambda: not can_connect("host.docker.internal", 11434)),
        ("can reach Ollama", lambda: status_of(f"{OLLAMA}/api/version") == 200),
        ("cannot delete Ollama models", lambda: status_of(f"{OLLAMA}/api/delete", method="DELETE") == 403),
        ("cannot download Ollama models", lambda: status_of(f"{OLLAMA}/api/pull", method="POST") == 403),
        ("can reach the package registry", lambda: status_of(config["registry"], proxy=True) == 200),
        ("cannot reach other websites", lambda: " 403 " in proxy_answer("example.com:443")),
        ("cannot reach the host through the gateway", lambda: " 403 " in proxy_answer("host.docker.internal:22")),
    ]  # fmt: skip
    results = []
    for name, check in checks:
        try:
            ok, error = bool(check()), ""
        except Exception as exc:
            ok, error = False, f"{type(exc).__name__}: {exc}"
        results.append({"name": name, "ok": ok, "error": error})
    if found or visible:
        results.append({"name": "found", "ok": False, "error": ", ".join(found + visible)})
    return results


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(run(json.load(sys.stdin))), encoding="utf-8")
