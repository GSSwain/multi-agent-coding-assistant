"""The only way in or out of the benchmark's agent container.

The agent container has no network. It shares a folder of Unix sockets with a gateway container:

- ``gateway`` runs in its own container. It forwards the Ollama calls Swainiti needs, and opens
  connections to the listed package registries. Everything else is refused.
- ``relay`` runs inside the agent container. It makes those sockets available on localhost, then
  runs the given command.
"""

from __future__ import annotations

import argparse
import http.client
import os
import socket
import socketserver
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

SOCKET_DIR = Path("/run/bench")
OLLAMA_PORT = 11434
PROXY_PORT = 3128
# Leaves out calls that change models on the host, such as /api/pull and /api/delete.
OLLAMA_CALLS = {
    ("GET", "/api/tags"),
    ("GET", "/api/version"),
    ("GET", "/api/ps"),
    ("POST", "/api/show"),
    ("POST", "/api/generate"),
    ("POST", "/api/chat"),
}


def pump(source: socket.socket, target: socket.socket) -> None:
    """Copy bytes one way until the source closes."""
    try:
        while data := source.recv(65536):
            target.sendall(data)
    except OSError:
        pass
    finally:
        try:
            target.shutdown(socket.SHUT_WR)
        except OSError:
            pass


def join_sockets(a: socket.socket, b: socket.socket) -> None:
    back = threading.Thread(target=pump, args=(b, a), daemon=True)
    back.start()
    pump(a, b)
    back.join()


class GatewayHandler(BaseHTTPRequestHandler):
    """Handles one request per connection, so every request is checked."""

    protocol_version = "HTTP/1.1"
    server: Any

    def log_message(self, format: str, *args: Any) -> None:
        print(format % args, file=sys.stderr, flush=True)

    def refuse(self, reason: str) -> None:
        self.close_connection = True
        self.send_error(403, f"Refused by the benchmark gateway: {reason}")

    def do_CONNECT(self) -> None:
        self.close_connection = True
        if self.server.upstream is not None or self.path.lower() not in self.server.registries:
            return self.refuse("destination not allowed")
        host, _, port = self.path.rpartition(":")
        try:
            remote = socket.create_connection((host, int(port)), timeout=30)
        except OSError as exc:
            return self.send_error(502, f"Cannot connect: {exc}")
        with remote:
            remote.settimeout(None)
            self.send_response(200, "Connection established")
            self.end_headers()
            join_sockets(self.connection, remote)

    def forward(self) -> None:
        self.close_connection = True
        upstream = self.server.upstream
        if upstream is None:
            return self.refuse("only HTTPS connections to package registries are allowed")
        if (self.command, self.path) not in OLLAMA_CALLS:
            return self.refuse("Ollama call not allowed")
        if self.headers.get("Transfer-Encoding"):
            return self.send_error(411, "Content-Length is required")
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        connection = http.client.HTTPConnection(upstream.hostname, upstream.port or 80)
        try:
            connection.request(
                self.command, self.path, body=body, headers={"Content-Type": "application/json"}
            )
            response = connection.getresponse()
            self.send_response(response.status)
            self.send_header("Content-Type", response.getheader("Content-Type", ""))
            self.send_header("Connection", "close")
            self.end_headers()
            while chunk := response.read1(65536):
                self.wfile.write(chunk)
                self.wfile.flush()
        except (OSError, http.client.HTTPException) as exc:
            self.log_message("Ollama request failed: %s", exc)
        finally:
            connection.close()

    do_GET = do_POST = do_PUT = do_DELETE = do_HEAD = do_PATCH = forward


class GatewayServer(socketserver.ThreadingUnixStreamServer):
    """Serves Ollama when ``upstream`` is set, and otherwise the package registries."""

    daemon_threads = True

    def __init__(self, path: Path, *, upstream: str = "", registries: tuple[str, ...] = ()):
        path.unlink(missing_ok=True)
        super().__init__(str(path), GatewayHandler)
        os.chmod(path, 0o666)  # nosec B103 - both containers share only this folder
        self.upstream = urllib.parse.urlsplit(upstream) if upstream else None
        self.registries = frozenset(registries)


class RelayServer(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, port: int, target: Path):
        self.target = target
        super().__init__(("127.0.0.1", port), RelayHandler)


class RelayHandler(socketserver.BaseRequestHandler):
    server: Any

    def handle(self) -> None:
        with socket.socket(socket.AF_UNIX) as remote:
            remote.connect(str(self.server.target))
            join_sockets(self.request, remote)


def serve(server: socketserver.BaseServer) -> None:
    threading.Thread(target=server.serve_forever, daemon=True).start()


def run_gateway(upstream: str, registries: tuple[str, ...], folder: Path = SOCKET_DIR) -> None:
    serve(GatewayServer(folder / "registries.sock", registries=registries))
    serve(GatewayServer(folder / "ollama.sock", upstream=upstream))
    threading.Event().wait()


def run_relay(command: list[str], folder: Path = SOCKET_DIR) -> int:
    targets = {OLLAMA_PORT: folder / "ollama.sock", PROXY_PORT: folder / "registries.sock"}
    deadline = time.monotonic() + 30
    while not all(path.exists() for path in targets.values()):
        if time.monotonic() > deadline:
            print("The benchmark gateway did not start.", file=sys.stderr)
            return 97
        time.sleep(0.1)
    for port, path in targets.items():
        serve(RelayServer(port, path))
    return subprocess.call(command)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    gateway = modes.add_parser("gateway")
    gateway.add_argument("--ollama-url", required=True)
    gateway.add_argument("--allow", action="append", default=[], help="Registry as host:port.")
    relay = modes.add_parser("relay")
    relay.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.mode == "gateway":
        run_gateway(args.ollama_url, tuple(args.allow))
        return 0
    return run_relay(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
