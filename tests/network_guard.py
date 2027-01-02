"""Stop unit tests from connecting to anything outside this machine.

Product code often catches connection errors, so raising one is not enough: every attempt is
also recorded, and the test that made it fails.
"""

from __future__ import annotations

import atexit
import ipaddress
import os
import shutil
import socket
import tempfile
import unittest
from typing import Any

API_KEY_VARS = (
    "ANTHROPIC_API_KEY",
    "CLAUDE_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GOOGLE_SEARCH_API_KEY",
    "GOOGLE_SEARCH_CX",
)
# A proxy on localhost would hide outside connections from this guard.
PROXY_VARS = ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy", "grpc_proxy")

attempts: list[str] = []


class OutsideConnectionError(OSError):
    """Raised when a test tries to reach another machine."""


def is_local(host: Any) -> bool:
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    if host in (None, "", "localhost"):
        return True
    try:
        address = ipaddress.ip_address(str(host).split("%")[0])
    except ValueError:
        return False
    return address.is_loopback or address.is_unspecified


def _check(host: Any) -> None:
    if not is_local(host):
        attempts.append(str(host))
        raise OutsideConnectionError(f"Unit tests must not connect to {host!r}; mock the call.")


def _fail_on_attempts(test: unittest.TestCase) -> None:
    hosts = sorted(set(attempts))
    attempts.clear()
    if hosts:
        test.fail(f"Test tried to connect to: {', '.join(hosts)}. Mock the call instead.")


def install() -> None:
    """Install the guard once, before any product module reads its settings."""
    if getattr(socket, "_swainiti_guard", False):
        return
    setattr(socket, "_swainiti_guard", True)
    for name in API_KEY_VARS:
        os.environ.pop(name, None)
    for name in PROXY_VARS:
        os.environ.pop(name, None)
        os.environ.pop(name.upper(), None)
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"

    # Lookups saved by earlier runs would hide outside connections on some machines only, so
    # every test starts with an empty knowledge folder.
    knowledge_dir = tempfile.mkdtemp(prefix="swainiti-test-knowledge-")
    atexit.register(shutil.rmtree, knowledge_dir, ignore_errors=True)
    os.environ["SWAINITI_KNOWLEDGE_DIR"] = knowledge_dir

    real_getaddrinfo = socket.getaddrinfo
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    real_run = unittest.TestCase.run

    def getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        _check(host)
        return real_getaddrinfo(host, *args, **kwargs)

    def connect(self: socket.socket, address: Any) -> Any:
        if self.family in (socket.AF_INET, socket.AF_INET6):
            _check(address[0])
        return real_connect(self, address)

    def connect_ex(self: socket.socket, address: Any) -> Any:
        if self.family in (socket.AF_INET, socket.AF_INET6):
            _check(address[0])
        return real_connect_ex(self, address)

    def run(self: unittest.TestCase, result: Any = None) -> Any:
        attempts.clear()
        shutil.rmtree(knowledge_dir, ignore_errors=True)
        self.addCleanup(_fail_on_attempts, self)
        return real_run(self, result)

    setattr(socket, "getaddrinfo", getaddrinfo)
    setattr(socket.socket, "connect", connect)
    setattr(socket.socket, "connect_ex", connect_ex)
    setattr(unittest.TestCase, "run", run)
