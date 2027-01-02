"""Tests for the guard that keeps unit tests off the network."""

from __future__ import annotations

import os
import socket
import unittest
import urllib.request

from tests import network_guard


class TestNetworkGuard(unittest.TestCase):
    def run_inner(self, body):
        """Run ``body`` as its own test and return the result."""

        class Inner(unittest.TestCase):
            def test_body(self):
                body()

        result = unittest.TestResult()
        Inner("test_body").run(result)
        return result

    def test_swallowed_outside_request_still_fails_the_test(self):
        def body():
            try:
                urllib.request.urlopen("https://example.com", timeout=1)
            except Exception:
                pass

        result = self.run_inner(body)
        self.assertEqual(len(result.failures), 1)
        self.assertIn("example.com", result.failures[0][1])

    def test_direct_ip_connection_is_blocked(self):
        def body():
            with socket.socket() as sock:
                sock.connect_ex(("192.0.2.1", 80))

        result = self.run_inner(body)
        self.assertFalse(result.wasSuccessful())
        self.assertIn("192.0.2.1", str(result.errors + result.failures))

    def test_local_connections_are_allowed(self):
        def body():
            with socket.create_server(("127.0.0.1", 0)) as server:
                socket.create_connection(server.getsockname(), timeout=5).close()

        self.assertTrue(self.run_inner(body).wasSuccessful())

    def test_local_address_boundaries(self):
        for host in ("localhost", "127.0.0.1", "127.255.255.254", "::1", "0.0.0.0", None, ""):
            self.assertTrue(network_guard.is_local(host), host)
        for host in ("126.255.255.255", "128.0.0.1", "10.0.0.1", "localhost.example.com"):
            self.assertFalse(network_guard.is_local(host), host)

    def test_api_keys_and_proxies_are_removed(self):
        for name in network_guard.API_KEY_VARS + network_guard.PROXY_VARS:
            self.assertNotIn(name, os.environ)


if __name__ == "__main__":
    unittest.main()
