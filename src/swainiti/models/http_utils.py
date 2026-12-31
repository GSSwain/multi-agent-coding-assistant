"""Shared HTTP/SSL helpers for Swainiti remote model clients."""

from __future__ import annotations

import os
import ssl


def create_ssl_context() -> ssl.SSLContext:
    """Create a verified SSL context, honoring ``SSL_CERT_FILE`` / ``REQUESTS_CA_BUNDLE`` first."""
    cafile = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
    if cafile and os.path.isfile(cafile):
        return ssl.create_default_context(cafile=cafile)
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()
