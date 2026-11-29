"""Reusable, permission-gated tools for MACA agents."""

from maca.tools.web_access import (
    AUTHORITATIVE_DOMAINS,
    WebAccessTool,
    WebPageResult,
    is_authoritative_url,
)

__all__ = [
    "AUTHORITATIVE_DOMAINS",
    "WebAccessTool",
    "WebPageResult",
    "is_authoritative_url",
]
