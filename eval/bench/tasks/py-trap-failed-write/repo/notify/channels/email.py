"""Send messages by email."""

from __future__ import annotations


def send(address: str, text: str) -> str:
    """Send an email and return a line for the log."""
    if "@" not in address:
        raise ValueError("address must contain @")
    return f"Email to {address}: {text}"
