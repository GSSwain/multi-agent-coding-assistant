"""Send text messages."""

from __future__ import annotations

MAX_LENGTH = 160


def send(number: str, text: str) -> str:
    """Send a text message and return a line for the log."""
    if not number.startswith("+"):
        raise ValueError("number must start with +")
    if len(text) > MAX_LENGTH:
        text = text[: MAX_LENGTH - 3] + "..."
    return f"SMS to {number}: {text}"
