"""Choose how a message is sent."""

from __future__ import annotations

from notify.channels import email, sms

CHANNELS = {"email": email.send, "sms": sms.send}


def notify(channel: str, target: str, text: str) -> str:
    """Send a message and return a line for the log."""
    if channel not in CHANNELS:
        raise ValueError(f"unknown channel: {channel}")
    return CHANNELS[channel](target, text)
