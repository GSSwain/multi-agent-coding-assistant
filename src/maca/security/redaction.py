"""Secret-file deny list and outbound/artifact secret redaction (OWASP LLM02:2026)."""

from __future__ import annotations

import os
import re
from typing import Any, FrozenSet, Pattern, Tuple

# Template env files that safely hold placeholders rather than live secrets.
_SAFE_ENV_TEMPLATES: FrozenSet[str] = frozenset(
    {
        ".env.example",
        ".env.sample",
        ".env.template",
        ".env.dist",
        ".env.defaults",
    }
)

_SENSITIVE_DIR_SEGMENTS: FrozenSet[str] = frozenset(
    {
        ".ssh",
        ".aws",
        ".gnupg",
        ".kube",
        ".gcloud",
        ".azure",
    }
)

_SENSITIVE_BASENAMES: FrozenSet[str] = frozenset(
    {
        ".env",
        ".netrc",
        ".pypirc",
        ".npmrc",
        ".htpasswd",
        "id_rsa",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
        "credentials",
        "credentials.json",
        "credentials.yml",
        "credentials.yaml",
        "secrets.json",
        "secrets.yml",
        "secrets.yaml",
        "secrets.toml",
        "master.key",
        "kubeconfig",
        "gcloud-credentials.json",
        "application_default_credentials.json",
    }
)

_SENSITIVE_EXTENSIONS: FrozenSet[str] = frozenset(
    {
        ".pem",
        ".key",
        ".p12",
        ".pfx",
        ".jks",
        ".keystore",
        ".pkcs12",
        ".secret",
        ".kdbx",
    }
)

_SENSITIVE_NAME_PATTERNS: Tuple[Pattern[str], ...] = (
    re.compile(r"^\.env(?:\..+)?$", re.IGNORECASE),
    re.compile(r"^id_(?:rsa|dsa|ecdsa|ed25519)(?:\..+)?$", re.IGNORECASE),
    re.compile(r"^.*service[-_]?account.*\.json$", re.IGNORECASE),
    re.compile(r"^.*[-_.]?credentials\.json$", re.IGNORECASE),
)

_SECRET_PATTERNS: Tuple[Tuple[str, Pattern[str]], ...] = (
    (
        "PRIVATE_KEY",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]+?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
    ),
    ("ANTHROPIC_KEY", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("OPENAI_KEY", re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{24,}\b")),
    ("GOOGLE_API_KEY", re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b")),
    ("GITHUB_TOKEN", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b")),
    ("GITHUB_PAT", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{30,}\b")),
    ("AWS_ACCESS_KEY", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("SLACK_TOKEN", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b")),
    ("STRIPE_KEY", re.compile(r"\b(?:sk|rk)_live_[0-9A-Za-z]{20,}\b")),
    (
        "BEARER_TOKEN",
        re.compile(r"(?i)(Authorization\s*:\s*Bearer\s+)([A-Za-z0-9._\-]{16,})"),
    ),
    (
        "JWT",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    ),
    (
        "ENV_SECRET",
        re.compile(
            r"(?im)^(\s*(?:export\s+)?[A-Z0-9_]*(?:API_KEY|SECRET_KEY|ACCESS_TOKEN|PRIVATE_KEY|PASSWORD|AUTH_TOKEN|CLIENT_SECRET)[A-Z0-9_]*\s*[:=]\s*['\"]?)([^\s'\"#]{12,})(['\"]?)"
        ),
    ),
)

_PLACEHOLDER_MARKERS: FrozenSet[str] = frozenset(
    {
        "your-",
        "example",
        "placeholder",
        "changeme",
        "replace_me",
        "dummy",
        "test_key",
        "fake_",
        "redacted",
    }
)


def is_sensitive_secret_path(rel_path: str) -> bool:
    """Return True if ``rel_path`` likely contains credentials, private keys, or live env secrets."""
    norm = (rel_path or "").strip().replace("\\", "/").lstrip("/")
    if not norm:
        return False
    parts = [p.lower() for p in norm.split("/") if p]
    if any(seg in _SENSITIVE_DIR_SEGMENTS for seg in parts[:-1]):
        return True

    basename = parts[-1]
    if basename in _SAFE_ENV_TEMPLATES:
        return False
    if basename in _SENSITIVE_BASENAMES:
        return True

    _, ext = os.path.splitext(basename)
    if ext in _SENSITIVE_EXTENSIONS:
        return True

    return any(pat.match(basename) is not None for pat in _SENSITIVE_NAME_PATTERNS)


def _looks_like_placeholder(value: str) -> bool:
    lower = value.lower()
    return any(marker in lower for marker in _PLACEHOLDER_MARKERS)


def redact_secrets(text: str) -> Tuple[str, int]:
    """Scrub recognized secrets/tokens from ``text`` and return ``(redacted_text, count)``."""
    if not text:
        return text, 0

    redacted = text
    total = 0

    for label, pattern in _SECRET_PATTERNS:
        if label == "BEARER_TOKEN":

            def _repl_bearer(match: re.Match[str], _lbl: str = label) -> str:
                nonlocal total
                val = match.group(2)
                if _looks_like_placeholder(val):
                    return match.group(0)
                total += 1
                return f"{match.group(1)}[REDACTED:{_lbl}]"

            redacted = pattern.sub(_repl_bearer, redacted)
        elif label == "ENV_SECRET":

            def _repl_env(match: re.Match[str], _lbl: str = label) -> str:
                nonlocal total
                val = match.group(2)
                if _looks_like_placeholder(val) or val.startswith("[REDACTED:"):
                    return match.group(0)
                total += 1
                return f"{match.group(1)}[REDACTED:{_lbl}]{match.group(3)}"

            redacted = pattern.sub(_repl_env, redacted)
        else:

            def _repl_plain(match: re.Match[str], _lbl: str = label) -> str:
                nonlocal total
                val = match.group(0)
                if _looks_like_placeholder(val):
                    return val
                total += 1
                return f"[REDACTED:{_lbl}]"

            redacted = pattern.sub(_repl_plain, redacted)

    return redacted, total


def redact_structure(obj: Any) -> Any:
    """Recursively redact secrets inside JSON-like dicts, lists, tuples, and strings."""
    if isinstance(obj, str):
        cleaned, _ = redact_secrets(obj)
        return cleaned
    if isinstance(obj, dict):
        return {k: redact_structure(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact_structure(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(redact_structure(item) for item in obj)
    return obj
