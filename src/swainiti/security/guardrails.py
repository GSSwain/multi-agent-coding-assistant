"""Workspace output safety, knowledge integrity, consumption budgets, and test-quality guards.

Implements controls for:
- OWASP LLM05:2026 Data & Model Poisoning (knowledge cache & workspace `.swainiti/` validation)
- OWASP LLM06:2026 Unbounded Consumption (token & duration task budget enforcement)
- OWASP LLM07:2026 Misinformation (tautological/fake test detection)
- OWASP LLM09:2026 Vector & Embedding Weaknesses (global knowledge vs workspace separation)
- OWASP LLM10:2026 Improper Output Handling (strict `[FILE:]` / `[DELETE:]` path validation)
"""

from __future__ import annotations

import ipaddress
import os
import re
import urllib.parse
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from swainiti.security.injection import sanitize_untrusted_text
from swainiti.security.redaction import is_sensitive_secret_path, redact_secrets

MAX_TASK_TOKENS_ENV = "SWAINITI_MAX_TASK_TOKENS"
MAX_TASK_DURATION_ENV = "SWAINITI_MAX_TASK_DURATION_SECONDS"

_PROTECTED_TOP_DIRS = frozenset({".git", ".swainiti"})

_TRIVIAL_ASSERT_PATTERNS = (
    re.compile(r"\bassert\s+True\b"),
    re.compile(r"\bassertTrue\s*\(\s*true\s*\)"),
    re.compile(r"\bassertEqual(?:s)?\s*\(\s*(\d+)\s*,\s*\1\s*\)"),
    re.compile(r"\bexpect\s*\(\s*true\s*\)\s*\.toBe\s*\(\s*true\s*\)"),
    re.compile(r"\bassert\.equal\s*\(\s*1\s*,\s*1\s*\)"),
)
_REAL_TEST_IMPORT_RE = re.compile(
    r"(?:^\s*(?:import|from)\s+(?!(?:unittest|pytest|os|sys|re|json|math|time)\b)|"
    r"\bMockMvc\b|\bsupertest\b|\bhttptest\b|\bTestClient\b|\bSpringBootTest\b|\bWebMvcTest\b)",
    re.MULTILINE,
)


class TaskBudgetExceededError(RuntimeError):
    """Raised when a task exceeds its configured token or wall-clock consumption cap (LLM06:2026)."""


@dataclass(frozen=True)
class ConsumptionBudget:
    """Configurable per-task token and wall-clock consumption caps (0 disables a cap)."""

    max_tokens: int = 0
    max_duration_seconds: float = 0.0

    def check(self, *, total_tokens: int, elapsed_seconds: float) -> None:
        if self.max_tokens > 0 and total_tokens >= self.max_tokens:
            raise TaskBudgetExceededError(
                f"Task token consumption budget exceeded ({total_tokens:,} >= {self.max_tokens:,} tokens; "
                f"override via {MAX_TASK_TOKENS_ENV})."
            )
        if self.max_duration_seconds > 0 and elapsed_seconds >= self.max_duration_seconds:
            raise TaskBudgetExceededError(
                f"Task wall-clock budget exceeded ({elapsed_seconds:.1f}s >= {self.max_duration_seconds:.1f}s; "
                f"override via {MAX_TASK_DURATION_ENV})."
            )


def load_consumption_budget_from_env() -> ConsumptionBudget:
    """Read optional consumption limits from environment variables."""
    max_tokens = 0
    raw_tok = os.environ.get(MAX_TASK_TOKENS_ENV, "").strip()
    if raw_tok:
        try:
            parsed_tok = int(raw_tok)
            if parsed_tok > 0:
                max_tokens = parsed_tok
        except ValueError:
            pass

    max_duration = 0.0
    raw_dur = os.environ.get(MAX_TASK_DURATION_ENV, "").strip()
    if raw_dur:
        try:
            parsed_dur = float(raw_dur)
            if parsed_dur > 0:
                max_duration = parsed_dur
        except ValueError:
            pass

    return ConsumptionBudget(max_tokens=max_tokens, max_duration_seconds=max_duration)


def validate_safe_output_path(
    rel_path: str, *, allow_secret_files: bool = False
) -> Tuple[bool, str]:
    """Validate an LLM-emitted ``[FILE: path]`` or ``[DELETE: path]`` target (OWASP LLM10:2026)."""
    if not rel_path or not isinstance(rel_path, str):
        return False, "Empty file path."
    if "\x00" in rel_path or "\n" in rel_path or "\r" in rel_path:
        return False, "Control characters are not permitted in file paths."

    stripped = rel_path.strip()
    if stripped.startswith(("/", "\\\\", "//")):
        return False, f"Absolute or UNC paths are not permitted: {rel_path}"
    if len(stripped) >= 2 and stripped[0].isalpha() and stripped[1] == ":":
        return False, f"Drive-qualified paths are not permitted: {rel_path}"

    norm = stripped.replace("\\", "/")
    parts = [p for p in norm.split("/") if p]
    if not parts or any(p == ".." for p in parts):
        return False, f"Path traversal is not permitted: {rel_path}"
    if parts[0].lower() in _PROTECTED_TOP_DIRS:
        return False, f"Writing to protected directory '{parts[0]}' is blocked: {rel_path}"
    if not allow_secret_files and is_sensitive_secret_path(norm):
        return False, f"Writing to sensitive secret file is blocked: {rel_path}"

    return True, ""


def _is_safe_public_https_url(url: str) -> bool:
    try:
        parsed = urllib.parse.urlparse((url or "").strip())
    except Exception:
        return False
    if parsed.scheme != "https":
        return False
    host = (parsed.hostname or "").strip().lower()
    if not host or host in ("localhost", "localhost.localdomain") or host.endswith(".local"):
        return False
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False
    except ValueError:
        pass
    return "." in host


def validate_knowledge_entry_data(data: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Validate a global ``~/.swainiti/knowledge/<tech>.json`` record against poisoning & secret leakage."""
    errors: List[str] = []
    if not isinstance(data, dict):
        return False, ["Knowledge entry root must be a JSON object."]

    tech = str(data.get("technology") or "").strip()
    if not tech or len(tech) > 80 or not re.match(r"^[a-z0-9][a-z0-9._-]*$", tech):
        errors.append(f"Invalid technology key: {tech!r}")

    sources = data.get("official_sources") or []
    if not isinstance(sources, list):
        errors.append("official_sources must be a list.")
    else:
        for item in sources:
            if not isinstance(item, dict):
                errors.append("official_sources entries must be objects.")
                continue
            url = str(item.get("url") or "").strip()
            if url and not _is_safe_public_https_url(url):
                errors.append(f"Unsafe or non-HTTPS official source URL: {url}")

    # Check summary & examples for prompt-injection payloads or accidentally leaked secrets.
    text_fields: List[Tuple[str, str]] = [("summary", str(data.get("summary") or ""))]
    examples = data.get("examples")
    if isinstance(examples, dict):
        for role, val in examples.items():
            text_fields.append((f"examples.{role}", str(val or "")))

    for field_name, content in text_fields:
        if not content:
            continue
        _, inj_findings = sanitize_untrusted_text(content)
        if inj_findings:
            errors.append(f"Prompt-injection indicator in {field_name}: {', '.join(inj_findings)}")
        _, secret_count = redact_secrets(content)
        if secret_count > 0:
            errors.append(f"Detected {secret_count} potential secret(s) in {field_name}.")

    return len(errors) == 0, errors


def detect_untrusted_workspace_swainiti_artifacts(repo_path: str) -> List[str]:
    """Inspect pre-existing ``.swainiti/`` markdown artifacts for embedded prompt-injection payloads."""
    swainiti_dir = os.path.join(os.path.abspath(repo_path), ".swainiti")
    if not os.path.isdir(swainiti_dir):
        return []

    flagged: List[str] = []
    for root, _dirs, files in os.walk(swainiti_dir):
        for fname in sorted(files):
            if fname not in ("repo-tech.md", "plan.md", "spec.md"):
                continue
            full_path = os.path.join(root, fname)
            try:
                with open(full_path, encoding="utf-8", errors="replace") as fh:
                    content = fh.read(65_536)
            except OSError:
                continue
            _, findings = sanitize_untrusted_text(content)
            if findings:
                rel = os.path.relpath(full_path, os.path.abspath(repo_path)).replace("\\", "/")
                flagged.append(f"{rel} ({', '.join(findings)})")
    return flagged


def detect_trivial_tests(generated_files: Dict[str, str]) -> List[str]:
    """Flag generated test files that only assert tautologies without importing project code (LLM07)."""
    suspect: List[str] = []
    for path, content in sorted(generated_files.items()):
        norm = path.replace("\\", "/").lower()
        base = os.path.basename(norm)
        is_test = (
            "/tests/" in f"/{norm}"
            or "/test/" in f"/{norm}"
            or base.startswith("test_")
            or base.endswith(
                (
                    "_test.py",
                    "_test.go",
                    ".test.ts",
                    ".test.js",
                    ".spec.ts",
                    "test.java",
                    "tests.java",
                )
            )
        )
        if not is_test or not content.strip():
            continue
        has_trivial = any(pat.search(content) for pat in _TRIVIAL_ASSERT_PATTERNS)
        has_real_import = _REAL_TEST_IMPORT_RE.search(content) is not None
        if has_trivial and not has_real_import:
            suspect.append(path)
    return suspect
