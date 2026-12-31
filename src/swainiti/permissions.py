"""Persistent workspace and website permission tracking for Swainiti.

Stores canonical directory paths (``granted_paths``) and approved website
domains (``approved_websites``) in ``~/.swainiti/permissions.json`` (overridable
via ``SWAINITI_PERMISSIONS_FILE``) so Swainiti does not re-prompt once approved.
"""

import json
import os
import sys
import tempfile
import urllib.parse
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from swainiti.rich_compat import Prompt

PERMISSIONS_FILE_ENV = "SWAINITI_PERMISSIONS_FILE"
APPROVED_WEBSITES_ENV = "SWAINITI_APPROVED_WEBSITES"


def get_permissions_file(permissions_file: Optional[str] = None) -> Path:
    """Resolve the path to the persisted permissions JSON file."""
    if permissions_file:
        return Path(permissions_file).expanduser()
    env_override = os.environ.get(PERMISSIONS_FILE_ENV, "").strip()
    if env_override:
        return Path(env_override).expanduser()
    return Path.home() / ".swainiti" / "permissions.json"


def normalize_workspace_path(path: str) -> str:
    """Return a canonical, OS-normalized path suitable for equality checks."""
    canonical = os.path.realpath(os.path.abspath(path))
    return os.path.normcase(canonical)


def _canonical_display_path(path: str) -> str:
    """Return a canonical path preserving original case for storage readability."""
    return os.path.realpath(os.path.abspath(path))


def normalize_website(url_or_host: str) -> str:
    """Extract and normalize a website hostname from a URL or bare host string."""
    raw = (url_or_host or "").strip()
    if not raw:
        return ""
    if "://" in raw:
        parsed = urllib.parse.urlparse(raw)
        host = parsed.hostname or ""
    else:
        parsed = urllib.parse.urlparse(f"https://{raw}")
        host = parsed.hostname or ""
    return host.lower().rstrip(".")


def _load_permissions_payload(target: Path) -> Dict[str, List[str]]:
    """Load the full permissions payload safely, returning empty lists on missing/corrupt data."""
    result: Dict[str, List[str]] = {"granted_paths": [], "approved_websites": []}
    if not target.is_file():
        return result
    try:
        raw: Any = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return result
    if not isinstance(raw, dict):
        return result
    granted = raw.get("granted_paths")
    if isinstance(granted, list):
        result["granted_paths"] = [
            entry for entry in granted if isinstance(entry, str) and entry.strip()
        ]
    websites = raw.get("approved_websites")
    if isinstance(websites, list):
        result["approved_websites"] = [
            normalize_website(entry)
            for entry in websites
            if isinstance(entry, str) and normalize_website(entry)
        ]
    return result


def _write_permissions_payload(payload_data: Dict[str, List[str]], target: Path) -> None:
    """Atomically write the permissions JSON payload to ``target``."""
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(payload_data, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=".permissions-",
        suffix=".tmp",
        dir=str(target.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def load_granted_paths(permissions_file: Optional[str] = None) -> List[str]:
    """Load the list of granted workspace paths from disk."""
    target = get_permissions_file(permissions_file)
    return _load_permissions_payload(target)["granted_paths"]


def has_workspace_permission(path: str, permissions_file: Optional[str] = None) -> bool:
    """Return True if permission has already been granted for ``path``."""
    needle = normalize_workspace_path(path)
    for entry in load_granted_paths(permissions_file=permissions_file):
        if normalize_workspace_path(entry) == needle:
            return True
    return False


def grant_workspace_permission(path: str, permissions_file: Optional[str] = None) -> Path:
    """Persist permission for ``path`` (idempotent) and return the permissions file path."""
    target = get_permissions_file(permissions_file)
    data = _load_permissions_payload(target)
    needle = normalize_workspace_path(path)
    if any(normalize_workspace_path(entry) == needle for entry in data["granted_paths"]):
        return target
    data["granted_paths"].append(_canonical_display_path(path))
    _write_permissions_payload(data, target)
    return target


def revoke_workspace_permission(path: str, permissions_file: Optional[str] = None) -> bool:
    """Remove persisted permission for ``path``. Returns True if an entry was removed."""
    target = get_permissions_file(permissions_file)
    data = _load_permissions_payload(target)
    needle = normalize_workspace_path(path)
    filtered = [
        entry for entry in data["granted_paths"] if normalize_workspace_path(entry) != needle
    ]
    if len(filtered) == len(data["granted_paths"]):
        return False
    data["granted_paths"] = filtered
    _write_permissions_payload(data, target)
    return True


def load_approved_websites(permissions_file: Optional[str] = None) -> List[str]:
    """Load the list of approved website domains from disk (plus ``SWAINITI_APPROVED_WEBSITES``)."""
    target = get_permissions_file(permissions_file)
    stored = _load_permissions_payload(target)["approved_websites"]
    seen = set(stored)
    merged = list(stored)
    env_sites = os.environ.get(APPROVED_WEBSITES_ENV, "").strip()
    if env_sites:
        for item in env_sites.split(","):
            norm = normalize_website(item)
            if norm and norm not in seen:
                seen.add(norm)
                merged.append(norm)
    return merged


def has_website_permission(url_or_host: str, permissions_file: Optional[str] = None) -> bool:
    """Return True if ``url_or_host`` is already in the approved website list."""
    host = normalize_website(url_or_host)
    if not host:
        return False
    return host in load_approved_websites(permissions_file=permissions_file)


def approve_website(url_or_host: str, permissions_file: Optional[str] = None) -> Path:
    """Persist ``url_or_host`` into the approved website list (idempotent)."""
    target = get_permissions_file(permissions_file)
    host = normalize_website(url_or_host)
    if not host:
        raise ValueError(f"Invalid website URL or hostname: {url_or_host!r}")
    data = _load_permissions_payload(target)
    if host in data["approved_websites"]:
        return target
    data["approved_websites"].append(host)
    _write_permissions_payload(data, target)
    return target


def revoke_website_permission(url_or_host: str, permissions_file: Optional[str] = None) -> bool:
    """Remove a website from the approved website list. Returns True if removed."""
    target = get_permissions_file(permissions_file)
    host = normalize_website(url_or_host)
    if not host:
        return False
    data = _load_permissions_payload(target)
    filtered = [site for site in data["approved_websites"] if site != host]
    if len(filtered) == len(data["approved_websites"]):
        return False
    data["approved_websites"] = filtered
    _write_permissions_payload(data, target)
    return True


def ensure_website_permission(
    url: str,
    *,
    permissions_file: Optional[str] = None,
    prompt_fn: Optional[Callable[[str], str]] = None,
    interactive: Optional[bool] = None,
) -> bool:
    """Check or prompt for permission to access a web URL, persisting approval on consent.

    - If the website's domain is already in the approved website list, returns ``True``
      immediately without prompting.
    - Otherwise prompts when interactive (or when ``prompt_fn`` is supplied). On ``y``,
      persists the website to the approved website list and returns ``True``.
    - In non-interactive contexts (e.g., automated runs or CI without a TTY)
      where the website is not yet approved, safely returns ``False`` without reading stdin.
    """
    host = normalize_website(url)
    if not host:
        return False
    if has_website_permission(host, permissions_file=permissions_file):
        return True

    can_prompt = prompt_fn is not None or (
        interactive
        if interactive is not None
        else bool(getattr(sys.stdin, "isatty", lambda: False)())
    )
    if not can_prompt:
        return False

    question = (
        f"[bold yellow]Do you grant Swainiti permission to access website '{host}' "
        f"({url})? (y/n)[/bold yellow]"
    )
    try:
        if prompt_fn is not None:
            answer = str(prompt_fn(question)).strip().lower()
        else:
            answer = Prompt.ask(question, choices=["y", "n"], default="y").strip().lower()
    except (KeyboardInterrupt, EOFError):
        return False

    if answer not in ("y", "yes"):
        return False

    try:
        approve_website(host, permissions_file=permissions_file)
    except OSError:
        pass
    return True
