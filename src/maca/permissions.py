"""Persistent workspace permission tracking for MACA.

Stores canonical directory paths that the user has approved for MACA file access
in ``~/.maca/permissions.json`` (overridable via ``MACA_PERMISSIONS_FILE``) so
MACA does not re-prompt on subsequent invocations in the same directory.
"""

import json
import os
import tempfile
from pathlib import Path
from typing import List, Optional

PERMISSIONS_FILE_ENV = "MACA_PERMISSIONS_FILE"


def get_permissions_file(permissions_file: Optional[str] = None) -> Path:
    """Resolve the path to the persisted permissions JSON file."""
    if permissions_file:
        return Path(permissions_file).expanduser()
    env_override = os.environ.get(PERMISSIONS_FILE_ENV, "").strip()
    if env_override:
        return Path(env_override).expanduser()
    return Path.home() / ".maca" / "permissions.json"


def normalize_workspace_path(path: str) -> str:
    """Return a canonical, OS-normalized path suitable for equality checks."""
    canonical = os.path.realpath(os.path.abspath(path))
    return os.path.normcase(canonical)


def _canonical_display_path(path: str) -> str:
    """Return a canonical path preserving original case for storage readability."""
    return os.path.realpath(os.path.abspath(path))


def load_granted_paths(permissions_file: Optional[str] = None) -> List[str]:
    """Load the list of granted workspace paths from disk.

    Returns an empty list if the file does not exist or cannot be parsed.
    """
    target = get_permissions_file(permissions_file)
    if not target.is_file():
        return []
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(raw, dict):
        return []
    granted = raw.get("granted_paths")
    if not isinstance(granted, list):
        return []
    return [entry for entry in granted if isinstance(entry, str) and entry.strip()]


def _write_granted_paths(paths: List[str], target: Path) -> None:
    """Atomically write the granted paths JSON payload to ``target``."""
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"granted_paths": paths}, indent=2) + "\n"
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
    existing = load_granted_paths(permissions_file=str(target))
    needle = normalize_workspace_path(path)
    if any(normalize_workspace_path(entry) == needle for entry in existing):
        return target
    updated = list(existing) + [_canonical_display_path(path)]
    _write_granted_paths(updated, target)
    return target


def revoke_workspace_permission(path: str, permissions_file: Optional[str] = None) -> bool:
    """Remove persisted permission for ``path``. Returns True if an entry was removed."""
    target = get_permissions_file(permissions_file)
    existing = load_granted_paths(permissions_file=str(target))
    needle = normalize_workspace_path(path)
    filtered = [entry for entry in existing if normalize_workspace_path(entry) != needle]
    if len(filtered) == len(existing):
        return False
    _write_granted_paths(filtered, target)
    return True
