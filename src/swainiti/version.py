"""Package version resolution for Swainiti (swainiti)."""

from __future__ import annotations

import importlib.metadata
import tomllib
from pathlib import Path
from typing import Optional

PACKAGE_NAME = "swainiti"
FALLBACK_VERSION = "1.0.0a0"


def _read_version_from_pyproject(
    pyproject_path: Optional[Path] = None,
    package_name: str = PACKAGE_NAME,
) -> Optional[str]:
    """Read ``[project].version`` from a local ``pyproject.toml`` when running from source."""
    candidate = pyproject_path or (Path(__file__).resolve().parents[2] / "pyproject.toml")
    if not candidate.is_file():
        return None
    try:
        with candidate.open("rb") as fh:
            data = tomllib.load(fh)
    except (OSError, tomllib.TOMLDecodeError):
        return None

    project = data.get("project")
    if not isinstance(project, dict):
        return None

    declared_name = project.get("name")
    if isinstance(declared_name, str) and declared_name != package_name:
        return None

    version = project.get("version")
    if isinstance(version, str) and version.strip():
        return version.strip()
    return None


def get_swainiti_version(package_name: str = PACKAGE_NAME) -> str:
    """Return the installed ``swainiti`` version via ``importlib.metadata``.

    Falls back to reading ``pyproject.toml`` when executing directly from an uninstalled
    source tree, and finally to ``FALLBACK_VERSION``.
    """
    try:
        installed = importlib.metadata.version(package_name)
        if installed and installed.strip():
            return installed.strip()
    except importlib.metadata.PackageNotFoundError:
        pass

    from_pyproject = _read_version_from_pyproject(package_name=package_name)
    if from_pyproject:
        return from_pyproject

    return FALLBACK_VERSION


def format_version_string(package_name: str = PACKAGE_NAME) -> str:
    """Return the CLI version banner formatted as ``swainiti <version>``."""
    return f"{package_name} {get_swainiti_version(package_name)}"
