"""Stack-agnostic local host toolchain probing and build-manifest extraction.

Gives ResearcherAgent (and diagnostic stages) ground-truth visibility into:
1. The actual host toolchain versions executing builds/tests (e.g., ``gradle``,
   ``java``, ``mvn``, ``python``, ``uv``, ``go``, ``node``, ``npm``, ``cargo``).
2. Active build/dependency manifests from staging or workspace files across
   ecosystems (Gradle, Maven, Python, Node/TS, Go, Rust, PHP) and their
   declared plugins/dependencies for live authoritative registry checks.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from swainiti.command_executor import run_command, uses_external_executor, which_tool

_TOOLCHAIN_CACHE: Dict[str, str] = {}

_MANIFEST_BASENAMES = frozenset(
    {
        "build.gradle",
        "build.gradle.kts",
        "settings.gradle",
        "settings.gradle.kts",
        "gradle-wrapper.properties",
        "pom.xml",
        "pyproject.toml",
        "requirements.txt",
        "go.mod",
        "package.json",
        "cargo.toml",
        "composer.json",
    }
)

_MANIFEST_PRIORITY = {
    "build.gradle.kts": 0,
    "build.gradle": 0,
    "pom.xml": 0,
    "pyproject.toml": 0,
    "go.mod": 0,
    "package.json": 0,
    "cargo.toml": 0,
    "composer.json": 0,
    "requirements.txt": 1,
    "settings.gradle.kts": 2,
    "settings.gradle": 2,
    "gradle-wrapper.properties": 3,
}

# Ecosystem keyword/filename hints -> list of (label, executable, args, stderr_ok)
_ECOSYSTEM_PROBES: Tuple[
    Tuple[Tuple[str, ...], Tuple[Tuple[str, str, Tuple[str, ...], bool], ...]], ...
] = (
    (
        ("java", "kotlin", "gradle", "maven", "mvn", "spring", "pom.xml", ".java", ".kt"),
        (
            ("java", "java", ("-version",), True),
            ("gradle", "gradle", ("--version",), False),
            ("mvn", "mvn", ("--version",), False),
        ),
    ),
    (
        (
            "python",
            "fastapi",
            "django",
            "flask",
            "pytest",
            "pyproject.toml",
            "requirements.txt",
            ".py",
        ),
        (
            ("python", sys.executable, ("--version",), True),
            ("uv", "uv", ("--version",), False),
        ),
    ),
    (
        ("go", "golang", "go.mod", ".go"),
        (("go", "go", ("version",), False),),
    ),
    (
        (
            "node",
            "npm",
            "pnpm",
            "yarn",
            "typescript",
            "javascript",
            "next",
            "react",
            "package.json",
            ".ts",
            ".js",
        ),
        (
            ("node", "node", ("--version",), False),
            ("npm", "npm", ("--version",), False),
            ("pnpm", "pnpm", ("--version",), False),
        ),
    ),
    (
        ("rust", "cargo", "cargo.toml", ".rs"),
        (
            ("rustc", "rustc", ("--version",), False),
            ("cargo", "cargo", ("--version",), False),
        ),
    ),
)

_GRADLE_PLUGIN_RE = re.compile(
    r"""id\s*\(?\s*["']([A-Za-z0-9_.-]+)["']\s*\)?\s+version\s*\(?\s*["']([^"']+)["']\s*\)?"""
)
_GRADLE_COORD_RE = re.compile(r"""["']([A-Za-z0-9_.-]+:[A-Za-z0-9_.-]+):([0-9][^"'\s]*)["']""")
_POM_BLOCK_RE = re.compile(
    r"<(parent|plugin|dependency)>\s*(.*?)\s*</\1>",
    flags=re.DOTALL,
)
_POM_TAG_RE = {
    tag: re.compile(rf"<{tag}>\s*([^<\s]+)\s*</{tag}>")
    for tag in ("groupId", "artifactId", "version")
}
_PY_DEP_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?\s*([<>=!~].*)?$")
_GO_REQ_RE = re.compile(
    r"^\s*(?:require\s+)?([A-Za-z0-9._-]+/[A-Za-z0-9._/-]+)\s+v([0-9][^\s]*)", re.MULTILINE
)


def clear_toolchain_cache() -> None:
    """Clear the in-process toolchain probe cache (primarily for tests)."""
    _TOOLCHAIN_CACHE.clear()


def _find_binary(executable: str) -> Optional[str]:
    if uses_external_executor():
        return which_tool(executable)
    if os.path.isabs(executable) and os.path.isfile(executable):
        return executable
    found = shutil.which(executable)
    if found:
        return found
    if executable == "uv":
        uv_name = "uv.exe" if os.name == "nt" else "uv"
        home = Path.home()
        for candidate in (home / ".local" / "bin" / uv_name, home / ".cargo" / "bin" / uv_name):
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
    return None


def _extract_version_line(label: str, stdout: str, stderr: str) -> str:
    combined = f"{stdout}\n{stderr}"
    lines = [ln.strip() for ln in combined.splitlines() if ln.strip()]
    if not lines:
        return ""
    if label == "gradle":
        for ln in lines:
            if ln.lower().startswith("gradle "):
                return ln
    for ln in lines:
        if any(ch.isdigit() for ch in ln) and not ln.startswith("---"):
            return ln[:120]
    return lines[0][:120]


def _run_version_probe(label: str, executable: str, args: Tuple[str, ...]) -> str:
    if label in _TOOLCHAIN_CACHE:
        return _TOOLCHAIN_CACHE[label]
    resolved = _find_binary(executable)
    if not resolved:
        _TOOLCHAIN_CACHE[label] = ""
        return ""
    try:
        if uses_external_executor():
            _rc, stdout, stderr, _to = run_command(
                [executable, *args],
                cwd=Path.cwd(),
                timeout_seconds=3.0,
            )
            ver = _extract_version_line(label, stdout or "", stderr or "")
        else:
            proc = subprocess.run(
                [resolved, *args],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=3.0,
                check=False,
            )
            ver = _extract_version_line(label, proc.stdout or "", proc.stderr or "")
    except Exception:
        ver = ""
    _TOOLCHAIN_CACHE[label] = ver
    return ver


def probe_local_toolchain(
    hints: Sequence[str] = (),
    *,
    include_all: bool = False,
) -> Dict[str, str]:
    """Probe installed host toolchain versions relevant to ``hints`` (cached per process)."""
    blob = " ".join(str(h) for h in hints if h).lower()
    results: Dict[str, str] = {}
    for keywords, probes in _ECOSYSTEM_PROBES:
        if not include_all and not any(kw in blob for kw in keywords):
            continue
        for label, exe, args, _ in probes:
            if label in results:
                continue
            ver = _run_version_probe(label, exe, args)
            if ver:
                results[label] = ver
    return results


def format_local_toolchain_block(versions: Dict[str, str]) -> str:
    """Format detected local host toolchain versions for prompt injection."""
    if not versions:
        return ""
    lines = [f"- {tool}: {ver}" for tool, ver in sorted(versions.items()) if ver]
    if not lines:
        return ""
    return (
        "Local Host Toolchain (actual binaries installed & used by QA on this machine):\n"
        + "\n".join(lines)
    )


def extract_manifest_files(
    files_map: Dict[str, str],
    *,
    max_chars: int = 3500,
) -> Dict[str, str]:
    """Select build and dependency manifest files from ``files_map`` within ``max_chars``."""
    candidates: List[Tuple[int, str, str]] = []
    for rel_path, content in (files_map or {}).items():
        if not isinstance(content, str) or not content.strip():
            continue
        norm = rel_path.replace("\\", "/").strip()
        base = os.path.basename(norm).lower()
        if base in _MANIFEST_BASENAMES:
            prio = _MANIFEST_PRIORITY.get(base, 5)
            candidates.append((prio, norm, content))

    candidates.sort(key=lambda item: (item[0], item[1]))
    selected: Dict[str, str] = {}
    used = 0
    for _, norm, content in candidates:
        remaining = max_chars - used
        if remaining <= 120:
            break
        snippet = content.strip()
        if len(snippet) > remaining:
            snippet = snippet[: remaining - 20].rstrip() + "\n... [truncated]"
        selected[norm] = snippet
        used += len(snippet)
    return selected


def format_manifests_block(manifests: Dict[str, str]) -> str:
    """Format active build/dependency manifests for Researcher prompt injection."""
    if not manifests:
        return ""
    parts: List[str] = ["Active Build/Dependency Manifests (staged or workspace):"]
    for path, content in manifests.items():
        parts.append(f"--- {path} ---\n{content}")
    return "\n\n".join(parts)


def _extract_gradle_artifacts(content: str) -> List[Dict[str, str]]:
    found: List[Dict[str, str]] = []
    for plugin_id, version in _GRADLE_PLUGIN_RE.findall(content):
        if "$" not in version:
            found.append(
                {
                    "ecosystem": "gradle_plugin",
                    "name": plugin_id.strip(),
                    "version": version.strip(),
                }
            )
    for coord, version in _GRADLE_COORD_RE.findall(content):
        if "$" not in version:
            found.append(
                {
                    "ecosystem": "maven",
                    "name": coord.strip(),
                    "version": version.strip(),
                }
            )
    return found


def _extract_pom_artifacts(content: str) -> List[Dict[str, str]]:
    found: List[Dict[str, str]] = []
    for _kind, block in _POM_BLOCK_RE.findall(content):
        g_m = _POM_TAG_RE["groupId"].search(block)
        a_m = _POM_TAG_RE["artifactId"].search(block)
        v_m = _POM_TAG_RE["version"].search(block)
        if g_m and a_m and v_m and "${" not in v_m.group(1):
            found.append(
                {
                    "ecosystem": "maven",
                    "name": f"{g_m.group(1)}:{a_m.group(1)}",
                    "version": v_m.group(1).strip(),
                }
            )
    return found


def _extract_python_artifacts(base: str, content: str) -> List[Dict[str, str]]:
    specs: List[str] = []
    if base == "pyproject.toml":
        try:
            data = tomllib.loads(content)
            proj = data.get("project")
            if isinstance(proj, dict) and isinstance(proj.get("dependencies"), list):
                specs.extend(str(s) for s in proj["dependencies"] if isinstance(s, str))
        except Exception:
            return []
    else:
        for line in content.splitlines():
            clean = line.split("#", 1)[0].strip()
            if clean and not clean.startswith("-"):
                specs.append(clean)

    found: List[Dict[str, str]] = []
    for spec in specs:
        m = _PY_DEP_RE.match(spec)
        if not m:
            continue
        pkg = m.group(1).strip()
        ver_raw = (m.group(2) or "").strip()
        v_m = re.search(r"(\d+(?:\.\d+)*)", ver_raw)
        found.append(
            {
                "ecosystem": "pypi",
                "name": pkg,
                "version": v_m.group(1) if v_m else "",
            }
        )
    return found


def _extract_node_artifacts(content: str) -> List[Dict[str, str]]:
    import json

    try:
        data: Any = json.loads(content)
    except Exception:
        return []
    if not isinstance(data, dict):
        return []
    found: List[Dict[str, str]] = []
    for section in ("dependencies", "devDependencies"):
        deps = data.get(section)
        if not isinstance(deps, dict):
            continue
        for pkg, raw_ver in deps.items():
            if not isinstance(pkg, str) or not isinstance(raw_ver, str):
                continue
            v_m = re.search(r"(\d+(?:\.\d+)*)", raw_ver)
            found.append(
                {
                    "ecosystem": "npm",
                    "name": pkg.strip(),
                    "version": v_m.group(1) if v_m else "",
                }
            )
    return found


def _extract_rust_artifacts(content: str) -> List[Dict[str, str]]:
    try:
        data = tomllib.loads(content)
    except Exception:
        return []
    deps = data.get("dependencies")
    if not isinstance(deps, dict):
        return []
    found: List[Dict[str, str]] = []
    for name, val in deps.items():
        raw_ver = (
            val
            if isinstance(val, str)
            else (val.get("version", "") if isinstance(val, dict) else "")
        )
        v_m = re.search(r"(\d+(?:\.\d+)*)", str(raw_ver))
        found.append(
            {
                "ecosystem": "crates",
                "name": str(name).strip(),
                "version": v_m.group(1) if v_m else "",
            }
        )
    return found


def extract_declared_artifacts(manifests: Dict[str, str]) -> List[Dict[str, str]]:
    """Extract declared plugins/dependencies across supported build manifests (deduped)."""
    raw: List[Dict[str, str]] = []
    for path, content in (manifests or {}).items():
        base = os.path.basename(path.replace("\\", "/")).lower()
        if base in ("build.gradle", "build.gradle.kts"):
            raw.extend(_extract_gradle_artifacts(content))
        elif base == "pom.xml":
            raw.extend(_extract_pom_artifacts(content))
        elif base in ("pyproject.toml", "requirements.txt"):
            raw.extend(_extract_python_artifacts(base, content))
        elif base == "package.json":
            raw.extend(_extract_node_artifacts(content))
        elif base == "go.mod":
            for mod, ver in _GO_REQ_RE.findall(content):
                raw.append({"ecosystem": "go_proxy", "name": mod.strip(), "version": ver.strip()})
        elif base == "cargo.toml":
            raw.extend(_extract_rust_artifacts(content))

    deduped: List[Dict[str, str]] = []
    seen: set[Tuple[str, str]] = set()
    for item in raw:
        key = (item["ecosystem"], item["name"].lower())
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped
