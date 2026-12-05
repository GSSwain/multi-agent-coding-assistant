"""Deterministic, sandboxed brownfield repository tech-stack discovery.

Inspects workspace manifests, lockfiles, wrapper configs, and bounded source
files strictly inside ``repo_path`` / ``allowed_directory`` without executing
any repository code. Produces the unified ``TaskContext.tech_context`` schema
with ``is_greenfield = False`` and strict preservation of detected/pinned
versions.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import tomllib
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from maca import maca_config as config
from maca.knowledge_store import normalize_tech_key

REPO_TECH_FILENAME = "repo-tech.md"
_REPO_TECH_JSON_MARKER = "<!-- maca-repo-tech-json"
_REPO_TECH_JSON_END = "-->"

_MAX_MANIFEST_BYTES = 64 * 1024
_MAX_LOCKFILE_BYTES = 512 * 1024
_MAX_SCAN_DEPTH = 2
_MAX_FALLBACK_FILES = 200

_IGNORED_DIRS: Set[str] = {
    ".git",
    ".hg",
    ".svn",
    ".maca",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "__pycache__",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
    "target",
    "build",
    "dist",
    "out",
    ".gradle",
    ".idea",
    ".vscode",
}

_PYTHON_FRAMEWORKS: Tuple[Tuple[str, str, str], ...] = (
    ("fastapi", "FastAPI", "fastapi"),
    ("django", "Django", "django"),
    ("flask", "Flask", "flask"),
    ("litestar", "Litestar", "litestar"),
    ("tornado", "Tornado", "tornado"),
)

_PYTHON_TEST_TOOLS: Tuple[Tuple[str, str], ...] = (
    ("pytest", "pytest"),
    ("unittest", "unittest"),
    ("nose", "nose"),
)

_PYTHON_LINTERS: Tuple[Tuple[str, str], ...] = (
    ("ruff", "ruff"),
    ("mypy", "mypy"),
    ("bandit", "bandit"),
    ("flake8", "flake8"),
    ("black", "black"),
    ("pylint", "pylint"),
    ("pyright", "pyright"),
)

_JS_FRAMEWORKS: Tuple[Tuple[str, str, str], ...] = (
    ("next", "Next.js", "next.js"),
    ("react", "React", "react"),
    ("nuxt", "Nuxt", "nuxt"),
    ("vue", "Vue", "vue"),
    ("@angular/core", "Angular", "angular"),
    ("@sveltejs/kit", "SvelteKit", "sveltekit"),
    ("svelte", "Svelte", "svelte"),
    ("astro", "Astro", "astro"),
    ("@nestjs/core", "NestJS", "nestjs"),
    ("fastify", "Fastify", "fastify"),
    ("express", "Express", "express"),
    ("hono", "Hono", "hono"),
)

_JS_TEST_TOOLS: Tuple[Tuple[str, str], ...] = (
    ("vitest", "Vitest"),
    ("jest", "Jest"),
    ("@playwright/test", "Playwright"),
    ("playwright", "Playwright"),
    ("cypress", "Cypress"),
    ("mocha", "Mocha"),
)

_JS_LINTERS: Tuple[Tuple[str, str], ...] = (
    ("eslint", "eslint"),
    ("prettier", "prettier"),
    ("biome", "biome"),
    ("@biomejs/biome", "biome"),
    ("typescript", "tsc"),
)

_GO_FRAMEWORKS: Tuple[Tuple[str, str, str], ...] = (
    ("github.com/gin-gonic/gin", "Gin", "gin"),
    ("github.com/labstack/echo", "Echo", "echo"),
    ("github.com/gofiber/fiber", "Fiber", "fiber"),
    ("github.com/go-chi/chi", "Chi", "chi"),
)

_RUST_FRAMEWORKS: Tuple[Tuple[str, str, str], ...] = (
    ("axum", "Axum", "axum"),
    ("actix-web", "Actix Web", "actix-web"),
    ("rocket", "Rocket", "rocket"),
)

_EXT_TO_LANGUAGE: Dict[str, str] = {
    ".py": "Python",
    ".ts": "TypeScript",
    ".tsx": "TypeScript",
    ".js": "JavaScript",
    ".jsx": "JavaScript",
    ".mjs": "JavaScript",
    ".cjs": "JavaScript",
    ".java": "Java",
    ".kt": "Kotlin",
    ".kts": "Kotlin",
    ".scala": "Scala",
    ".go": "Go",
    ".rs": "Rust",
    ".cs": "C#",
    ".rb": "Ruby",
    ".php": "PHP",
    ".ex": "Elixir",
    ".exs": "Elixir",
    ".dart": "Dart",
    ".swift": "Swift",
}


def _resolve_scan_root(repo_path: str, allowed_directory: Optional[str] = None) -> Optional[Path]:
    """Return the realpath scan boundary confined inside both ``repo_path`` and ``allowed_directory``."""
    repo_root = Path(os.path.realpath(os.path.abspath(repo_path)))
    if not repo_root.is_dir():
        return None
    if not allowed_directory or allowed_directory.strip() in ("", "."):
        return repo_root

    raw_allowed = allowed_directory.strip()
    candidate = (
        Path(raw_allowed) if os.path.isabs(raw_allowed) else (repo_root / raw_allowed)
    ).resolve()
    try:
        if os.path.commonpath([str(repo_root), str(candidate)]) != str(repo_root):
            return None
    except ValueError:
        return None
    if not candidate.is_dir():
        return None
    return candidate


def _is_contained(scan_root: Path, candidate: Path) -> bool:
    try:
        real_candidate = candidate.resolve()
        return os.path.commonpath([str(scan_root), str(real_candidate)]) == str(scan_root)
    except (OSError, ValueError):
        return False


def _safe_read_file(
    scan_root: Path, rel_path: str, max_bytes: int = _MAX_MANIFEST_BYTES
) -> Optional[str]:
    """Read up to ``max_bytes`` of a file strictly contained within ``scan_root``."""
    candidate = scan_root / rel_path
    if not _is_contained(scan_root, candidate):
        return None
    real_candidate = candidate.resolve()
    if not real_candidate.is_file():
        return None
    try:
        with open(real_candidate, "rb") as handle:
            raw = handle.read(max_bytes)
        return raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    except OSError:
        return None


def _safe_exists(scan_root: Path, rel_path: str, *, is_dir: bool = False) -> bool:
    candidate = scan_root / rel_path
    if not _is_contained(scan_root, candidate):
        return False
    real_candidate = candidate.resolve()
    return real_candidate.is_dir() if is_dir else real_candidate.is_file()


def _extract_concrete_version(raw: str) -> str:
    """Extract a concrete numeric version token from a constraint or range string."""
    text = (raw or "").strip()
    if not text:
        return ""
    match = re.search(r"(\d+(?:\.\d+){0,3}(?:[-+][A-Za-z0-9.\-]+)?)", text)
    return match.group(1) if match else text


def _append_unique(items: List[str], value: str) -> None:
    clean = (value or "").strip()
    if clean and clean not in items:
        items.append(clean)


def _record_version(
    versions: Dict[str, Dict[str, str]],
    tech_key: str,
    *,
    version: str = "",
    declared: str = "",
    source: str = "",
    pinned: bool = False,
) -> None:
    """Record detected/pinned version metadata without silently discarding pinned lockfile data."""
    norm = normalize_tech_key(tech_key)
    if not norm:
        return
    clean_ver = (
        _extract_concrete_version(version) if version else _extract_concrete_version(declared)
    )
    clean_decl = (declared or version or "").strip()
    if not clean_ver and not clean_decl:
        return

    existing = dict(versions.get(norm, {}))
    already_pinned = existing.get("pinned") == "true"

    if pinned or not already_pinned:
        if clean_ver:
            existing["version"] = clean_ver
        if source:
            existing["source"] = source
        if pinned:
            existing["pinned"] = "true"
    if clean_decl and not existing.get("declared"):
        existing["declared"] = clean_decl
    if not existing.get("source") and source:
        existing["source"] = source

    versions[norm] = existing


def _parse_toml_lockfile_versions(text: str, wanted_packages: Set[str]) -> Dict[str, str]:
    """Extract pinned ``name -> version`` pairs from TOML lockfiles (uv.lock, poetry.lock, Cargo.lock)."""
    if not text or not wanted_packages:
        return {}
    wanted_lower = {p.lower() for p in wanted_packages}
    found: Dict[str, str] = {}
    for match in re.finditer(
        r'\[\[package\]\][^\[]*?name\s*=\s*"([^"]+)"[^\[]*?version\s*=\s*"([^"]+)"',
        text,
        re.DOTALL,
    ):
        name = match.group(1).strip().lower()
        if name in wanted_lower and name not in found:
            found[name] = match.group(2).strip()
    return found


def _parse_package_lock_versions(text: str, wanted_packages: Set[str]) -> Dict[str, str]:
    """Extract pinned versions from ``package-lock.json`` (supports v1/v2/v3 and truncated reads)."""
    if not text or not wanted_packages:
        return {}
    found: Dict[str, str] = {}
    try:
        data = json.loads(text)
    except ValueError:
        data = None

    if isinstance(data, dict):
        packages = data.get("packages")
        if isinstance(packages, dict):
            for pkg in wanted_packages:
                entry = packages.get(f"node_modules/{pkg}")
                if isinstance(entry, dict) and entry.get("version"):
                    found[pkg] = str(entry["version"]).strip()
        deps = data.get("dependencies")
        if isinstance(deps, dict):
            for pkg in wanted_packages:
                if pkg in found:
                    continue
                entry = deps.get(pkg)
                if isinstance(entry, dict) and entry.get("version"):
                    found[pkg] = str(entry["version"]).strip()
        return found

    # Truncated JSON fallback via bounded regex
    for pkg in wanted_packages:
        pat = re.compile(
            r'"(?:node_modules/)?'
            + re.escape(pkg)
            + r'"\s*:\s*\{[^{}]{0,400}?"version"\s*:\s*"([^"]+)"',
            re.DOTALL,
        )
        m = pat.search(text)
        if m:
            found[pkg] = m.group(1).strip()
    return found


def _parse_pnpm_lock_versions(text: str, wanted_packages: Set[str]) -> Dict[str, str]:
    """Extract pinned versions from ``pnpm-lock.yaml``."""
    if not text or not wanted_packages:
        return {}
    found: Dict[str, str] = {}
    for pkg in wanted_packages:
        m = re.search(
            r"(?:^|[\s/'\"])" + re.escape(pkg) + r"@(\d+(?:\.\d+){1,3}(?:-[A-Za-z0-9.\-]+)?)",
            text,
        )
        if m:
            found[pkg] = m.group(1).strip()
            continue
        m2 = re.search(
            r"(?:^|\n)\s+['\"]?"
            + re.escape(pkg)
            + r"['\"]?:\s*\n(?:\s+specifier:[^\n]*\n)?\s+version:\s*['\"]?(\d+(?:\.\d+){1,3}[^\s'\"(]*)",
            text,
        )
        if m2:
            found[pkg] = m2.group(1).strip()
    return found


def _parse_yarn_lock_versions(text: str, wanted_packages: Set[str]) -> Dict[str, str]:
    """Extract pinned versions from ``yarn.lock`` (v1 classic & berry)."""
    if not text or not wanted_packages:
        return {}
    found: Dict[str, str] = {}
    for pkg in wanted_packages:
        m = re.search(
            r'(?:^|\n)"?' + re.escape(pkg) + r'@[^"\n:]+"?[^\n]*:\n\s+version[:\s]+"?([^"\s\n]+)"?',
            text,
        )
        if m:
            found[pkg] = m.group(1).strip()
    return found


def _parse_pep508_requirements(lines: Iterable[str]) -> Dict[str, str]:
    """Parse PEP 508 dependency strings into ``normalized_pkg -> version_spec``."""
    deps: Dict[str, str] = {}
    for raw in lines:
        line = str(raw or "").strip()
        if not line or line.startswith(("#", "-r", "--", "-e")):
            continue
        line = line.split(";", 1)[0].strip()
        m = re.match(r"^([A-Za-z0-9_.\-]+)(?:\[[^\]]+\])?\s*(.*)$", line)
        if not m:
            continue
        name = m.group(1).strip().lower().replace("_", "-")
        spec = m.group(2).strip().strip(",").strip()
        if name and name not in deps:
            deps[name] = spec
    return deps


def _discover_python(scan_root: Path, state: Dict[str, Any]) -> None:
    pyproject_text = _safe_read_file(scan_root, "pyproject.toml")
    req_txt = _safe_read_file(scan_root, "requirements.txt")
    req_dev_txt = _safe_read_file(scan_root, "requirements-dev.txt")
    pipfile_text = _safe_read_file(scan_root, "Pipfile")
    py_ver_file = _safe_read_file(scan_root, ".python-version", max_bytes=256)

    if not any((pyproject_text, req_txt, req_dev_txt, pipfile_text, py_ver_file)):
        return

    _append_unique(state["languages"], "Python")
    declared_deps: Dict[str, str] = {}

    if py_ver_file:
        _append_unique(state["source_manifests"], ".python-version")
        first_line = py_ver_file.strip().splitlines()[0].strip() if py_ver_file.strip() else ""
        if first_line:
            _record_version(
                state["versions"],
                "python",
                version=first_line,
                declared=first_line,
                source=".python-version",
            )

    if pyproject_text:
        _append_unique(state["source_manifests"], "pyproject.toml")
        parsed: Optional[Dict[str, Any]] = None
        try:
            parsed = tomllib.loads(pyproject_text)
        except Exception:
            parsed = None

        if isinstance(parsed, dict):
            project = parsed.get("project")
            top_req_py = str(parsed.get("requires-python") or "").strip()
            if top_req_py:
                _record_version(
                    state["versions"],
                    "python",
                    declared=top_req_py,
                    source="pyproject.toml",
                )
            if isinstance(project, dict):
                req_py = str(project.get("requires-python") or "").strip()
                if req_py:
                    _record_version(
                        state["versions"],
                        "python",
                        declared=req_py,
                        source="pyproject.toml",
                    )
                if isinstance(project.get("dependencies"), list):
                    declared_deps.update(_parse_pep508_requirements(project["dependencies"]))
                opt_deps = project.get("optional-dependencies")
                if isinstance(opt_deps, dict):
                    for group_deps in opt_deps.values():
                        if isinstance(group_deps, list):
                            declared_deps.update(_parse_pep508_requirements(group_deps))
            dep_groups = parsed.get("dependency-groups")
            if isinstance(dep_groups, dict):
                for group_deps in dep_groups.values():
                    if isinstance(group_deps, list):
                        declared_deps.update(
                            _parse_pep508_requirements(
                                [d for d in group_deps if isinstance(d, str)]
                            )
                        )
            build_sys = parsed.get("build-system")
            if isinstance(build_sys, dict):
                backend = str(build_sys.get("build-backend") or "").lower()
                if "hatch" in backend:
                    _append_unique(state["build_tools"], "Hatch")
                elif "poetry" in backend:
                    _append_unique(state["build_tools"], "Poetry")
                elif "setuptools" in backend:
                    _append_unique(state["build_tools"], "setuptools")
                elif "flit" in backend:
                    _append_unique(state["build_tools"], "Flit")
                elif "pdm" in backend:
                    _append_unique(state["build_tools"], "PDM")

            tool_sec = parsed.get("tool")
            if isinstance(tool_sec, dict):
                if "poetry" in tool_sec:
                    _append_unique(state["package_managers"], "poetry")
                    _append_unique(state["build_tools"], "Poetry")
                    poetry_deps = (
                        tool_sec["poetry"].get("dependencies")
                        if isinstance(tool_sec["poetry"], dict)
                        else None
                    )
                    if isinstance(poetry_deps, dict):
                        for pk, pv in poetry_deps.items():
                            pk_l = str(pk).lower().replace("_", "-")
                            ver_str = (
                                str(pv.get("version", ""))
                                if isinstance(pv, dict)
                                else str(pv or "")
                            )
                            if pk_l == "python" and ver_str:
                                _record_version(
                                    state["versions"],
                                    "python",
                                    declared=ver_str,
                                    source="pyproject.toml",
                                )
                            elif pk_l != "python":
                                declared_deps.setdefault(pk_l, ver_str)
                for tool_key, linter_name in _PYTHON_LINTERS:
                    if tool_key in tool_sec:
                        _append_unique(state["linters"], linter_name)
                if "pytest" in tool_sec:
                    _append_unique(state["test_frameworks"], "pytest")
                if "uv" in tool_sec:
                    _append_unique(state["package_managers"], "uv")
        else:
            py_match = re.search(r'requires-python\s*=\s*["\']([^"\']+)["\']', pyproject_text)
            if py_match:
                _record_version(
                    state["versions"],
                    "python",
                    declared=py_match.group(1).strip(),
                    source="pyproject.toml",
                )

    for req_name, content in (("requirements.txt", req_txt), ("requirements-dev.txt", req_dev_txt)):
        if content:
            _append_unique(state["source_manifests"], req_name)
            reqs = _parse_pep508_requirements(content.splitlines())
            for k, v in reqs.items():
                declared_deps.setdefault(k, v)
            if req_name == "requirements.txt" and reqs:
                raw_lines = [
                    ln.strip()
                    for ln in content.splitlines()
                    if ln.strip() and not ln.strip().startswith("#")
                ]
                state["flat_extras"]["python_requirements"] = ", ".join(raw_lines[:8])

    if pipfile_text:
        _append_unique(state["source_manifests"], "Pipfile")
        _append_unique(state["package_managers"], "pipenv")
        m_py = re.search(r'python_version\s*=\s*["\']([^"\']+)["\']', pipfile_text)
        if m_py:
            _record_version(
                state["versions"], "python", declared=m_py.group(1).strip(), source="Pipfile"
            )

    # Lockfiles for package manager & exact pinned versions
    lock_versions: Dict[str, str] = {}
    lock_source = ""
    wanted_py = (
        {pkg for pkg, _, _ in _PYTHON_FRAMEWORKS}
        | {pkg for pkg, _ in _PYTHON_TEST_TOOLS}
        | {pkg for pkg, _ in _PYTHON_LINTERS}
        | set(declared_deps.keys())
    )
    uv_lock = _safe_read_file(scan_root, "uv.lock", max_bytes=_MAX_LOCKFILE_BYTES)
    if uv_lock:
        _append_unique(state["source_manifests"], "uv.lock")
        _append_unique(state["package_managers"], "uv")
        _append_unique(state["build_tools"], "uv")
        lock_versions = _parse_toml_lockfile_versions(uv_lock, wanted_py)
        lock_source = "uv.lock"
    else:
        poetry_lock = _safe_read_file(scan_root, "poetry.lock", max_bytes=_MAX_LOCKFILE_BYTES)
        if poetry_lock:
            _append_unique(state["source_manifests"], "poetry.lock")
            _append_unique(state["package_managers"], "poetry")
            lock_versions = _parse_toml_lockfile_versions(poetry_lock, wanted_py)
            lock_source = "poetry.lock"

    if not state["package_managers"] and (pyproject_text or req_txt):
        _append_unique(state["package_managers"], "pip")

    for pkg_name, display_name, slug in _PYTHON_FRAMEWORKS:
        if pkg_name in declared_deps or pkg_name in lock_versions:
            _append_unique(state["frameworks"], display_name)
            pinned_v = lock_versions.get(pkg_name, "")
            decl_v = declared_deps.get(pkg_name, "")
            if pinned_v:
                _record_version(
                    state["versions"],
                    slug,
                    version=pinned_v,
                    declared=decl_v or pinned_v,
                    source=lock_source,
                    pinned=True,
                )
            elif decl_v:
                _record_version(
                    state["versions"],
                    slug,
                    declared=decl_v,
                    source="pyproject.toml" if pyproject_text else "requirements.txt",
                )

    for pkg_name, tool_name in _PYTHON_TEST_TOOLS:
        if pkg_name in declared_deps or pkg_name in lock_versions:
            _append_unique(state["test_frameworks"], tool_name)
            if pkg_name in lock_versions:
                _record_version(
                    state["versions"],
                    pkg_name,
                    version=lock_versions[pkg_name],
                    declared=declared_deps.get(pkg_name, ""),
                    source=lock_source,
                    pinned=True,
                )

    for pkg_name, linter_name in _PYTHON_LINTERS:
        if pkg_name in declared_deps or pkg_name in lock_versions:
            _append_unique(state["linters"], linter_name)

    if _safe_exists(scan_root, "tests", is_dir=True) and not state["test_frameworks"]:
        _append_unique(state["test_frameworks"], "unittest")
    if _safe_exists(scan_root, "src", is_dir=True):
        _append_unique(state["conventions"], "src/ layout")


def _discover_js_ts(scan_root: Path, state: Dict[str, Any]) -> None:
    pkg_text = _safe_read_file(scan_root, "package.json")
    tsconfig_text = _safe_read_file(scan_root, "tsconfig.json", max_bytes=16384)
    nvmrc = _safe_read_file(scan_root, ".nvmrc", max_bytes=256)
    node_ver_file = _safe_read_file(scan_root, ".node-version", max_bytes=256)
    deno_json = _safe_read_file(scan_root, "deno.json") or _safe_read_file(scan_root, "deno.jsonc")

    if not any((pkg_text, tsconfig_text, nvmrc, node_ver_file, deno_json)):
        return

    if deno_json:
        _append_unique(state["source_manifests"], "deno.json")
        _append_unique(state["languages"], "TypeScript")
        _append_unique(state["build_tools"], "Deno")

    for ver_file_name, content in ((".nvmrc", nvmrc), (".node-version", node_ver_file)):
        if content and content.strip():
            _append_unique(state["source_manifests"], ver_file_name)
            ver = content.strip().splitlines()[0].strip()
            _record_version(
                state["versions"], "nodejs", version=ver, declared=ver, source=ver_file_name
            )

    deps: Dict[str, str] = {}
    pkg_data: Optional[Dict[str, Any]] = None
    if pkg_text:
        _append_unique(state["source_manifests"], "package.json")
        try:
            loaded = json.loads(pkg_text)
            if isinstance(loaded, dict):
                pkg_data = loaded
        except ValueError:
            pkg_data = None

    if pkg_data:
        engines = pkg_data.get("engines")
        if isinstance(engines, dict) and engines.get("node"):
            node_spec = str(engines["node"]).strip()
            _record_version(state["versions"], "nodejs", declared=node_spec, source="package.json")
            state["flat_extras"]["node"] = node_spec

        pkg_mgr = str(pkg_data.get("packageManager") or "").strip()
        if pkg_mgr:
            mgr_name = pkg_mgr.split("@", 1)[0].strip().lower()
            if mgr_name:
                _append_unique(state["package_managers"], mgr_name)

        for section_name in ("dependencies", "devDependencies", "peerDependencies"):
            section = pkg_data.get(section_name)
            if isinstance(section, dict):
                for dk, dv in section.items():
                    if isinstance(dk, str) and isinstance(dv, str):
                        deps.setdefault(dk, dv.strip())

        workspaces = pkg_data.get("workspaces")
        if workspaces:
            _append_unique(state["conventions"], "monorepo workspaces")
            ws_patterns = (
                workspaces
                if isinstance(workspaces, list)
                else workspaces.get("packages", [])
                if isinstance(workspaces, dict)
                else []
            )
            for pat in ws_patterns:
                if isinstance(pat, str):
                    _collect_monorepo_matches(scan_root, pat, state["monorepo_packages"])

    has_ts = bool(tsconfig_text) or "typescript" in deps
    if tsconfig_text:
        _append_unique(state["source_manifests"], "tsconfig.json")
    if has_ts:
        _append_unique(state["languages"], "TypeScript")
        _append_unique(state["conventions"], "TypeScript")
    elif pkg_text:
        _append_unique(state["languages"], "JavaScript")

    # Lockfiles & package manager detection
    wanted_js = (
        {pkg for pkg, _, _ in _JS_FRAMEWORKS}
        | {pkg for pkg, _ in _JS_TEST_TOOLS}
        | {pkg for pkg, _ in _JS_LINTERS}
        | {"typescript", "vite", "webpack", "esbuild", "turborepo", "turbo"}
    )
    lock_versions: Dict[str, str] = {}
    lock_source = ""
    if _safe_exists(scan_root, "pnpm-lock.yaml"):
        _append_unique(state["source_manifests"], "pnpm-lock.yaml")
        _append_unique(state["package_managers"], "pnpm")
        pnpm_text = _safe_read_file(scan_root, "pnpm-lock.yaml", max_bytes=_MAX_LOCKFILE_BYTES)
        if pnpm_text:
            lock_versions = _parse_pnpm_lock_versions(pnpm_text, wanted_js)
            lock_source = "pnpm-lock.yaml"
    elif _safe_exists(scan_root, "yarn.lock"):
        _append_unique(state["source_manifests"], "yarn.lock")
        _append_unique(state["package_managers"], "yarn")
        yarn_text = _safe_read_file(scan_root, "yarn.lock", max_bytes=_MAX_LOCKFILE_BYTES)
        if yarn_text:
            lock_versions = _parse_yarn_lock_versions(yarn_text, wanted_js)
            lock_source = "yarn.lock"
    elif _safe_exists(scan_root, "bun.lock") or _safe_exists(scan_root, "bun.lockb"):
        lock_file = "bun.lock" if _safe_exists(scan_root, "bun.lock") else "bun.lockb"
        _append_unique(state["source_manifests"], lock_file)
        _append_unique(state["package_managers"], "bun")
    elif _safe_exists(scan_root, "package-lock.json"):
        _append_unique(state["source_manifests"], "package-lock.json")
        _append_unique(state["package_managers"], "npm")
        pkg_lock_text = _safe_read_file(
            scan_root, "package-lock.json", max_bytes=_MAX_LOCKFILE_BYTES
        )
        if pkg_lock_text:
            lock_versions = _parse_package_lock_versions(pkg_lock_text, wanted_js)
            lock_source = "package-lock.json"
    elif pkg_text:
        _append_unique(state["package_managers"], "npm")

    if _safe_exists(scan_root, "pnpm-workspace.yaml"):
        _append_unique(state["source_manifests"], "pnpm-workspace.yaml")
        _append_unique(state["conventions"], "monorepo workspaces")

    for pkg_name, display_name, slug in _JS_FRAMEWORKS:
        if pkg_name in deps or pkg_name in lock_versions:
            _append_unique(state["frameworks"], display_name)
            pinned_v = lock_versions.get(pkg_name, "")
            decl_v = deps.get(pkg_name, "")
            if pinned_v:
                _record_version(
                    state["versions"],
                    slug,
                    version=pinned_v,
                    declared=decl_v or pinned_v,
                    source=lock_source,
                    pinned=True,
                )
            elif decl_v:
                _record_version(state["versions"], slug, declared=decl_v, source="package.json")
            if pkg_name in ("react", "next", "vue", "@angular/core") and decl_v:
                state["flat_extras"][pkg_name] = decl_v

    if "typescript" in deps or "typescript" in lock_versions:
        pinned_ts = lock_versions.get("typescript", "")
        decl_ts = deps.get("typescript", "")
        _record_version(
            state["versions"],
            "typescript",
            version=pinned_ts,
            declared=decl_ts or pinned_ts,
            source=lock_source if pinned_ts else "package.json",
            pinned=bool(pinned_ts),
        )
        if decl_ts:
            state["flat_extras"]["typescript"] = decl_ts

    # Bundlers
    if "vite" in deps or "vite" in lock_versions:
        _append_unique(state["bundlers"], "Vite")
        pinned_vite = lock_versions.get("vite", "")
        decl_vite = deps.get("vite", "")
        _record_version(
            state["versions"],
            "vite",
            version=pinned_vite,
            declared=decl_vite or pinned_vite,
            source=lock_source if pinned_vite else "package.json",
            pinned=bool(pinned_vite),
        )
        if decl_vite:
            state["flat_extras"]["vite"] = decl_vite
    elif "webpack" in deps:
        _append_unique(state["bundlers"], "Webpack")
    elif "esbuild" in deps:
        _append_unique(state["bundlers"], "esbuild")

    for pkg_name, tool_name in _JS_TEST_TOOLS:
        if pkg_name in deps or pkg_name in lock_versions:
            _append_unique(state["test_frameworks"], tool_name)

    for pkg_name, linter_name in _JS_LINTERS:
        if pkg_name in deps or pkg_name in lock_versions:
            _append_unique(state["linters"], linter_name)

    # Next.js router convention
    if "Next.js" in state["frameworks"]:
        has_app_router = _safe_exists(scan_root, "app", is_dir=True) or _safe_exists(
            scan_root, "src/app", is_dir=True
        )
        has_pages_router = _safe_exists(scan_root, "pages", is_dir=True) or _safe_exists(
            scan_root, "src/pages", is_dir=True
        )
        if has_app_router:
            _append_unique(state["conventions"], "Next.js App Router")
        elif has_pages_router:
            _append_unique(state["conventions"], "Next.js Pages Router")


def _discover_jvm(scan_root: Path, state: Dict[str, Any]) -> None:
    pom_xml = _safe_read_file(scan_root, "pom.xml")
    gradle_kts = _safe_read_file(scan_root, "build.gradle.kts")
    gradle_groovy = _safe_read_file(scan_root, "build.gradle")
    libs_toml = _safe_read_file(scan_root, "gradle/libs.versions.toml")
    gradle_wrapper_props = _safe_read_file(
        scan_root, "gradle/wrapper/gradle-wrapper.properties", max_bytes=4096
    )
    maven_wrapper_props = _safe_read_file(
        scan_root, ".mvn/wrapper/maven-wrapper.properties", max_bytes=4096
    )
    java_ver_file = _safe_read_file(scan_root, ".java-version", max_bytes=256)
    sdkmanrc = _safe_read_file(scan_root, ".sdkmanrc", max_bytes=1024)

    if not any((pom_xml, gradle_kts, gradle_groovy, libs_toml, java_ver_file, sdkmanrc)):
        return

    if java_ver_file and java_ver_file.strip():
        _append_unique(state["source_manifests"], ".java-version")
        jv = java_ver_file.strip().splitlines()[0].strip()
        _record_version(state["versions"], "java", version=jv, declared=jv, source=".java-version")

    if sdkmanrc:
        _append_unique(state["source_manifests"], ".sdkmanrc")
        m_sdk = re.search(r"^\s*java\s*=\s*([^\s#]+)", sdkmanrc, re.MULTILINE)
        if m_sdk:
            jv = _extract_concrete_version(m_sdk.group(1))
            _record_version(
                state["versions"], "java", version=jv, declared=m_sdk.group(1), source=".sdkmanrc"
            )

    # Parse Gradle Version Catalog (gradle/libs.versions.toml) if present
    catalog_versions: Dict[str, str] = {}
    if libs_toml:
        _append_unique(state["source_manifests"], "gradle/libs.versions.toml")
        try:
            parsed_cat = tomllib.loads(libs_toml)
            if isinstance(parsed_cat, dict) and isinstance(parsed_cat.get("versions"), dict):
                for vk, vv in parsed_cat["versions"].items():
                    if isinstance(vv, str):
                        catalog_versions[vk.lower()] = vv.strip()
        except Exception:
            pass

    if pom_xml:
        _append_unique(state["source_manifests"], "pom.xml")
        _append_unique(state["build_tools"], "Maven")
        _append_unique(state["package_managers"], "maven")
        state["flat_extras"]["java_build"] = "maven"
        if _safe_exists(scan_root, "mvnw") or _safe_exists(scan_root, "mvnw.cmd"):
            state["build_wrapper"] = "mvnw"
        if maven_wrapper_props:
            _append_unique(state["source_manifests"], ".mvn/wrapper/maven-wrapper.properties")
            mv = re.search(r"apache-maven-([0-9.]+)", maven_wrapper_props)
            if mv:
                state["build_tool_version"] = mv.group(1)
                _record_version(
                    state["versions"],
                    "maven",
                    version=mv.group(1),
                    source=".mvn/wrapper/maven-wrapper.properties",
                    pinned=True,
                )

        if "kotlin-maven-plugin" in pom_xml or "kotlin-stdlib" in pom_xml:
            _append_unique(state["languages"], "Kotlin")
        else:
            _append_unique(state["languages"], "Java")

        for pat in (
            r"<java\.version>\s*([^<\s]+)\s*</java\.version>",
            r"<maven\.compiler\.release>\s*([^<\s]+)\s*</maven\.compiler\.release>",
            r"<maven\.compiler\.source>\s*([^<\s]+)\s*</maven\.compiler\.source>",
        ):
            m_jv = re.search(pat, pom_xml)
            if m_jv:
                jv_raw = m_jv.group(1).strip()
                _record_version(
                    state["versions"], "java", version=jv_raw, declared=jv_raw, source="pom.xml"
                )
                state["flat_extras"]["java"] = jv_raw
                break

        sb_match = re.search(
            r"spring-boot-(?:starter-parent|dependencies).*?<version>\s*([^<\s]+)\s*</version>",
            pom_xml,
            re.DOTALL,
        )
        if sb_match:
            sb_ver = sb_match.group(1).strip()
            _append_unique(state["frameworks"], "Spring Boot")
            _append_unique(state["conventions"], "Spring Boot")
            _record_version(
                state["versions"],
                "spring-boot",
                version=sb_ver,
                declared=sb_ver,
                source="pom.xml",
                pinned=True,
            )
            state["flat_extras"]["spring_boot"] = sb_ver
        elif "org.springframework" in pom_xml:
            _append_unique(state["frameworks"], "Spring Framework")
            _append_unique(state["conventions"], "Classic Spring")

        if "io.quarkus" in pom_xml:
            _append_unique(state["frameworks"], "Quarkus")
        if "io.micronaut" in pom_xml:
            _append_unique(state["frameworks"], "Micronaut")
        if "junit-jupiter" in pom_xml or "spring-boot-starter-test" in pom_xml:
            _append_unique(state["test_frameworks"], "JUnit 5")
        elif "junit" in pom_xml:
            _append_unique(state["test_frameworks"], "JUnit")
        if "checkstyle" in pom_xml:
            _append_unique(state["linters"], "checkstyle")
        if "spotless" in pom_xml:
            _append_unique(state["linters"], "spotless")

        modules = re.findall(r"<module>\s*([^<\s]+)\s*</module>", pom_xml)
        if modules:
            _append_unique(state["conventions"], "Maven multi-module")
            for mod in modules[:12]:
                _append_unique(state["monorepo_packages"], mod)

    gradle_file = "build.gradle.kts" if gradle_kts else ("build.gradle" if gradle_groovy else "")
    gradle_text = gradle_kts or gradle_groovy
    if gradle_text and gradle_file:
        _append_unique(state["source_manifests"], gradle_file)
        is_kts = gradle_file.endswith(".kts")
        dsl_label = "Gradle (Kotlin DSL)" if is_kts else "Gradle (Groovy DSL)"
        _append_unique(state["build_tools"], dsl_label)
        _append_unique(state["package_managers"], "gradle")
        _append_unique(state["conventions"], dsl_label)
        state["flat_extras"]["java_build"] = f"gradle ({gradle_file})"

        if _safe_exists(scan_root, "gradlew") or _safe_exists(scan_root, "gradlew.bat"):
            state["build_wrapper"] = "gradlew"
        if gradle_wrapper_props:
            _append_unique(state["source_manifests"], "gradle/wrapper/gradle-wrapper.properties")
            gv = re.search(r"gradle-([0-9.]+)-(?:bin|all)\.zip", gradle_wrapper_props)
            if gv:
                state["build_tool_version"] = gv.group(1)
                _record_version(
                    state["versions"],
                    "gradle",
                    version=gv.group(1),
                    source="gradle/wrapper/gradle-wrapper.properties",
                    pinned=True,
                )

        if "kotlin(" in gradle_text or "org.jetbrains.kotlin" in gradle_text:
            _append_unique(state["languages"], "Kotlin")
        if "java" in gradle_text or not state["languages"]:
            _append_unique(state["languages"], "Java")

        for pat in (
            r"JavaLanguageVersion\.of\(\s*(\d+)\s*\)",
            r"jvmToolchain\(\s*(\d+)\s*\)",
            r"sourceCompatibility\s*=\s*(?:JavaVersion\.VERSION_)?['\"]?(\d+(?:\.\d+)?)['\"]?",
        ):
            m_jv = re.search(pat, gradle_text)
            if m_jv:
                jv = m_jv.group(1).strip()
                _record_version(
                    state["versions"], "java", version=jv, declared=jv, source=gradle_file
                )
                break

        sb_match = re.search(
            r'org\.springframework\.boot["\']?\s*(?:version|\s)\s*["\']([^"\']+)["\']',
            gradle_text,
        )
        sb_ver = sb_match.group(1).strip() if sb_match else ""
        if not sb_ver:
            for k, v in catalog_versions.items():
                if "spring-boot" in k or "springboot" in k:
                    sb_ver = v
                    break
        if sb_ver:
            _append_unique(state["frameworks"], "Spring Boot")
            _append_unique(state["conventions"], "Spring Boot")
            _record_version(
                state["versions"],
                "spring-boot",
                version=sb_ver,
                declared=sb_ver,
                source="gradle/libs.versions.toml" if not sb_match else gradle_file,
                pinned=True,
            )
            state["flat_extras"]["spring_boot"] = sb_ver
        elif "org.springframework" in gradle_text:
            _append_unique(state["frameworks"], "Spring Framework")
            _append_unique(state["conventions"], "Classic Spring")

        if "io.quarkus" in gradle_text:
            _append_unique(state["frameworks"], "Quarkus")
        if "io.micronaut" in gradle_text:
            _append_unique(state["frameworks"], "Micronaut")
        if "io.ktor" in gradle_text:
            _append_unique(state["frameworks"], "Ktor")
        if "useJUnitPlatform" in gradle_text or "junit-jupiter" in gradle_text:
            _append_unique(state["test_frameworks"], "JUnit 5")
        if "kotest" in gradle_text.lower():
            _append_unique(state["test_frameworks"], "Kotest")
        if "spotless" in gradle_text.lower():
            _append_unique(state["linters"], "spotless")
        if "ktlint" in gradle_text.lower():
            _append_unique(state["linters"], "ktlint")


def _discover_go(scan_root: Path, state: Dict[str, Any]) -> None:
    go_mod = _safe_read_file(scan_root, "go.mod")
    if not go_mod:
        return
    _append_unique(state["source_manifests"], "go.mod")
    _append_unique(state["languages"], "Go")
    _append_unique(state["build_tools"], "Go Modules")
    _append_unique(state["package_managers"], "go")
    _append_unique(state["test_frameworks"], "go test")

    m_go = re.search(r"^go\s+([0-9.]+)", go_mod, re.MULTILINE)
    if m_go:
        gv = m_go.group(1).strip()
        _record_version(
            state["versions"], "go", version=gv, declared=gv, source="go.mod", pinned=True
        )
        state["flat_extras"]["go"] = gv
    else:
        state["flat_extras"]["go"] = "detected"

    for mod_path, display_name, slug in _GO_FRAMEWORKS:
        m_dep = re.search(
            re.escape(mod_path) + r"(?:/v\d+)?\s+v?([0-9][^\s]*)",
            go_mod,
        )
        if m_dep:
            _append_unique(state["frameworks"], display_name)
            _record_version(
                state["versions"],
                slug,
                version=m_dep.group(1).strip(),
                declared=m_dep.group(1).strip(),
                source="go.mod",
                pinned=True,
            )

    if "github.com/stretchr/testify" in go_mod:
        _append_unique(state["test_frameworks"], "testify")
    if _safe_exists(scan_root, ".golangci.yml") or _safe_exists(scan_root, ".golangci.yaml"):
        _append_unique(state["linters"], "golangci-lint")
    if _safe_exists(scan_root, "go.work"):
        _append_unique(state["source_manifests"], "go.work")
        _append_unique(state["conventions"], "Go workspace")


def _discover_rust(scan_root: Path, state: Dict[str, Any]) -> None:
    cargo_toml = _safe_read_file(scan_root, "Cargo.toml")
    if not cargo_toml:
        return
    _append_unique(state["source_manifests"], "Cargo.toml")
    _append_unique(state["languages"], "Rust")
    _append_unique(state["build_tools"], "Cargo")
    _append_unique(state["package_managers"], "cargo")
    _append_unique(state["test_frameworks"], "cargo test")

    parsed: Optional[Dict[str, Any]] = None
    try:
        parsed = tomllib.loads(cargo_toml)
    except Exception:
        parsed = None

    rust_edition = ""
    rust_msrv = ""
    deps: Dict[str, str] = {}
    if isinstance(parsed, dict):
        pkg_sec = parsed.get("package")
        if isinstance(pkg_sec, dict):
            rust_edition = str(pkg_sec.get("edition") or "").strip()
            rust_msrv = str(pkg_sec.get("rust-version") or "").strip()
        raw_deps = parsed.get("dependencies")
        if isinstance(raw_deps, dict):
            for dk, dv in raw_deps.items():
                ver = str(dv.get("version", "")) if isinstance(dv, dict) else str(dv or "")
                deps[str(dk).lower()] = ver.strip()
        ws = parsed.get("workspace")
        if isinstance(ws, dict) and isinstance(ws.get("members"), list):
            _append_unique(state["conventions"], "Cargo workspace")
            for mem in ws["members"][:12]:
                if isinstance(mem, str):
                    _append_unique(state["monorepo_packages"], mem)
    else:
        m_ed = re.search(r'edition\s*=\s*["\']([^"\']+)["\']', cargo_toml)
        if m_ed:
            rust_edition = m_ed.group(1).strip()

    toolchain_toml = _safe_read_file(scan_root, "rust-toolchain.toml", max_bytes=2048)
    if toolchain_toml:
        _append_unique(state["source_manifests"], "rust-toolchain.toml")
        m_ch = re.search(r'channel\s*=\s*["\']([^"\']+)["\']', toolchain_toml)
        if m_ch and re.match(r"^\d+\.\d+", m_ch.group(1).strip()):
            rust_msrv = m_ch.group(1).strip()

    if rust_msrv:
        _record_version(
            state["versions"], "rust", version=rust_msrv, declared=rust_msrv, source="Cargo.toml"
        )
    if rust_edition:
        state["flat_extras"]["rust"] = f"edition {rust_edition}"
        _append_unique(state["conventions"], f"Rust edition {rust_edition}")
    else:
        state["flat_extras"]["rust"] = "detected"

    cargo_lock = _safe_read_file(scan_root, "Cargo.lock", max_bytes=_MAX_LOCKFILE_BYTES)
    lock_versions: Dict[str, str] = {}
    if cargo_lock:
        _append_unique(state["source_manifests"], "Cargo.lock")
        lock_versions = _parse_toml_lockfile_versions(
            cargo_lock, {pkg for pkg, _, _ in _RUST_FRAMEWORKS} | set(deps.keys())
        )

    for pkg_name, display_name, slug in _RUST_FRAMEWORKS:
        if pkg_name in deps or pkg_name in lock_versions:
            _append_unique(state["frameworks"], display_name)
            pinned_v = lock_versions.get(pkg_name, "")
            decl_v = deps.get(pkg_name, "")
            if pinned_v:
                _record_version(
                    state["versions"],
                    slug,
                    version=pinned_v,
                    declared=decl_v or pinned_v,
                    source="Cargo.lock",
                    pinned=True,
                )
            elif decl_v:
                _record_version(state["versions"], slug, declared=decl_v, source="Cargo.toml")


def _discover_secondary_ecosystems(scan_root: Path, state: Dict[str, Any]) -> None:
    # .NET / C#
    csproj_files: List[str] = []
    try:
        for entry in sorted(scan_root.iterdir()):
            if (
                entry.is_file()
                and entry.name.endswith(".csproj")
                and _is_contained(scan_root, entry)
            ):
                csproj_files.append(entry.name)
    except OSError:
        pass
    global_json = _safe_read_file(scan_root, "global.json", max_bytes=4096)
    if csproj_files or global_json:
        _append_unique(state["languages"], "C#")
        _append_unique(state["build_tools"], ".NET SDK")
        _append_unique(state["package_managers"], "nuget")
        if global_json:
            _append_unique(state["source_manifests"], "global.json")
            try:
                gdata = json.loads(global_json)
                sdk_ver = str((gdata.get("sdk") or {}).get("version") or "").strip()
                if sdk_ver:
                    _record_version(
                        state["versions"],
                        "dotnet",
                        version=sdk_ver,
                        declared=sdk_ver,
                        source="global.json",
                        pinned=True,
                    )
            except ValueError:
                pass
        for csproj_name in csproj_files[:3]:
            _append_unique(state["source_manifests"], csproj_name)
            cs_text = _safe_read_file(scan_root, csproj_name) or ""
            m_tfm = re.search(r"<TargetFramework>net(\d+\.\d+)</TargetFramework>", cs_text)
            if m_tfm:
                _record_version(
                    state["versions"],
                    "dotnet",
                    version=m_tfm.group(1),
                    declared=f"net{m_tfm.group(1)}",
                    source=csproj_name,
                )
            if "Microsoft.NET.Sdk.Web" in cs_text or "AspNetCore" in cs_text:
                _append_unique(state["frameworks"], "ASP.NET Core")
            for tf_pkg, tf_name in (("xunit", "xUnit"), ("nunit", "NUnit"), ("MSTest", "MSTest")):
                if tf_pkg.lower() in cs_text.lower():
                    _append_unique(state["test_frameworks"], tf_name)

    # Ruby
    gemfile = _safe_read_file(scan_root, "Gemfile")
    if gemfile:
        _append_unique(state["source_manifests"], "Gemfile")
        _append_unique(state["languages"], "Ruby")
        _append_unique(state["package_managers"], "bundler")
        ruby_ver_file = _safe_read_file(scan_root, ".ruby-version", max_bytes=256)
        if ruby_ver_file and ruby_ver_file.strip():
            _append_unique(state["source_manifests"], ".ruby-version")
            rv = ruby_ver_file.strip().splitlines()[0].strip()
            _record_version(
                state["versions"], "ruby", version=rv, declared=rv, source=".ruby-version"
            )
        if re.search(r"""gem\s+['"]rails['"]""", gemfile):
            _append_unique(state["frameworks"], "Ruby on Rails")
        if re.search(r"""gem\s+['"]rspec""", gemfile):
            _append_unique(state["test_frameworks"], "RSpec")

    # PHP
    composer_text = _safe_read_file(scan_root, "composer.json")
    if composer_text:
        _append_unique(state["source_manifests"], "composer.json")
        _append_unique(state["languages"], "PHP")
        _append_unique(state["package_managers"], "composer")
        try:
            cdata = json.loads(composer_text)
        except ValueError:
            cdata = None
        if isinstance(cdata, dict):
            req = cdata.get("require") or {}
            req_dev = cdata.get("require-dev") or {}
            if isinstance(req, dict):
                if req.get("php"):
                    _record_version(
                        state["versions"], "php", declared=str(req["php"]), source="composer.json"
                    )
                if "laravel/framework" in req:
                    _append_unique(state["frameworks"], "Laravel")
                    _record_version(
                        state["versions"],
                        "laravel",
                        declared=str(req["laravel/framework"]),
                        source="composer.json",
                    )
                if any(str(k).startswith("symfony/") for k in req):
                    _append_unique(state["frameworks"], "Symfony")
            if isinstance(req_dev, dict) and "phpunit/phpunit" in req_dev:
                _append_unique(state["test_frameworks"], "PHPUnit")

    # Elixir / Dart / Swift
    if _safe_exists(scan_root, "mix.exs"):
        _append_unique(state["source_manifests"], "mix.exs")
        _append_unique(state["languages"], "Elixir")
        _append_unique(state["build_tools"], "Mix")
    if _safe_exists(scan_root, "pubspec.yaml"):
        _append_unique(state["source_manifests"], "pubspec.yaml")
        _append_unique(state["languages"], "Dart")
        _append_unique(state["package_managers"], "pub")
    if _safe_exists(scan_root, "Package.swift"):
        _append_unique(state["source_manifests"], "Package.swift")
        _append_unique(state["languages"], "Swift")
        _append_unique(state["build_tools"], "SwiftPM")


def _collect_monorepo_matches(scan_root: Path, pattern: str, target: List[str]) -> None:
    """Resolve simple workspace glob patterns (e.g. ``packages/*``) within ``scan_root``."""
    clean = pattern.strip().strip("/").replace("\\", "/")
    if not clean or clean.startswith("!") or ".." in clean:
        return
    if clean.endswith("/*"):
        parent = scan_root / clean[:-2]
        if not _is_contained(scan_root, parent) or not parent.is_dir():
            return
        try:
            for child in sorted(parent.iterdir()):
                if (
                    child.is_dir()
                    and child.name not in _IGNORED_DIRS
                    and _is_contained(scan_root, child)
                ):
                    rel = child.resolve().relative_to(scan_root).as_posix()
                    _append_unique(target, rel)
                    if len(target) >= 12:
                        return
        except OSError:
            return
    elif _safe_exists(scan_root, clean, is_dir=True):
        _append_unique(target, clean)


_LANGUAGE_BY_FRAMEWORK: Dict[str, Tuple[str, ...]] = {
    "FastAPI": ("Python",),
    "Django": ("Python",),
    "Flask": ("Python",),
    "Litestar": ("Python",),
    "Tornado": ("Python",),
    "Next.js": ("TypeScript", "JavaScript"),
    "React": ("TypeScript", "JavaScript"),
    "Nuxt": ("TypeScript", "JavaScript"),
    "Vue": ("TypeScript", "JavaScript"),
    "Angular": ("TypeScript", "JavaScript"),
    "SvelteKit": ("TypeScript", "JavaScript"),
    "Svelte": ("TypeScript", "JavaScript"),
    "Astro": ("TypeScript", "JavaScript"),
    "NestJS": ("TypeScript", "JavaScript"),
    "Fastify": ("TypeScript", "JavaScript"),
    "Express": ("TypeScript", "JavaScript"),
    "Hono": ("TypeScript", "JavaScript"),
    "Spring Boot": ("Java", "Kotlin"),
    "Spring Framework": ("Java", "Kotlin"),
    "Quarkus": ("Java", "Kotlin"),
    "Micronaut": ("Java", "Kotlin"),
    "Ktor": ("Kotlin", "Java"),
    "Gin": ("Go",),
    "Echo": ("Go",),
    "Fiber": ("Go",),
    "Chi": ("Go",),
    "Axum": ("Rust",),
    "Actix Web": ("Rust",),
    "Rocket": ("Rust",),
    "ASP.NET Core": ("C#",),
    "Ruby on Rails": ("Ruby",),
    "Laravel": ("PHP",),
    "Symfony": ("PHP",),
}

_PRIMARY_MANIFESTS_BY_LANG: Dict[str, Tuple[str, ...]] = {
    "Python": ("pyproject.toml",),
    "TypeScript": ("package.json", "tsconfig.json", "deno.json"),
    "JavaScript": ("package.json",),
    "Java": ("pom.xml", "build.gradle", "build.gradle.kts"),
    "Kotlin": ("build.gradle.kts", "pom.xml"),
    "Go": ("go.mod",),
    "Rust": ("Cargo.toml",),
    "C#": ("global.json",),
    "Ruby": ("Gemfile",),
    "PHP": ("composer.json",),
    "Elixir": ("mix.exs",),
    "Dart": ("pubspec.yaml",),
    "Swift": ("Package.swift",),
}

_LOCK_OR_WRAPPER_BY_LANG: Dict[str, Tuple[str, ...]] = {
    "Python": ("uv.lock", "poetry.lock"),
    "TypeScript": ("package-lock.json", "pnpm-lock.yaml", "yarn.lock", "bun.lock", "bun.lockb"),
    "JavaScript": ("package-lock.json", "pnpm-lock.yaml", "yarn.lock", "bun.lock", "bun.lockb"),
    "Java": (
        "gradle/libs.versions.toml",
        "gradle/wrapper/gradle-wrapper.properties",
        ".mvn/wrapper/maven-wrapper.properties",
    ),
    "Kotlin": ("gradle/libs.versions.toml", "gradle/wrapper/gradle-wrapper.properties"),
    "Go": ("go.work",),
    "Rust": ("Cargo.lock", "rust-toolchain.toml"),
}


def _count_source_files_by_language(scan_root: Path) -> Dict[str, int]:
    """Bounded depth scan counting source files per language for primary-tech tie-breaking."""
    ext_counts: Dict[str, int] = {}
    scanned = 0
    for root, dirs, files in os.walk(scan_root):
        rel_root = Path(root).relative_to(scan_root)
        depth = len(rel_root.parts)
        dirs[:] = [
            d
            for d in sorted(dirs)
            if d not in _IGNORED_DIRS
            and not d.startswith(".")
            and depth < _MAX_SCAN_DEPTH
            and _is_contained(scan_root, Path(root) / d)
        ]
        for fname in sorted(files):
            if fname.startswith("."):
                continue
            scanned += 1
            if scanned > _MAX_FALLBACK_FILES:
                break
            fpath = Path(root) / fname
            if not _is_contained(scan_root, fpath):
                continue
            lang = _EXT_TO_LANGUAGE.get(fpath.suffix.lower())
            if lang:
                ext_counts[lang] = ext_counts.get(lang, 0) + 1
        if scanned > _MAX_FALLBACK_FILES:
            break
    return ext_counts


def _discover_source_extension_fallback(scan_root: Path, state: Dict[str, Any]) -> None:
    """Bounded depth scan for source files when no manifests are present."""
    ext_counts = _count_source_files_by_language(scan_root)
    for lang, _count in sorted(ext_counts.items(), key=lambda item: (-item[1], item[0])):
        _append_unique(state["languages"], lang)


def _rank_primary_languages_and_frameworks(scan_root: Path, state: Dict[str, Any]) -> None:
    """Rank detected languages and frameworks so primary project tech comes first.

    Avoids arbitrary manifest-order bias in polyglot repos (e.g. a Spring Boot or
    Next.js repo that also includes a small helper ``requirements.txt``).
    """
    languages: List[str] = state["languages"]
    frameworks: List[str] = state["frameworks"]
    if len(languages) <= 1:
        return

    manifests = set(state["source_manifests"])
    file_counts = _count_source_files_by_language(scan_root)

    def _lang_score(lang: str) -> Tuple[int, int]:
        score = 0
        if any(lang in _LANGUAGE_BY_FRAMEWORK.get(fw, ()) for fw in frameworks):
            score += 5
        if any(m in manifests for m in _PRIMARY_MANIFESTS_BY_LANG.get(lang, ())):
            score += 3
        elif lang == "C#" and any(m.endswith(".csproj") for m in manifests):
            score += 3
        if any(m in manifests for m in _LOCK_OR_WRAPPER_BY_LANG.get(lang, ())):
            score += 2
        if lang in ("Java", "Kotlin") and state.get("build_wrapper") in ("gradlew", "mvnw"):
            score += 1
        src_count = file_counts.get(lang, 0)
        score += min(4, src_count)
        return (score, src_count)

    orig_index = {lang: idx for idx, lang in enumerate(languages)}
    languages.sort(
        key=lambda lang: (-_lang_score(lang)[0], -_lang_score(lang)[1], orig_index[lang])
    )

    if len(frameworks) > 1:
        primary_lang = languages[0]
        fw_index = {fw: idx for idx, fw in enumerate(frameworks)}
        frameworks.sort(
            key=lambda fw: (
                0 if primary_lang in _LANGUAGE_BY_FRAMEWORK.get(fw, ()) else 1,
                fw_index[fw],
            )
        )


def discover_brownfield_tech_stack(
    repo_path: str,
    allowed_directory: Optional[str] = None,
) -> Dict[str, Any]:
    """Discover the tech stack of an existing repository strictly within sandbox boundaries.

    Returns a unified ``TaskContext.tech_context`` dictionary with ``is_greenfield = False``
    when manifests or source files are found, or ``{}`` when the workspace is empty/greenfield.
    """
    scan_root = _resolve_scan_root(repo_path, allowed_directory=allowed_directory)
    if scan_root is None:
        return {}

    state: Dict[str, Any] = {
        "languages": [],
        "frameworks": [],
        "build_tools": [],
        "build_tool_version": "",
        "build_wrapper": "",
        "package_managers": [],
        "bundlers": [],
        "test_frameworks": [],
        "linters": [],
        "conventions": [],
        "source_manifests": [],
        "monorepo_packages": [],
        "versions": {},
        "flat_extras": {},
    }

    _discover_python(scan_root, state)
    _discover_js_ts(scan_root, state)
    _discover_jvm(scan_root, state)
    _discover_go(scan_root, state)
    _discover_rust(scan_root, state)
    _discover_secondary_ecosystems(scan_root, state)

    if not state["source_manifests"] and not state["languages"]:
        _discover_source_extension_fallback(scan_root, state)

    if not state["source_manifests"] and not state["languages"]:
        return {}

    _rank_primary_languages_and_frameworks(scan_root, state)

    primary_language = state["languages"][0] if state["languages"] else ""
    primary_framework = state["frameworks"][0] if state["frameworks"] else ""
    primary_build_tool = state["build_tools"][0] if state["build_tools"] else ""
    primary_pkg_mgr = state["package_managers"][0] if state["package_managers"] else ""
    primary_bundler = state["bundlers"][0] if state["bundlers"] else ""
    primary_test_fw = state["test_frameworks"][0] if state["test_frameworks"] else ""

    versions: Dict[str, Dict[str, str]] = state["versions"]
    lang_key = normalize_tech_key(primary_language)
    if lang_key in ("typescript", "javascript") and "nodejs" in versions:
        lang_ver_meta = versions.get(lang_key) or versions.get("nodejs") or {}
    elif lang_key == "c#":
        lang_ver_meta = versions.get("dotnet") or {}
    else:
        lang_ver_meta = versions.get(lang_key) or {}
    language_version = str(
        lang_ver_meta.get("version") or lang_ver_meta.get("declared") or ""
    ).strip()

    fw_key = normalize_tech_key(primary_framework)
    fw_ver_meta = versions.get(fw_key) or {}
    framework_version = str(fw_ver_meta.get("version") or fw_ver_meta.get("declared") or "").strip()

    tech_ctx: Dict[str, Any] = {
        "is_greenfield": False,
        "language": primary_language,
        "languages": list(state["languages"][:3]),
        "language_version": language_version,
        "framework": primary_framework,
        "frameworks": list(state["frameworks"][:3]),
        "framework_version": framework_version,
        "build_tool": primary_build_tool,
        "build_tool_version": state["build_tool_version"],
        "build_wrapper": state["build_wrapper"],
        "package_manager": primary_pkg_mgr,
        "bundler": primary_bundler,
        "test_framework": primary_test_fw,
        "test_frameworks": list(state["test_frameworks"][:3]),
        "linters": list(state["linters"][:5]),
        "conventions": list(state["conventions"][:5]),
        "source_manifests": list(state["source_manifests"]),
        "versions": versions,
    }
    if state["monorepo_packages"]:
        tech_ctx["monorepo_packages"] = list(state["monorepo_packages"])
    return tech_ctx


def to_flat_tech_stack(tech_context: Dict[str, Any]) -> Dict[str, str]:
    """Convert a unified ``tech_context`` dict into a flat ``key -> version/label`` dict."""
    if not tech_context:
        return {"project_type": "greenfield"}

    flat: Dict[str, str] = {}
    manifests = tech_context.get("source_manifests") or []
    if "pyproject.toml" in manifests:
        flat["python_manifest"] = "pyproject.toml"
    if "package.json" in manifests and not tech_context.get("versions", {}).get("nodejs"):
        flat["js_manifest"] = "package.json"
    if "pom.xml" in manifests:
        flat["java_build"] = "maven"
    elif "build.gradle.kts" in manifests:
        flat["java_build"] = "gradle (build.gradle.kts)"
    elif "build.gradle" in manifests:
        flat["java_build"] = "gradle (build.gradle)"

    versions = tech_context.get("versions") or {}
    if isinstance(versions, dict):
        for slug, meta in versions.items():
            if not isinstance(meta, dict):
                continue
            val = str(meta.get("declared") or meta.get("version") or "").strip()
            if not val:
                continue
            if slug == "nodejs":
                flat["node"] = val
            elif slug == "spring-boot":
                flat["spring_boot"] = val
            elif slug in ("next.js", "nextjs"):
                flat["next"] = val
            elif slug == "angular":
                flat["@angular/core"] = val
            else:
                flat[slug] = val

    if "go.mod" in manifests and "go" not in flat:
        flat["go"] = "detected"
    if "Cargo.toml" in manifests and "rust" not in flat:
        ed = next(
            (
                c.replace("Rust ", "")
                for c in (tech_context.get("conventions") or [])
                if c.startswith("Rust edition ")
            ),
            "detected",
        )
        flat["rust"] = ed

    if not flat and tech_context.get("language"):
        flat[normalize_tech_key(str(tech_context["language"]))] = "detected"
    if not flat:
        flat["project_type"] = "greenfield"
    return flat


def get_repo_tech_path(repo_path: str) -> Path:
    """Return the workspace metadata path ``<repo>/.maca/repo-tech.md``."""
    return Path(os.path.realpath(os.path.abspath(repo_path))) / ".maca" / REPO_TECH_FILENAME


def _compute_manifest_mtimes(scan_root: Path, source_manifests: Iterable[str]) -> Dict[str, int]:
    mtimes: Dict[str, int] = {}
    for rel in source_manifests:
        candidate = scan_root / rel
        if not _is_contained(scan_root, candidate):
            continue
        try:
            real_candidate = candidate.resolve()
            if real_candidate.is_file():
                mtimes[rel] = real_candidate.stat().st_mtime_ns
        except OSError:
            continue
    return mtimes


def render_repo_tech_markdown(
    tech_context: Dict[str, Any],
    manifest_mtimes: Optional[Dict[str, int]] = None,
) -> str:
    """Render human-readable ``.maca/repo-tech.md`` with an embedded machine-readable JSON block."""
    lines: List[str] = ["# Repository Tech Stack", ""]
    mode = "greenfield" if tech_context.get("is_greenfield") else "existing repository (brownfield)"
    lines.append(f"- **Project Mode:** {mode}")
    for label, key in (
        ("Language", "language"),
        ("Language Version", "language_version"),
        ("Framework", "framework"),
        ("Framework Version", "framework_version"),
        ("Build Tool", "build_tool"),
        ("Build Tool Version", "build_tool_version"),
        ("Build Wrapper", "build_wrapper"),
        ("Package Manager", "package_manager"),
        ("Bundler", "bundler"),
        ("Test Framework", "test_framework"),
    ):
        val = tech_context.get(key)
        if isinstance(val, str) and val.strip():
            lines.append(f"- **{label}:** {val.strip()}")

    for label, key in (
        ("Languages", "languages"),
        ("Frameworks", "frameworks"),
        ("Test Frameworks", "test_frameworks"),
        ("Linters / Type-Checkers", "linters"),
        ("Conventions", "conventions"),
        ("Monorepo Packages", "monorepo_packages"),
        ("Source Manifests", "source_manifests"),
    ):
        vals = tech_context.get(key)
        if isinstance(vals, list) and vals:
            lines.append(f"- **{label}:** " + ", ".join(str(v) for v in vals))

    versions = tech_context.get("versions")
    if isinstance(versions, dict) and versions:
        lines.extend(["", "## Detected & Pinned Versions", ""])
        for slug, meta in sorted(versions.items()):
            if not isinstance(meta, dict):
                continue
            ver = str(meta.get("version") or meta.get("declared") or "").strip()
            src = str(meta.get("source") or "").strip()
            pinned = " (pinned)" if meta.get("pinned") == "true" else ""
            if ver:
                src_note = f" — `{src}`" if src else ""
                lines.append(f"- `{slug}`: `{ver}`{pinned}{src_note}")

    payload = {
        "tech_context": tech_context,
        "manifest_mtimes": manifest_mtimes or {},
    }
    lines.extend(
        [
            "",
            _REPO_TECH_JSON_MARKER,
            json.dumps(payload, indent=2, sort_keys=True),
            _REPO_TECH_JSON_END,
            "",
        ]
    )
    return "\n".join(lines)


def _parse_repo_tech_markdown(content: str) -> Optional[Dict[str, Any]]:
    start = content.find(_REPO_TECH_JSON_MARKER)
    if start == -1:
        return None
    body_start = start + len(_REPO_TECH_JSON_MARKER)
    end = content.find(_REPO_TECH_JSON_END, body_start)
    if end == -1:
        return None
    raw_json = content[body_start:end].strip()
    try:
        parsed = json.loads(raw_json)
    except ValueError:
        return None
    if isinstance(parsed, dict) and isinstance(parsed.get("tech_context"), dict):
        return parsed
    return None


def load_cached_repo_tech(repo_path: str) -> Optional[Dict[str, Any]]:
    """Load cached ``tech_context`` from ``.maca/repo-tech.md`` if manifests are still unchanged."""
    scan_root = _resolve_scan_root(repo_path)
    if scan_root is None:
        return None
    target = scan_root / ".maca" / REPO_TECH_FILENAME
    if not target.is_file():
        return None
    try:
        content = target.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    parsed = _parse_repo_tech_markdown(content)
    if parsed is None:
        return None
    tech_context = parsed.get("tech_context")
    saved_mtimes = parsed.get("manifest_mtimes")
    if not isinstance(tech_context, dict) or not tech_context:
        return None

    if isinstance(saved_mtimes, dict) and saved_mtimes:
        for rel, expected_mtime in saved_mtimes.items():
            candidate = scan_root / str(rel)
            if not _is_contained(scan_root, candidate):
                return None
            try:
                real_candidate = candidate.resolve()
                if not real_candidate.is_file():
                    return None
                if real_candidate.stat().st_mtime_ns != int(expected_mtime):
                    return None
            except (OSError, ValueError, TypeError):
                return None

    return dict(tech_context)


def save_repo_tech_metadata(
    repo_path: str,
    tech_context: Dict[str, Any],
) -> Optional[Path]:
    """Atomically persist discovered ``tech_context`` to ``<repo>/.maca/repo-tech.md``."""
    if config.SANDBOX_READ_ONLY or not tech_context:
        return None
    scan_root = _resolve_scan_root(repo_path)
    if scan_root is None:
        return None

    target = scan_root / ".maca" / REPO_TECH_FILENAME
    mtimes = _compute_manifest_mtimes(scan_root, tech_context.get("source_manifests") or [])
    markdown = render_repo_tech_markdown(tech_context, manifest_mtimes=mtimes)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".repo-tech-",
            suffix=".tmp",
            dir=str(target.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(markdown)
            os.replace(tmp_name, target)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return target
    except OSError:
        return None


def load_or_discover_repo_tech_stack(
    repo_path: str,
    allowed_directory: Optional[str] = None,
    *,
    refresh: bool = False,
) -> Dict[str, Any]:
    """Return cached ``.maca/repo-tech.md`` tech stack or discover and persist it.

    Scoped subdirectory scans (``allowed_directory`` != ``"."``) run live without
    reading or overwriting the root workspace's ``.maca/repo-tech.md``.
    """
    is_root_scope = not allowed_directory or allowed_directory.strip() in ("", ".")
    if is_root_scope and not refresh:
        cached = load_cached_repo_tech(repo_path)
        if cached is not None:
            return cached

    discovered = discover_brownfield_tech_stack(repo_path, allowed_directory=allowed_directory)
    if discovered and is_root_scope:
        save_repo_tech_metadata(repo_path, discovered)
    return discovered
