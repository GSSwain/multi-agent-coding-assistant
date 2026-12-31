"""Agentic, sandboxed brownfield repository tech-stack discovery and ``.swainiti/repo-tech.md`` cache.

Discovery is model-driven by default (``TechDiscoveryAgent``):
1. Collects a lightweight, bounded, sandbox-contained snapshot of the workspace:
   file extensions and counts, top-level files/directories, nested build/config
   paths, and bounded excerpts of project guidance docs (``AGENTS.md``,
   ``AGENTS.override.md``, ``CLAUDE.md``, ``GEMINI.md``, ``README.md``,
   ``CONTRIBUTING.md``).
2. Prompts the active model to identify the **primary** language, frameworks,
   build/dependency system, test/lint tooling, conventions, and run commands.
   In Turn 1 the agent may request up to 4 workspace files (e.g. dependency
   manifests or lockfiles) via ``{"need_files": [...]}``; those files are read
   safely within sandbox boundaries and fed back in Turn 2.
3. Persists the result to ``<repo>/.swainiti/repo-tech.md`` (human-readable Markdown
   plus embedded JSON and manifest/doc mtimes) so subsequent prompts reuse it
   without rediscovery unless inspected files change.

When running offline/mocked or if model output cannot be parsed, falls back
cleanly to a compact deterministic manifest/extension inspector.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from swainiti import swainiti_config as config
from swainiti.agents.base import BaseAgent, apply_grounding_policy
from swainiti.knowledge_store import normalize_tech_key

REPO_TECH_FILENAME = "repo-tech.md"
_REPO_TECH_JSON_MARKER = "<!-- swainiti-repo-tech-json"
_REPO_TECH_JSON_END = "-->"

_MAX_MANIFEST_BYTES = 64 * 1024
_MAX_LOCKFILE_BYTES = 512 * 1024
_MAX_AGENT_FILE_BYTES = 12 * 1024
_MAX_AGENT_NEED_FILES = 4
_MAX_DOC_EXCERPT_CHARS = 2000
_MAX_TOTAL_DOC_CHARS = 6000
_MAX_SCAN_DEPTH = 2
_MAX_SCAN_FILES = 400

_GUIDANCE_DOC_NAMES = (
    "AGENTS.md",
    "AGENTS.override.md",
    "CLAUDE.md",
    "GEMINI.md",
    "README.md",
    "CONTRIBUTING.md",
)

_IGNORED_DIRS: Set[str] = {
    ".git",
    ".hg",
    ".svn",
    ".swainiti",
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

_CONFIG_HINT_NAMES: Set[str] = {
    "pyproject.toml",
    "requirements.txt",
    "requirements-dev.txt",
    "pipfile",
    "uv.lock",
    "poetry.lock",
    "package.json",
    "tsconfig.json",
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "bun.lock",
    "bun.lockb",
    "pnpm-workspace.yaml",
    "deno.json",
    "deno.jsonc",
    "pom.xml",
    "build.gradle",
    "build.gradle.kts",
    "settings.gradle",
    "settings.gradle.kts",
    "libs.versions.toml",
    "gradle-wrapper.properties",
    "maven-wrapper.properties",
    "gradlew",
    "mvnw",
    "go.mod",
    "go.work",
    "cargo.toml",
    "cargo.lock",
    "rust-toolchain.toml",
    "global.json",
    "gemfile",
    "composer.json",
    "mix.exs",
    "pubspec.yaml",
    "package.swift",
    "makefile",
    "cmakelists.txt",
    "dockerfile",
    ".golangci.yml",
    ".golangci.yaml",
    ".python-version",
    ".node-version",
    ".nvmrc",
    ".java-version",
    ".sdkmanrc",
    ".ruby-version",
}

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
    ".c": "C",
    ".cpp": "C++",
    ".h": "C/C++",
}

_FALLBACK_PY_FRAMEWORKS = (
    ("fastapi", "FastAPI", "fastapi"),
    ("django", "Django", "django"),
    ("flask", "Flask", "flask"),
    ("litestar", "Litestar", "litestar"),
)
_FALLBACK_JS_FRAMEWORKS = (
    ("next", "Next.js", "nextjs"),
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
_FALLBACK_GO_FRAMEWORKS = (
    ("github.com/gin-gonic/gin", "Gin", "gin"),
    ("github.com/labstack/echo", "Echo", "echo"),
    ("github.com/gofiber/fiber", "Fiber", "fiber"),
    ("github.com/go-chi/chi", "Chi", "chi"),
)
_FALLBACK_RUST_FRAMEWORKS = (
    ("axum", "Axum", "axum"),
    ("actix-web", "Actix Web", "actix-web"),
    ("rocket", "Rocket", "rocket"),
)
_FRAMEWORK_LANG_MAP: Dict[str, Tuple[str, ...]] = {
    "FastAPI": ("Python",),
    "Django": ("Python",),
    "Flask": ("Python",),
    "Litestar": ("Python",),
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


# ---------------------------------------------------------------------------
# Sandbox & bounded filesystem helpers
# ---------------------------------------------------------------------------


def _resolve_scan_root(repo_path: str, allowed_directory: Optional[str] = None) -> Optional[Path]:
    """Return the realpath scan boundary confined inside ``repo_path`` and ``allowed_directory``."""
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
    return candidate if candidate.is_dir() else None


def _is_contained(scan_root: Path, candidate: Path) -> bool:
    try:
        real_candidate = candidate.resolve()
        return os.path.commonpath([str(scan_root), str(real_candidate)]) == str(scan_root)
    except (OSError, ValueError):
        return False


def _safe_read_file(
    scan_root: Path, rel_path: str, max_bytes: int = _MAX_MANIFEST_BYTES
) -> Optional[str]:
    """Read up to ``max_bytes`` of a contained file with normalized LF line endings."""
    clean = (rel_path or "").strip().replace("\\", "/")
    if not clean or clean.startswith(("/", "//")) or (len(clean) >= 2 and clean[1] == ":"):
        return None
    candidate = scan_root / clean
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
    text = (raw or "").strip()
    if not text:
        return ""
    match = re.search(r"(\d+(?:\.\d+){0,3}(?:[-+][A-Za-z0-9.\-]+)?)", text)
    return match.group(1) if match else text


def _append_unique(items: List[str], value: str) -> None:
    clean = (value or "").strip()
    if clean and clean not in items:
        items.append(clean)


def _is_mock_client(client: Any) -> bool:
    return (
        client is None or hasattr(client, "mock_calls") or "mock" in type(client).__name__.lower()
    )


def _extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    cleaned = (raw_text or "").strip()
    if not cleaned:
        return None
    if "```" in cleaned:
        fenced = re.findall(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL)
        if fenced:
            cleaned = fenced[0].strip()
    candidates = [cleaned]
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        candidates.append(match.group(0))
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            continue
    return None


# ---------------------------------------------------------------------------
# Workspace emptiness & generic snapshot collection (zero framework hardcoding)
# ---------------------------------------------------------------------------


def is_workspace_empty(repo_path: str, allowed_directory: Optional[str] = None) -> bool:
    """Return True when ``repo_path`` / ``allowed_directory`` contains no project files."""
    scan_root = _resolve_scan_root(repo_path, allowed_directory=allowed_directory)
    if scan_root is None:
        return True
    try:
        for entry in scan_root.iterdir():
            name = entry.name
            if name in _IGNORED_DIRS:
                continue
            if not _is_contained(scan_root, entry):
                continue
            if entry.is_file():
                return False
            if entry.is_dir() and not name.startswith("."):
                for _root, dirs, files in os.walk(entry):
                    dirs[:] = [d for d in dirs if d not in _IGNORED_DIRS and not d.startswith(".")]
                    if any(not f.startswith(".") for f in files):
                        return False
    except OSError:
        return True
    return True


def _read_guidance_excerpts(scan_root: Path, doc_candidates: Dict[str, str]) -> Dict[str, str]:
    doc_excerpts: Dict[str, str] = {}
    total_doc_chars = 0
    for doc_label in _GUIDANCE_DOC_NAMES:
        actual_name = doc_candidates.get(doc_label)
        if not actual_name or total_doc_chars >= _MAX_TOTAL_DOC_CHARS:
            continue
        text = _safe_read_file(scan_root, actual_name, max_bytes=_MAX_DOC_EXCERPT_CHARS * 2)
        if not text or not text.strip():
            continue
        remaining = _MAX_TOTAL_DOC_CHARS - total_doc_chars
        excerpt = text.strip()[: min(_MAX_DOC_EXCERPT_CHARS, remaining)]
        doc_excerpts[actual_name] = excerpt
        total_doc_chars += len(excerpt)
    return doc_excerpts


def collect_repo_snapshot(
    repo_path: str, allowed_directory: Optional[str] = None
) -> Dict[str, Any]:
    """Collect a bounded, sandbox-safe overview of file types, build files, and guidance docs."""
    scan_root = _resolve_scan_root(repo_path, allowed_directory=allowed_directory)
    if scan_root is None:
        return {
            "is_empty": True,
            "file_type_counts": {},
            "top_level_entries": [],
            "config_files": [],
            "doc_excerpts": {},
        }

    top_level_entries: List[str] = []
    doc_candidates: Dict[str, str] = {}
    guidance_by_lower = {name.lower(): name for name in _GUIDANCE_DOC_NAMES}
    try:
        for entry in sorted(scan_root.iterdir(), key=lambda p: p.name.lower()):
            if entry.name in _IGNORED_DIRS or not _is_contained(scan_root, entry):
                continue
            if entry.is_dir():
                if not entry.name.startswith(".") or entry.name == ".mvn":
                    top_level_entries.append(f"{entry.name}/")
            elif entry.is_file():
                top_level_entries.append(entry.name)
                doc_label = guidance_by_lower.get(entry.name.lower())
                if doc_label and doc_label not in doc_candidates:
                    doc_candidates[doc_label] = entry.name
    except OSError:
        pass

    ext_counts: Dict[str, int] = {}
    config_files: List[str] = []
    total_files = 0

    for root, dirs, files in os.walk(scan_root):
        rel_root = Path(root).relative_to(scan_root)
        depth = len(rel_root.parts)
        dirs[:] = [
            d
            for d in sorted(dirs)
            if d not in _IGNORED_DIRS
            and (not d.startswith(".") or d == ".mvn")
            and depth < _MAX_SCAN_DEPTH
            and _is_contained(scan_root, Path(root) / d)
        ]
        for fname in sorted(files):
            fpath = Path(root) / fname
            if not _is_contained(scan_root, fpath):
                continue
            rel_posix = fpath.relative_to(scan_root).as_posix()
            fname_l = fname.lower()
            is_config = fname_l in _CONFIG_HINT_NAMES or fname_l.endswith(".csproj")
            if fname.startswith(".") and not is_config:
                continue
            total_files += 1
            if total_files > _MAX_SCAN_FILES:
                break
            if is_config and len(config_files) < 25:
                _append_unique(config_files, rel_posix)
            suffix = fpath.suffix.lower()
            if suffix:
                ext_counts[suffix] = ext_counts.get(suffix, 0) + 1
        if total_files > _MAX_SCAN_FILES:
            break

    top_exts = dict(sorted(ext_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:15])
    return {
        "is_empty": total_files == 0,
        "file_type_counts": top_exts,
        "top_level_entries": top_level_entries[:40],
        "config_files": config_files,
        "doc_excerpts": _read_guidance_excerpts(scan_root, doc_candidates),
    }


# ---------------------------------------------------------------------------
# Agentic TechDiscoveryAgent (2-turn snapshot + on-demand dependency inspection)
# ---------------------------------------------------------------------------


def _merge_primary_and_list(primary: Any, raw_items: Any) -> Tuple[str, List[str]]:
    first = str(primary or "").strip()
    items: List[str] = []
    if first:
        _append_unique(items, first)
    if isinstance(raw_items, list):
        for item in raw_items:
            if isinstance(item, str):
                _append_unique(items, item)
    if not first and items:
        first = items[0]
    return first, items


def _normalize_agent_versions(
    raw_versions: Any,
    language: str,
    lang_ver: str,
    framework: str,
    fw_ver: str,
) -> Dict[str, Dict[str, str]]:
    versions: Dict[str, Dict[str, str]] = {}
    if isinstance(raw_versions, dict):
        for k, v in list(raw_versions.items())[:12]:
            slug = normalize_tech_key(str(k))
            if not slug:
                continue
            if isinstance(v, dict):
                ver_s = _extract_concrete_version(str(v.get("version") or v.get("declared") or ""))
                decl_s = str(v.get("declared") or v.get("version") or "").strip()
                if not ver_s and not decl_s:
                    continue
                entry: Dict[str, str] = {}
                if ver_s:
                    entry["version"] = ver_s
                if decl_s:
                    entry["declared"] = decl_s
                if v.get("source"):
                    entry["source"] = str(v["source"]).strip()
                if str(v.get("pinned", "")).lower() in ("true", "1", "yes"):
                    entry["pinned"] = "true"
                versions[slug] = entry
            elif isinstance(v, str) and v.strip():
                ver_s = _extract_concrete_version(v)
                versions[slug] = {"version": ver_s or v.strip(), "declared": v.strip()}

    for name, ver in ((language, lang_ver), (framework, fw_ver)):
        slug = normalize_tech_key(name) if name else ""
        if slug and ver and slug not in versions:
            versions[slug] = {
                "version": _extract_concrete_version(ver) or ver,
                "declared": ver,
            }
    return versions


def _normalize_agent_tech_context(
    raw: Dict[str, Any],
    *,
    inspected_files: List[str],
    doc_files: List[str],
) -> Optional[Dict[str, Any]]:
    """Normalize LLM JSON output into the canonical ``TaskContext.tech_context`` schema."""
    language, languages = _merge_primary_and_list(raw.get("language"), raw.get("languages"))
    framework, frameworks = _merge_primary_and_list(raw.get("framework"), raw.get("frameworks"))

    if not language and not framework and not raw.get("build_tool"):
        return None

    def _str_list(key: str, cap: int) -> List[str]:
        val = raw.get(key)
        if not isinstance(val, list):
            return []
        out: List[str] = []
        for item in val:
            if isinstance(item, str):
                _append_unique(out, item)
                if len(out) >= cap:
                    break
        return out

    lang_ver = str(raw.get("language_version") or "").strip()
    fw_ver = str(raw.get("framework_version") or "").strip()
    versions = _normalize_agent_versions(raw.get("versions"), language, lang_ver, framework, fw_ver)

    test_frameworks = _str_list("test_frameworks", 4)
    test_framework = str(raw.get("test_framework") or "").strip()
    if test_framework and test_framework not in test_frameworks:
        test_frameworks.insert(0, test_framework)
    elif not test_framework and test_frameworks:
        test_framework = test_frameworks[0]

    manifests = _str_list("source_manifests", 12)
    for f in inspected_files + doc_files:
        _append_unique(manifests, f)

    tech_ctx: Dict[str, Any] = {
        "is_greenfield": False,
        "discovered_by": "agent",
        "language": language,
        "languages": languages[:3],
        "language_version": lang_ver,
        "framework": framework,
        "frameworks": frameworks[:3],
        "framework_version": fw_ver,
        "build_tool": str(raw.get("build_tool") or "").strip(),
        "build_tool_version": str(raw.get("build_tool_version") or "").strip(),
        "build_wrapper": str(raw.get("build_wrapper") or "").strip(),
        "package_manager": str(raw.get("package_manager") or "").strip(),
        "bundler": str(raw.get("bundler") or "").strip(),
        "test_framework": test_framework,
        "test_frameworks": test_frameworks[:3],
        "linters": _str_list("linters", 6),
        "conventions": _str_list("conventions", 6),
        "source_manifests": manifests[:12],
        "versions": versions,
    }
    monorepo = _str_list("monorepo_packages", 10)
    if monorepo:
        tech_ctx["monorepo_packages"] = monorepo
    run_cmds = _str_list("run_commands", 6)
    if run_cmds:
        tech_ctx["run_commands"] = run_cmds
    return tech_ctx


class TechDiscoveryAgent(BaseAgent):
    """Agentic repository tech-stack discoverer using workspace snapshots & on-demand file reads."""

    def __init__(
        self,
        model_client: Any,
        repo_path: str = ".",
        allowed_directory: Optional[str] = None,
    ):
        super().__init__(
            "TechDiscovery",
            model_client,
            repo_path=repo_path,
            allowed_directory=allowed_directory,
        )

    def _build_system_instruction(self, *args: Any, **kwargs: Any) -> str:
        allow_file_request = bool(kwargs.get("allow_file_request", True))
        need_files_rule = (
            "OPTION A — Request dependency/build files first (recommended when dependency manifests "
            "or lockfiles exist so you can confirm exact frameworks and pinned versions):\n"
            '  {"need_files": ["path/to/manifest", "path/to/lockfile"]}\n'
            f"  (Request at most {_MAX_AGENT_NEED_FILES} workspace-relative files listed in the snapshot.)\n\n"
            "OPTION B — Return the final discovery JSON directly if you already have enough evidence:\n"
            if allow_file_request
            else "Return ONLY the final discovery JSON object (do NOT return need_files):\n"
        )
        return apply_grounding_policy(
            "You are Swainiti's Repository Tech Discovery Agent.\n"
            "Analyze the workspace snapshot (file extensions & counts, build/config files, "
            "and project documentation such as AGENTS.md, CLAUDE.md, GEMINI.md, README.md) to determine "
            "the repository's PRIMARY technology stack and frameworks.\n\n"
            "RULES:\n"
            "1. Focus on the PRIMARY language and PRIMARY application framework(s) — ignore minor "
            "helper scripts or low-level transitive utility libraries.\n"
            "2. Strict Version Fidelity: report ONLY versions actually declared/pinned in the "
            "repository's files — NEVER guess or upgrade to newer versions.\n"
            "3. Extract build/run/test commands when documented in AGENTS.md/CLAUDE.md/GEMINI.md/README.md.\n"
            "4. Respond strictly with valid JSON — no prose outside JSON.\n\n"
            f"{need_files_rule}"
            "{\n"
            '  "language": "Primary language",\n'
            '  "language_version": "Detected/pinned runtime version or empty string",\n'
            '  "languages": ["Primary"],\n'
            '  "framework": "Primary framework or empty string",\n'
            '  "framework_version": "Pinned or declared framework version or empty string",\n'
            '  "frameworks": ["Primary framework"],\n'
            '  "build_tool": "Build tool",\n'
            '  "build_tool_version": "Pinned build tool/wrapper version or empty string",\n'
            '  "build_wrapper": "gradlew / mvnw / empty string",\n'
            '  "package_manager": "uv / poetry / npm / pnpm / yarn / maven / gradle / cargo / etc.",\n'
            '  "bundler": "Vite / Webpack / empty string",\n'
            '  "test_framework": "Primary test framework",\n'
            '  "test_frameworks": ["pytest"],\n'
            '  "linters": ["ruff", "mypy"],\n'
            '  "conventions": ["src/ layout"],\n'
            '  "monorepo_packages": [],\n'
            '  "run_commands": ["uv run poe check"],\n'
            '  "source_manifests": ["pyproject.toml"],\n'
            '  "versions": {\n'
            '    "python": {"version": "3.11", "declared": ">=3.11", "source": "pyproject.toml"}\n'
            "  }\n"
            "}"
        )

    def _build_prompt(
        self,
        snapshot: Dict[str, Any],
        fetched_files: Optional[Dict[str, str]] = None,
        *args: Any,
        **kwargs: Any,
    ) -> str:
        ext_summary = ", ".join(
            f"{ext}: {cnt}" for ext, cnt in (snapshot.get("file_type_counts") or {}).items()
        )
        top_entries = ", ".join(snapshot.get("top_level_entries") or [])
        config_files = ", ".join(snapshot.get("config_files") or [])

        sections = [
            f"File Types & Counts:\n{ext_summary or 'none'}",
            f"Top-Level Workspace Entries:\n{top_entries or 'none'}",
            f"Detected Build / Dependency / Config Files:\n{config_files or 'none'}",
        ]
        doc_excerpts = snapshot.get("doc_excerpts") or {}
        if doc_excerpts:
            doc_blocks = [
                f"--- {name} ---\n{excerpt}" for name, excerpt in doc_excerpts.items() if excerpt
            ]
            if doc_blocks:
                sections.append("Project Guidance Documentation:\n" + "\n\n".join(doc_blocks))

        if fetched_files:
            file_blocks = [
                f"--- FILE: {path} ---\n{content}"
                for path, content in fetched_files.items()
                if content
            ]
            if file_blocks:
                sections.append(
                    "Requested Dependency & Build File Contents:\n" + "\n\n".join(file_blocks)
                )

        return "\n\n".join(sections)

    def discover(self, snapshot: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """Run 1-or-2-turn agentic discovery over ``repo_path`` / ``allowed_directory``."""
        snap = (
            snapshot
            if snapshot is not None
            else collect_repo_snapshot(self.repo_path, allowed_directory=self.allowed_directory)
        )
        if snap.get("is_empty"):
            return {}

        scan_root = _resolve_scan_root(self.repo_path, allowed_directory=self.allowed_directory)
        if scan_root is None:
            return None

        doc_files = list((snap.get("doc_excerpts") or {}).keys())
        inspected_files: List[str] = []

        # Turn 1: send snapshot; model can request up to 4 dependency/build files or finish
        try:
            raw_turn1 = self._generate(
                self._build_prompt(snap),
                self._build_system_instruction(allow_file_request=True),
            )
        except Exception:
            return None

        parsed = _extract_json_object(raw_turn1)
        if not isinstance(parsed, dict):
            return None

        requested = parsed.get("need_files")
        if isinstance(requested, list) and requested:
            fetched_files: Dict[str, str] = {}
            for item in requested[:_MAX_AGENT_NEED_FILES]:
                if not isinstance(item, str):
                    continue
                rel = item.strip().replace("\\", "/")
                content = _safe_read_file(scan_root, rel, max_bytes=_MAX_AGENT_FILE_BYTES)
                if content is not None:
                    fetched_files[rel] = content
                    _append_unique(inspected_files, rel)

            if fetched_files:
                try:
                    raw_turn2 = self._generate(
                        self._build_prompt(snap, fetched_files=fetched_files),
                        self._build_system_instruction(allow_file_request=False),
                    )
                except Exception:
                    return None
                parsed = _extract_json_object(raw_turn2)
                if not isinstance(parsed, dict):
                    return None

        return _normalize_agent_tech_context(
            parsed,
            inspected_files=inspected_files,
            doc_files=doc_files,
        )


# ---------------------------------------------------------------------------
# Compact deterministic static fallback (used when LLM discovery is unavailable)
# ---------------------------------------------------------------------------


def _record_version(
    versions: Dict[str, Dict[str, str]],
    tech_key: str,
    *,
    version: str = "",
    declared: str = "",
    source: str = "",
    pinned: bool = False,
) -> None:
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
    if pinned or existing.get("pinned") != "true":
        if clean_ver:
            existing["version"] = clean_ver
        if source:
            existing["source"] = source
        if pinned:
            existing["pinned"] = "true"
    if clean_decl and not existing.get("declared"):
        existing["declared"] = clean_decl
    versions[norm] = existing


def _parse_toml_lock(text: str, wanted: Set[str]) -> Dict[str, str]:
    found: Dict[str, str] = {}
    wanted_l = {w.lower() for w in wanted}
    for m in re.finditer(
        r'\[\[package\]\][^\[]*?name\s*=\s*"([^"]+)"[^\[]*?version\s*=\s*"([^"]+)"',
        text,
        re.DOTALL,
    ):
        name = m.group(1).strip().lower()
        if name in wanted_l and name not in found:
            found[name] = m.group(2).strip()
    return found


def _parse_js_lock(scan_root: Path, wanted: Set[str]) -> Tuple[Dict[str, str], str, str]:
    """Return ``(locked_versions, lock_source, package_manager)``."""
    if _safe_exists(scan_root, "pnpm-lock.yaml"):
        text = _safe_read_file(scan_root, "pnpm-lock.yaml", max_bytes=_MAX_LOCKFILE_BYTES) or ""
        found: Dict[str, str] = {}
        for pkg in wanted:
            m = re.search(
                r"(?:^|[\s/'\"])" + re.escape(pkg) + r"@(\d+(?:\.\d+){1,3}(?:-[A-Za-z0-9.\-]+)?)",
                text,
            )
            if m:
                found[pkg] = m.group(1).strip()
        return found, "pnpm-lock.yaml", "pnpm"
    if _safe_exists(scan_root, "yarn.lock"):
        text = _safe_read_file(scan_root, "yarn.lock", max_bytes=_MAX_LOCKFILE_BYTES) or ""
        found = {}
        for pkg in wanted:
            m = re.search(
                r'(?:^|\n)"?'
                + re.escape(pkg)
                + r'@[^"\n:]+"?[^\n]*:\n\s+version[:\s]+"?([^"\s\n]+)"?',
                text,
            )
            if m:
                found[pkg] = m.group(1).strip()
        return found, "yarn.lock", "yarn"
    if _safe_exists(scan_root, "package-lock.json"):
        text = _safe_read_file(scan_root, "package-lock.json", max_bytes=_MAX_LOCKFILE_BYTES) or ""
        found = {}
        try:
            data = json.loads(text)
        except ValueError:
            data = None
        if isinstance(data, dict):
            raw_pkgs = data.get("packages")
            raw_deps = data.get("dependencies")
            pkgs: Dict[str, Any] = raw_pkgs if isinstance(raw_pkgs, dict) else {}
            deps: Dict[str, Any] = raw_deps if isinstance(raw_deps, dict) else {}
            for pkg in wanted:
                e = pkgs.get(f"node_modules/{pkg}") or deps.get(pkg)
                if isinstance(e, dict) and e.get("version"):
                    found[pkg] = str(e["version"]).strip()
        return found, "package-lock.json", "npm"
    if _safe_exists(scan_root, "bun.lock") or _safe_exists(scan_root, "bun.lockb"):
        lf = "bun.lock" if _safe_exists(scan_root, "bun.lock") else "bun.lockb"
        return {}, lf, "bun"
    return {}, "", ""


@dataclass
class _StaticDiscoveryState:
    langs: List[str] = field(default_factory=list)
    fws: List[str] = field(default_factory=list)
    build_tools: List[str] = field(default_factory=list)
    pkg_mgrs: List[str] = field(default_factory=list)
    bundlers: List[str] = field(default_factory=list)
    test_fws: List[str] = field(default_factory=list)
    linters: List[str] = field(default_factory=list)
    conventions: List[str] = field(default_factory=list)
    manifests: List[str] = field(default_factory=list)
    monorepo: List[str] = field(default_factory=list)
    versions: Dict[str, Dict[str, str]] = field(default_factory=dict)
    build_tool_version: str = ""
    build_wrapper: str = ""


def _parse_python_manifest_deps(
    pyproject: Optional[str], req_txt: Optional[str], state: _StaticDiscoveryState
) -> Dict[str, str]:
    py_deps: Dict[str, str] = {}
    if pyproject:
        _append_unique(state.manifests, "pyproject.toml")
        try:
            parsed_py = tomllib.loads(pyproject)
        except Exception:
            parsed_py = {}
        req_py = str(
            (parsed_py.get("project") or {}).get("requires-python")
            or parsed_py.get("requires-python")
            or ""
        ).strip()
        if req_py:
            _record_version(state.versions, "python", declared=req_py, source="pyproject.toml")
        raw_dep_lists: List[Any] = list((parsed_py.get("project") or {}).get("dependencies") or [])
        for grp in (parsed_py.get("dependency-groups") or {}).values():
            if isinstance(grp, list):
                raw_dep_lists.extend(grp)
        for item in raw_dep_lists:
            m = re.match(
                r"^([A-Za-z0-9_.\-]+)(?:\[[^\]]+\])?\s*(.*)$", str(item).split(";")[0].strip()
            )
            if m:
                py_deps.setdefault(m.group(1).lower().replace("_", "-"), m.group(2).strip())
        tools = parsed_py.get("tool") or {}
        for linter_name in ("ruff", "mypy", "bandit", "flake8", "black"):
            if linter_name in tools or linter_name in py_deps:
                _append_unique(state.linters, linter_name)
        if "pytest" in tools or "pytest" in py_deps:
            _append_unique(state.test_fws, "pytest")

    if req_txt:
        _append_unique(state.manifests, "requirements.txt")
        for ln in req_txt.splitlines():
            ln = ln.strip()
            if ln and not ln.startswith("#"):
                m = re.match(r"^([A-Za-z0-9_.\-]+)\s*(.*)$", ln.split(";")[0])
                if m:
                    py_deps.setdefault(m.group(1).lower().replace("_", "-"), m.group(2).strip())
    return py_deps


def _detect_python_stack(scan_root: Path, state: _StaticDiscoveryState) -> None:
    pyproject = _safe_read_file(scan_root, "pyproject.toml")
    req_txt = _safe_read_file(scan_root, "requirements.txt")
    if not (pyproject or req_txt or _safe_exists(scan_root, ".python-version")):
        return

    _append_unique(state.langs, "Python")
    py_deps = _parse_python_manifest_deps(pyproject, req_txt, state)
    py_lock_vers: Dict[str, str] = {}
    py_lock_src = ""
    for lf, pm in (("uv.lock", "uv"), ("poetry.lock", "poetry")):
        lf_text = _safe_read_file(scan_root, lf, max_bytes=_MAX_LOCKFILE_BYTES)
        if lf_text:
            _append_unique(state.manifests, lf)
            _append_unique(state.pkg_mgrs, pm)
            _append_unique(state.build_tools, pm)
            wanted = {p for p, _, _ in _FALLBACK_PY_FRAMEWORKS} | {"pytest"} | set(py_deps)
            py_lock_vers = _parse_toml_lock(lf_text, wanted)
            py_lock_src = lf
            break
    if not state.pkg_mgrs:
        _append_unique(state.pkg_mgrs, "pip")
    default_src = "pyproject.toml" if pyproject else "requirements.txt"
    for pkg, disp, slug in _FALLBACK_PY_FRAMEWORKS:
        if pkg in py_deps or pkg in py_lock_vers:
            _append_unique(state.fws, disp)
            pv = py_lock_vers.get(pkg, "")
            _record_version(
                state.versions,
                slug,
                version=pv,
                declared=py_deps.get(pkg, pv),
                source=py_lock_src or default_src,
                pinned=bool(pv),
            )
    if _safe_exists(scan_root, "src", is_dir=True):
        _append_unique(state.conventions, "src/ layout")


def _collect_js_workspaces(scan_root: Path, ws: Any, state: _StaticDiscoveryState) -> None:
    if not ws:
        return
    _append_unique(state.conventions, "monorepo workspaces")
    pats = ws if isinstance(ws, list) else (ws.get("packages", []) if isinstance(ws, dict) else [])
    for pat in pats:
        if not (isinstance(pat, str) and pat.endswith("/*")):
            continue
        parent = scan_root / pat[:-2]
        if not (_is_contained(scan_root, parent) and parent.is_dir()):
            continue
        for ch in sorted(parent.iterdir()):
            if ch.is_dir() and ch.name not in _IGNORED_DIRS and _is_contained(scan_root, ch):
                _append_unique(state.monorepo, ch.resolve().relative_to(scan_root).as_posix())


def _detect_js_ts_stack(scan_root: Path, state: _StaticDiscoveryState) -> None:
    pkg_json = _safe_read_file(scan_root, "package.json")
    has_tsconfig = _safe_exists(scan_root, "tsconfig.json")
    if not (pkg_json or has_tsconfig):
        return

    if pkg_json:
        _append_unique(state.manifests, "package.json")
    if has_tsconfig:
        _append_unique(state.manifests, "tsconfig.json")
    try:
        pdata = json.loads(pkg_json) if pkg_json else {}
    except ValueError:
        pdata = {}
    js_deps: Dict[str, str] = {}
    if isinstance(pdata, dict):
        if isinstance(pdata.get("engines"), dict) and pdata["engines"].get("node"):
            _record_version(
                state.versions,
                "nodejs",
                declared=str(pdata["engines"]["node"]),
                source="package.json",
            )
        for sec in ("dependencies", "devDependencies"):
            if isinstance(pdata.get(sec), dict):
                for k, v in pdata[sec].items():
                    js_deps.setdefault(str(k), str(v))
        _collect_js_workspaces(scan_root, pdata.get("workspaces"), state)

    is_ts = has_tsconfig or "typescript" in js_deps
    _append_unique(state.langs, "TypeScript" if is_ts else "JavaScript")
    if is_ts:
        _append_unique(state.conventions, "TypeScript")

    wanted_js = {p for p, _, _ in _FALLBACK_JS_FRAMEWORKS} | {
        "typescript",
        "vite",
        "jest",
        "vitest",
        "@playwright/test",
        "eslint",
    }
    js_lock, js_lock_src, js_pm = _parse_js_lock(scan_root, wanted_js)
    if js_lock_src:
        _append_unique(state.manifests, js_lock_src)
    _append_unique(state.pkg_mgrs, js_pm or "npm")
    ver_source = js_lock_src or "package.json"

    for pkg, disp, slug in _FALLBACK_JS_FRAMEWORKS:
        if pkg in js_deps or pkg in js_lock:
            _append_unique(state.fws, disp)
            pv = js_lock.get(pkg, "")
            _record_version(
                state.versions,
                slug,
                version=pv,
                declared=js_deps.get(pkg, pv),
                source=ver_source,
                pinned=bool(pv),
            )
    for pkg, slug in (("typescript", "typescript"), ("vite", "vite")):
        if pkg in js_deps or pkg in js_lock:
            if pkg == "vite":
                _append_unique(state.bundlers, "Vite")
            pv = js_lock.get(pkg, "")
            _record_version(
                state.versions,
                slug,
                version=pv,
                declared=js_deps.get(pkg, pv),
                source=ver_source,
                pinned=bool(pv),
            )
    for k, nm in (("vitest", "Vitest"), ("jest", "Jest"), ("@playwright/test", "Playwright")):
        if k in js_deps or k in js_lock:
            _append_unique(state.test_fws, nm)
    if "eslint" in js_deps:
        _append_unique(state.linters, "eslint")
    if "Next.js" in state.fws and (
        _safe_exists(scan_root, "app", is_dir=True)
        or _safe_exists(scan_root, "src/app", is_dir=True)
    ):
        _append_unique(state.conventions, "Next.js App Router")


def _detect_maven_stack(scan_root: Path, state: _StaticDiscoveryState) -> None:
    pom_xml = _safe_read_file(scan_root, "pom.xml")
    if not pom_xml:
        return

    _append_unique(state.manifests, "pom.xml")
    _append_unique(state.langs, "Kotlin" if "kotlin-stdlib" in pom_xml else "Java")
    _append_unique(state.build_tools, "Maven")
    _append_unique(state.pkg_mgrs, "maven")
    if _safe_exists(scan_root, "mvnw") or _safe_exists(scan_root, "mvnw.cmd"):
        state.build_wrapper = "mvnw"
    mw = _safe_read_file(scan_root, ".mvn/wrapper/maven-wrapper.properties", max_bytes=4096) or ""
    m_mv = re.search(r"apache-maven-([0-9.]+)", mw)
    if m_mv:
        state.build_tool_version = m_mv.group(1)
    m_jv = re.search(r"<(?:java\.version|maven\.compiler\.release)>\s*([^<\s]+)\s*<", pom_xml)
    if m_jv:
        _record_version(
            state.versions, "java", version=m_jv.group(1), declared=m_jv.group(1), source="pom.xml"
        )
    m_sb = re.search(
        r"spring-boot-(?:starter-parent|dependencies).*?<version>\s*([^<\s]+)\s*</version>",
        pom_xml,
        re.DOTALL,
    )
    if m_sb:
        _append_unique(state.fws, "Spring Boot")
        _record_version(
            state.versions,
            "spring-boot",
            version=m_sb.group(1),
            declared=m_sb.group(1),
            source="pom.xml",
            pinned=True,
        )
    if "junit-jupiter" in pom_xml or "spring-boot-starter-test" in pom_xml:
        _append_unique(state.test_fws, "JUnit 5")
    for mod in re.findall(r"<module>\s*([^<\s]+)\s*</module>", pom_xml)[:10]:
        _append_unique(state.monorepo, mod)


def _detect_gradle_stack(scan_root: Path, state: _StaticDiscoveryState) -> None:
    gradle_kts = _safe_read_file(scan_root, "build.gradle.kts")
    gradle_groovy = _safe_read_file(scan_root, "build.gradle")
    g_file = "build.gradle.kts" if gradle_kts else ("build.gradle" if gradle_groovy else "")
    g_text = gradle_kts or gradle_groovy
    if not (g_text and g_file):
        return

    _append_unique(state.manifests, g_file)
    _append_unique(
        state.langs,
        "Kotlin" if ("kotlin(" in g_text or "org.jetbrains.kotlin" in g_text) else "Java",
    )
    _append_unique(
        state.build_tools,
        "Gradle (Kotlin DSL)" if g_file.endswith(".kts") else "Gradle (Groovy DSL)",
    )
    _append_unique(state.pkg_mgrs, "gradle")
    if _safe_exists(scan_root, "gradlew") or _safe_exists(scan_root, "gradlew.bat"):
        state.build_wrapper = "gradlew"
    gw = (
        _safe_read_file(scan_root, "gradle/wrapper/gradle-wrapper.properties", max_bytes=4096) or ""
    )
    m_gv = re.search(r"gradle-([0-9.]+)-(?:bin|all)\.zip", gw)
    if m_gv:
        state.build_tool_version = m_gv.group(1)
    libs_toml = _safe_read_file(scan_root, "gradle/libs.versions.toml") or ""
    if libs_toml:
        _append_unique(state.manifests, "gradle/libs.versions.toml")
    m_sb = re.search(
        r'org\.springframework\.boot["\']?\s*(?:version|\s)\s*["\']([^"\']+)["\']', g_text
    )
    sb_v = m_sb.group(1) if m_sb else ""
    if not sb_v and libs_toml:
        m_cat = re.search(r'spring[-_]?boot\s*=\s*"([^"]+)"', libs_toml, re.IGNORECASE)
        if m_cat:
            sb_v = m_cat.group(1)
    if sb_v:
        _append_unique(state.fws, "Spring Boot")
        _record_version(
            state.versions,
            "spring-boot",
            version=sb_v,
            declared=sb_v,
            source=g_file if m_sb else "gradle/libs.versions.toml",
            pinned=True,
        )
    if "useJUnitPlatform" in g_text or "junit-jupiter" in g_text:
        _append_unique(state.test_fws, "JUnit 5")


def _detect_go_stack(scan_root: Path, state: _StaticDiscoveryState) -> None:
    go_mod = _safe_read_file(scan_root, "go.mod")
    if not go_mod:
        return

    _append_unique(state.manifests, "go.mod")
    _append_unique(state.langs, "Go")
    _append_unique(state.build_tools, "Go Modules")
    _append_unique(state.pkg_mgrs, "go")
    _append_unique(state.test_fws, "go test")
    m_go = re.search(r"^go\s+([0-9.]+)", go_mod, re.MULTILINE)
    if m_go:
        _record_version(
            state.versions,
            "go",
            version=m_go.group(1),
            declared=m_go.group(1),
            source="go.mod",
            pinned=True,
        )
    for mod_p, disp, slug in _FALLBACK_GO_FRAMEWORKS:
        m_d = re.search(re.escape(mod_p) + r"(?:/v\d+)?\s+v?([0-9][^\s]*)", go_mod)
        if m_d:
            _append_unique(state.fws, disp)
            _record_version(
                state.versions,
                slug,
                version=m_d.group(1),
                declared=m_d.group(1),
                source="go.mod",
                pinned=True,
            )
    if "github.com/stretchr/testify" in go_mod:
        _append_unique(state.test_fws, "testify")
    if _safe_exists(scan_root, ".golangci.yml") or _safe_exists(scan_root, ".golangci.yaml"):
        _append_unique(state.linters, "golangci-lint")


def _detect_rust_stack(scan_root: Path, state: _StaticDiscoveryState) -> None:
    cargo_toml = _safe_read_file(scan_root, "Cargo.toml")
    if not cargo_toml:
        return

    _append_unique(state.manifests, "Cargo.toml")
    _append_unique(state.langs, "Rust")
    _append_unique(state.build_tools, "Cargo")
    _append_unique(state.pkg_mgrs, "cargo")
    _append_unique(state.test_fws, "cargo test")
    m_rv = re.search(r'rust-version\s*=\s*["\']([^"\']+)["\']', cargo_toml)
    if m_rv:
        _record_version(
            state.versions,
            "rust",
            version=m_rv.group(1),
            declared=m_rv.group(1),
            source="Cargo.toml",
        )
    m_ed = re.search(r'edition\s*=\s*["\']([^"\']+)["\']', cargo_toml)
    if m_ed:
        _append_unique(state.conventions, f"Rust edition {m_ed.group(1)}")
    c_lock = _safe_read_file(scan_root, "Cargo.lock", max_bytes=_MAX_LOCKFILE_BYTES) or ""
    c_vers = (
        _parse_toml_lock(c_lock, {p for p, _, _ in _FALLBACK_RUST_FRAMEWORKS}) if c_lock else {}
    )
    if c_lock:
        _append_unique(state.manifests, "Cargo.lock")
    for pkg, disp, slug in _FALLBACK_RUST_FRAMEWORKS:
        if re.search(rf"^\s*{re.escape(pkg)}\s*=", cargo_toml, re.MULTILINE) or pkg in c_vers:
            _append_unique(state.fws, disp)
            pv = c_vers.get(pkg, "")
            _record_version(
                state.versions,
                slug,
                version=pv,
                declared=pv,
                source="Cargo.lock" if pv else "Cargo.toml",
                pinned=bool(pv),
            )


def _detect_dotnet_stack(
    scan_root: Path, snapshot: Dict[str, Any], state: _StaticDiscoveryState
) -> None:
    csproj = [
        f for f in snapshot.get("config_files") or [] if f.endswith(".csproj") and "/" not in f
    ]
    if not (csproj or _safe_exists(scan_root, "global.json")):
        return

    _append_unique(state.langs, "C#")
    _append_unique(state.build_tools, ".NET SDK")
    _append_unique(state.pkg_mgrs, "nuget")
    for cf in csproj[:2]:
        _append_unique(state.manifests, cf)
        ct = _safe_read_file(scan_root, cf) or ""
        if "AspNetCore" in ct or "Microsoft.NET.Sdk.Web" in ct:
            _append_unique(state.fws, "ASP.NET Core")
        if "xunit" in ct.lower():
            _append_unique(state.test_fws, "xUnit")


def _count_languages_by_extension(ext_counts: Dict[str, int]) -> Dict[str, int]:
    lang_counts: Dict[str, int] = {}
    for ext, cnt in ext_counts.items():
        lang = _EXT_TO_LANGUAGE.get(ext)
        if lang:
            lang_counts[lang] = lang_counts.get(lang, 0) + cnt
    return lang_counts


def _rank_polyglot_stack(state: _StaticDiscoveryState, ext_counts: Dict[str, int]) -> None:
    """Rank primary language and framework by manifest, framework, and file-count signals."""
    if len(state.langs) <= 1:
        return

    lang_file_counts = _count_languages_by_extension(ext_counts)
    mset = set(state.manifests)
    manifest_bonuses = (
        ({"Python"}, ("pyproject.toml",)),
        ({"TypeScript", "JavaScript"}, ("package.json",)),
        ({"Java", "Kotlin"}, ("pom.xml", "build.gradle.kts", "build.gradle")),
        ({"Go"}, ("go.mod",)),
        ({"Rust"}, ("Cargo.toml",)),
    )

    def _score(lang: str) -> Tuple[int, int]:
        score = 5 if any(lang in _FRAMEWORK_LANG_MAP.get(fw, ()) for fw in state.fws) else 0
        for lang_group, expected_manifests in manifest_bonuses:
            if lang in lang_group and any(m in mset for m in expected_manifests):
                score += 3
                break
        if lang in ("Java", "Kotlin") and state.build_wrapper in ("gradlew", "mvnw"):
            score += 2
        file_count = lang_file_counts.get(lang, 0)
        return (score + min(4, file_count), file_count)

    orig = {lg: i for i, lg in enumerate(state.langs)}
    state.langs.sort(key=lambda lg: (-_score(lg)[0], -_score(lg)[1], orig[lg]))
    if len(state.fws) > 1:
        primary_lang = state.langs[0]
        fw_orig = {fw: i for i, fw in enumerate(state.fws)}
        state.fws.sort(
            key=lambda fw: (
                0 if primary_lang in _FRAMEWORK_LANG_MAP.get(fw, ()) else 1,
                fw_orig[fw],
            )
        )


def _fallback_static_discovery(scan_root: Path, snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """Compact deterministic manifest/lockfile fallback for offline or mocked runs."""
    if snapshot.get("is_empty"):
        return {}

    state = _StaticDiscoveryState()
    _detect_python_stack(scan_root, state)
    _detect_js_ts_stack(scan_root, state)
    _detect_maven_stack(scan_root, state)
    _detect_gradle_stack(scan_root, state)
    _detect_go_stack(scan_root, state)
    _detect_rust_stack(scan_root, state)
    _detect_dotnet_stack(scan_root, snapshot, state)

    ext_counts: Dict[str, int] = snapshot.get("file_type_counts") or {}
    if not state.langs:
        lang_counts = _count_languages_by_extension(ext_counts)
        for lang, _ in sorted(lang_counts.items(), key=lambda kv: (-kv[1], kv[0])):
            _append_unique(state.langs, lang)

    if not state.langs and not state.manifests:
        return {}

    _rank_polyglot_stack(state, ext_counts)

    primary_lang = state.langs[0] if state.langs else ""
    primary_fw = state.fws[0] if state.fws else ""
    lk = normalize_tech_key(primary_lang)
    l_meta: Dict[str, str] = (
        state.versions.get(lk)
        or (state.versions.get("nodejs") if lk in ("typescript", "javascript") else None)
        or {}
    )
    fw_meta: Dict[str, str] = state.versions.get(normalize_tech_key(primary_fw)) or {}

    ctx: Dict[str, Any] = {
        "is_greenfield": False,
        "discovered_by": "static_fallback",
        "language": primary_lang,
        "languages": state.langs[:3],
        "language_version": str(l_meta.get("version") or l_meta.get("declared") or "").strip(),
        "framework": primary_fw,
        "frameworks": state.fws[:3],
        "framework_version": str(fw_meta.get("version") or fw_meta.get("declared") or "").strip(),
        "build_tool": state.build_tools[0] if state.build_tools else "",
        "build_tool_version": state.build_tool_version,
        "build_wrapper": state.build_wrapper,
        "package_manager": state.pkg_mgrs[0] if state.pkg_mgrs else "",
        "bundler": state.bundlers[0] if state.bundlers else "",
        "test_framework": state.test_fws[0] if state.test_fws else "",
        "test_frameworks": state.test_fws[:3],
        "linters": state.linters[:5],
        "conventions": state.conventions[:5],
        "source_manifests": state.manifests[:12],
        "versions": state.versions,
    }
    if state.monorepo:
        ctx["monorepo_packages"] = state.monorepo[:10]
    return ctx


# ---------------------------------------------------------------------------
# Public discovery API & .swainiti/repo-tech.md cache
# ---------------------------------------------------------------------------


def discover_brownfield_tech_stack(
    repo_path: str,
    allowed_directory: Optional[str] = None,
    *,
    client: Any = None,
) -> Dict[str, Any]:
    """Discover the repository tech stack (agentic when a live model ``client`` is supplied).

    Returns ``{}`` when the workspace is empty (greenfield).
    """
    scan_root = _resolve_scan_root(repo_path, allowed_directory=allowed_directory)
    if scan_root is None:
        return {}

    snapshot = collect_repo_snapshot(repo_path, allowed_directory=allowed_directory)
    if snapshot.get("is_empty"):
        return {}

    if client is not None and not _is_mock_client(client) and hasattr(client, "generate"):
        agent = TechDiscoveryAgent(client, repo_path=repo_path, allowed_directory=allowed_directory)
        agent_result = agent.discover(snapshot=snapshot)
        if isinstance(agent_result, dict) and agent_result:
            return agent_result

    return _fallback_static_discovery(scan_root, snapshot)


_FLAT_TECH_SLUG_ALIASES: Dict[str, str] = {
    "nodejs": "node",
    "spring-boot": "spring_boot",
    "next.js": "next",
    "nextjs": "next",
    "angular": "@angular/core",
}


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
            if val:
                key = str(slug)
                flat[_FLAT_TECH_SLUG_ALIASES.get(key, key)] = val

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
    """Return the workspace metadata path ``<repo>/.swainiti/repo-tech.md``."""
    return Path(os.path.realpath(os.path.abspath(repo_path))) / ".swainiti" / REPO_TECH_FILENAME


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
    """Render human-readable ``.swainiti/repo-tech.md`` with an embedded machine-readable JSON block."""
    lines: List[str] = ["# Repository Tech Stack", ""]
    mode = "greenfield" if tech_context.get("is_greenfield") else "existing repository (brownfield)"
    lines.append(f"- **Project Mode:** {mode}")
    for label, key in (
        ("Primary Language", "language"),
        ("Language Version", "language_version"),
        ("Primary Framework", "framework"),
        ("Framework Version", "framework_version"),
        ("Build Tool", "build_tool"),
        ("Build Tool Version", "build_tool_version"),
        ("Build Wrapper", "build_wrapper"),
        ("Package Manager", "package_manager"),
        ("Bundler", "bundler"),
        ("Test Framework", "test_framework"),
        ("Discovered By", "discovered_by"),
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
        ("Run / Build Commands", "run_commands"),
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
    try:
        parsed = json.loads(content[body_start:end].strip())
    except ValueError:
        return None
    if isinstance(parsed, dict) and isinstance(parsed.get("tech_context"), dict):
        return parsed
    return None


def load_cached_repo_tech(repo_path: str) -> Optional[Dict[str, Any]]:
    """Load cached ``tech_context`` from ``.swainiti/repo-tech.md`` if inspected files are unchanged."""
    scan_root = _resolve_scan_root(repo_path)
    if scan_root is None:
        return None
    target = scan_root / ".swainiti" / REPO_TECH_FILENAME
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
    """Atomically persist discovered ``tech_context`` to ``<repo>/.swainiti/repo-tech.md``."""
    if config.SANDBOX_READ_ONLY or not tech_context:
        return None
    scan_root = _resolve_scan_root(repo_path)
    if scan_root is None:
        return None

    target = scan_root / ".swainiti" / REPO_TECH_FILENAME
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
    client: Any = None,
    refresh: bool = False,
) -> Dict[str, Any]:
    """Return cached ``.swainiti/repo-tech.md`` tech stack or discover (agentically) and persist it."""
    is_root_scope = not allowed_directory or allowed_directory.strip() in ("", ".")
    if is_root_scope and not refresh:
        cached = load_cached_repo_tech(repo_path)
        if cached is not None:
            return cached

    discovered = discover_brownfield_tech_stack(
        repo_path, allowed_directory=allowed_directory, client=client
    )
    if discovered and is_root_scope:
        save_repo_tech_metadata(repo_path, discovered)
    return discovered
