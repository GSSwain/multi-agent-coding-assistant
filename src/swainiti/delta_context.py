import ast
import difflib
import os
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Set, Tuple

_TOP_LEVEL_SYMBOL_RE = re.compile(
    r"^(?:async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\s*[\(:]",
    flags=re.MULTILINE,
)
_POLYGLOT_SYMBOL_RE = re.compile(
    r"^\s*(?:(?:public|private|protected|internal|export|default|abstract|final|sealed|static|data|open)\s+)*"
    r"(?:class|interface|record|enum|struct|trait|func|fn|function)\s+([A-Za-z_][A-Za-z0-9_]*)\b",
    flags=re.MULTILINE,
)
_JAVA_IMPORT_RE = re.compile(
    r"^\s*import\s+(?:static\s+)?([A-Za-z_][A-Za-z0-9_.]*(?:\.\*)?)\s*;",
    flags=re.MULTILINE,
)
_PY_IMPORT_RE = re.compile(
    r"^\s*(?:from\s+(\.+[A-Za-z0-9_.]*|[A-Za-z_][A-Za-z0-9_.]*)\s+import\s+([A-Za-z0-9_,\s*]+)|"
    r"import\s+([A-Za-z_][A-Za-z0-9_.,\s]*))",
    flags=re.MULTILINE,
)
_JS_IMPORT_RE = re.compile(
    r"""(?:import\s+.*?\s+from\s+|require\s*\(\s*)['"]([^'"]+)['"]""",
    flags=re.MULTILINE,
)
_QUALIFIED_JVM_TYPE_RE = re.compile(
    r"\b([a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+\.[A-Z][A-Za-z0-9_]*)\b"
)
_JAVA_PACKAGE_RE = re.compile(r"^\s*package\s+([A-Za-z_][A-Za-z0-9_.]*)\s*;?", flags=re.MULTILINE)
_GO_PACKAGE_RE = re.compile(r"^\s*package\s+([A-Za-z_][A-Za-z0-9_]*)\b", flags=re.MULTILINE)
_MAX_SUMMARY_SYMBOLS = 20
_MAX_IMPORTED_DEPENDENCY_FILES = 12
_MAX_MULTIMODULE_MANIFEST_FILES = 24

_MANIFEST_ECOSYSTEM_GROUPS: Tuple[Set[str], ...] = (
    {"pom.xml"},
    {
        "build.gradle",
        "build.gradle.kts",
        "settings.gradle",
        "settings.gradle.kts",
        "gradle.properties",
    },
    {"package.json", "pnpm-workspace.yaml"},
    {"cargo.toml"},
    {"pyproject.toml"},
    {"go.mod", "go.work"},
)
_BUILD_MANIFEST_BASENAMES: Set[str] = set().union(*_MANIFEST_ECOSYSTEM_GROUPS)
_DEPENDENCY_FAILURE_MARKERS: Tuple[str, ...] = (
    "could not find artifact",
    "could not resolve dependencies",
    "could not resolve all files",
    "could not resolve all dependencies",
    "non-resolvable parent pom",
    "failed to collect dependencies",
    "failed to execute goal",
    "project with path",
    "was not found in",
    "cannot find module",
    "err_pnpm_workspace",
    "no matching package named",
    "cannot find package",
    "missing go.sum entry",
)


def _normalize_path(path: str) -> str:
    """Normalize a file path to forward slashes without leading './' or '/'."""
    normalized = path.strip().replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized.lstrip("/")


def _token_in_text(token: str, text: str) -> bool:
    """Return True if token appears in text at path/word boundaries (case-insensitive)."""
    if not token or not text:
        return False
    pattern = r"(?<![A-Za-z0-9_\-.])" + re.escape(token) + r"(?![A-Za-z0-9_\-]|\.[A-Za-z0-9_])"
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def _standalone_basename_in_text(basename: str, text: str) -> bool:
    """Return True if basename appears in text without a preceding path separator."""
    if not basename or not text:
        return False
    pattern = r"(?<![A-Za-z0-9_\-./])" + re.escape(basename) + r"(?![A-Za-z0-9_\-]|\.[A-Za-z0-9_])"
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def _extract_top_level_symbols(content: str) -> List[str]:
    """Extract top-level symbols via Python AST with polyglot regex fallback."""
    if not content.strip():
        return []
    try:
        tree = ast.parse(content)
        symbols: List[str] = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                symbols.append(node.name)
        if symbols:
            return symbols
    except (SyntaxError, ValueError, TypeError):
        pass
    py_matches = [str(match.group(1)) for match in _TOP_LEVEL_SYMBOL_RE.finditer(content)]
    if py_matches:
        return py_matches
    seen: Set[str] = set()
    polyglot: List[str] = []
    for match in _POLYGLOT_SYMBOL_RE.finditer(content):
        name = str(match.group(1))
        if name not in seen:
            seen.add(name)
            polyglot.append(name)
    return polyglot


@dataclass
class _ImportTargets:
    """Normalized 1-hop import match targets collected across mentioned files."""

    jvm_suffixes: Set[str] = field(default_factory=set)
    jvm_pkg_prefixes: Set[str] = field(default_factory=set)
    py_module_suffixes: Set[str] = field(default_factory=set)
    py_conftest_targets: Set[str] = field(default_factory=set)
    js_rel_targets: Set[str] = field(default_factory=set)
    go_sibling_dirs: Set[Tuple[str, str]] = field(default_factory=set)


def _collect_go_targets(src_dir: str, content: str, targets: _ImportTargets) -> None:
    pkg_match = _GO_PACKAGE_RE.search(content)
    pkg_name = pkg_match.group(1) if pkg_match else ""
    if pkg_name.endswith("_test"):
        pkg_name = pkg_name[:-5]
    targets.go_sibling_dirs.add((src_dir, pkg_name))


def _collect_jvm_targets(
    norm_src: str, src_base: str, content: str, targets: _ImportTargets
) -> None:
    if norm_src.endswith((".java", ".kt")):
        # Test files in the same Java/Kotlin package do not need explicit import statements
        # to reference production classes in that package (e.g., TaskControllerTest -> TaskController).
        pkg_match = _JAVA_PACKAGE_RE.search(content)
        is_jvm_test = any(
            seg in norm_src.lower() for seg in ("src/test/", "test.java", "tests.java", "it.java")
        )
        if pkg_match and is_jvm_test:
            pkg_rel = pkg_match.group(1).replace(".", "/") + "/"
            targets.jvm_pkg_prefixes.add(pkg_rel)
            stem = os.path.splitext(src_base)[0]
            for suffix in ("IntegrationTest", "Tests", "Test", "ITCase", "IT"):
                if stem.endswith(suffix) and len(stem) > len(suffix):
                    prod_stem = stem[: -len(suffix)]
                    targets.jvm_suffixes.add(f"{pkg_rel}{prod_stem}.java")
                    targets.jvm_suffixes.add(f"{pkg_rel}{prod_stem}.kt")
                    break

    for imp in _JAVA_IMPORT_RE.findall(content):
        if imp.endswith(".*"):
            targets.jvm_pkg_prefixes.add(imp[:-2].replace(".", "/") + "/")
            continue
        parts = imp.split(".")
        # Handle both `import a.b.Type` and `import static a.b.Type.MEMBER`
        for cut in (len(parts), len(parts) - 1):
            if cut >= 2 and parts[cut - 1][:1].isupper():
                rel = "/".join(parts[:cut])
                targets.jvm_suffixes.add(f"{rel}.java")
                targets.jvm_suffixes.add(f"{rel}.kt")


def _collect_python_targets(
    norm_src: str, src_dir: str, src_base: str, content: str, targets: _ImportTargets
) -> None:
    is_py_test = (
        src_base.startswith("test_")
        or src_base.endswith("_test.py")
        or norm_src.startswith("tests/")
        or "/tests/" in norm_src
    )
    if is_py_test:
        # Pytest auto-discovers conftest.py in the test dir and ancestor dirs without explicit imports
        cur_dir = src_dir
        while True:
            targets.py_conftest_targets.add(f"{cur_dir}/conftest.py" if cur_dir else "conftest.py")
            if not cur_dir:
                break
            cur_dir = os.path.dirname(cur_dir)

    if src_base.startswith("test_") and len(src_base) > len("test_.py"):
        targets.py_module_suffixes.add(src_base[len("test_") :])
    elif src_base.endswith("_test.py") and len(src_base) > len("_test.py"):
        targets.py_module_suffixes.add(f"{src_base[: -len('_test.py')]}.py")

    for from_mod, _names, raw_imports in _PY_IMPORT_RE.findall(content):
        mods: List[str] = []
        if from_mod:
            mods.append(from_mod.strip())
        if raw_imports:
            for item in raw_imports.split(","):
                mod = item.strip().split(" as ")[0].strip()
                if mod:
                    mods.append(mod)
        for mod in mods:
            if mod.startswith("."):
                stripped = mod.lstrip(".")
                if not stripped:
                    continue
                rel_mod = stripped.replace(".", "/")
                base = f"{src_dir}/{rel_mod}" if src_dir else rel_mod
            else:
                base = mod.replace(".", "/")
            targets.py_module_suffixes.add(f"{base}.py")
            targets.py_module_suffixes.add(f"{base}/__init__.py")


def _collect_js_targets(src_dir: str, content: str, targets: _ImportTargets) -> None:
    for spec in _JS_IMPORT_RE.findall(content):
        if not spec.startswith("."):
            continue
        joined = _normalize_path(os.path.normpath(os.path.join(src_dir, spec)).replace("\\", "/"))
        for ext in ("", ".ts", ".tsx", ".js", ".jsx", "/index.ts", "/index.js"):
            targets.js_rel_targets.add(f"{joined}{ext}")


def _matches_suffix(norm_fp: str, suffixes: Set[str]) -> bool:
    return any(norm_fp == suffix or norm_fp.endswith(f"/{suffix}") for suffix in suffixes)


def _matches_import_targets(
    orig_fp: str,
    norm_fp: str,
    merged: Dict[str, str],
    targets: _ImportTargets,
) -> bool:
    if targets.go_sibling_dirs and norm_fp.endswith(".go"):
        cand_dir = os.path.dirname(norm_fp)
        cand_pkg_m = _GO_PACKAGE_RE.search(merged.get(orig_fp, ""))
        cand_pkg = cand_pkg_m.group(1) if cand_pkg_m else ""
        if any(
            cand_dir == target_dir and (not target_pkg or not cand_pkg or cand_pkg == target_pkg)
            for target_dir, target_pkg in targets.go_sibling_dirs
        ):
            return True
    if _matches_suffix(norm_fp, targets.jvm_suffixes):
        return True
    if any(
        f"/{pkg_prefix}" in f"/{norm_fp}" and "/" not in norm_fp.split(pkg_prefix, 1)[-1]
        for pkg_prefix in targets.jvm_pkg_prefixes
    ):
        return True
    if norm_fp in targets.py_conftest_targets or norm_fp in targets.js_rel_targets:
        return True
    return _matches_suffix(norm_fp, targets.py_module_suffixes)


def _extract_imported_dependencies(
    mentioned_files: Set[str],
    merged: Dict[str, str],
    feedback: str = "",
    *,
    max_extra: int = _MAX_IMPORTED_DEPENDENCY_FILES,
) -> Set[str]:
    """Resolve 1-hop local project imports from mentioned files (and JVM FQNs in feedback)."""
    if not mentioned_files or not merged or max_extra <= 0:
        return set()

    targets = _ImportTargets()
    for fqn in _QUALIFIED_JVM_TYPE_RE.findall(feedback or ""):
        rel = fqn.replace(".", "/")
        targets.jvm_suffixes.add(f"{rel}.java")
        targets.jvm_suffixes.add(f"{rel}.kt")

    for src_path in mentioned_files:
        content = merged.get(src_path, "")
        if not content:
            continue
        norm_src = _normalize_path(src_path)
        src_dir = os.path.dirname(norm_src)
        src_base = os.path.basename(norm_src)

        if norm_src.endswith(".go"):
            _collect_go_targets(src_dir, content, targets)
        _collect_jvm_targets(norm_src, src_base, content, targets)
        if norm_src.endswith(".py"):
            _collect_python_targets(norm_src, src_dir, src_base, content, targets)
        _collect_js_targets(src_dir, content, targets)

    deps: Set[str] = set()
    for orig_fp in merged:
        if orig_fp in mentioned_files:
            continue
        if _matches_import_targets(orig_fp, _normalize_path(orig_fp), merged, targets):
            deps.add(orig_fp)
            if len(deps) >= max_extra:
                break

    return deps


def extract_mentioned_files(feedback: str, candidate_files: Iterable[str]) -> Set[str]:
    """Identify which candidate files are referenced by path or basename in feedback."""
    if not feedback or not feedback.strip():
        return set()

    normalized_feedback = feedback.replace("\\", "/")
    candidates = [c for c in candidate_files if c]
    if not candidates:
        return set()

    mentioned: Set[str] = set()
    matched_basenames_by_path: Set[str] = set()
    candidate_info: List[Tuple[str, str, str]] = []

    for candidate in candidates:
        norm_path = _normalize_path(candidate)
        if not norm_path:
            continue
        basename = os.path.basename(norm_path)
        candidate_info.append((candidate, norm_path, basename))
        if _token_in_text(norm_path, normalized_feedback):
            mentioned.add(candidate)
            if "/" in norm_path and basename:
                matched_basenames_by_path.add(basename.lower())

    for candidate, _, basename in candidate_info:
        if candidate in mentioned or not basename:
            continue
        if basename.lower() in matched_basenames_by_path:
            if _standalone_basename_in_text(basename, normalized_feedback):
                mentioned.add(candidate)
        elif _token_in_text(basename, normalized_feedback):
            mentioned.add(candidate)

    return mentioned


def summarize_unchanged_file(filepath: str, content: str) -> str:
    """Produce a compact single-line summary stub for an unchanged/unmentioned file."""
    line_count = len(content.splitlines())
    symbols = _extract_top_level_symbols(content)
    if symbols:
        if len(symbols) > _MAX_SUMMARY_SYMBOLS:
            displayed = ", ".join(symbols[:_MAX_SUMMARY_SYMBOLS])
            extra = len(symbols) - _MAX_SUMMARY_SYMBOLS
            symbols_str = f"{displayed}, ... (+{extra} more)"
        else:
            symbols_str = ", ".join(symbols)
    else:
        symbols_str = "none"
    return f"# [UNCHANGED SUMMARY: {filepath} | {line_count} lines | symbols: {symbols_str}]"


def _extract_multimodule_manifests(
    mentioned_files: Set[str],
    merged: Dict[str, str],
    feedback: str = "",
    *,
    max_manifests: int = _MAX_MULTIMODULE_MANIFEST_FILES,
) -> Set[str]:
    """Include root and sibling build manifests when a build/dependency error involves a manifest.

    In multi-module Maven, Gradle, Node/TypeScript, Cargo, Python, or Go workspaces,
    a failure referencing one module manifest (e.g., ``web/pom.xml``) frequently stems
    from a version/groupId/module mismatch in the root or sibling module manifests.
    """
    if not merged or max_manifests <= 0:
        return set()

    mentioned_basenames = {
        os.path.basename(_normalize_path(fp)).lower() for fp in mentioned_files if fp
    }
    matched_manifest_names = mentioned_basenames & _BUILD_MANIFEST_BASENAMES
    fb_lower = (feedback or "").lower()
    has_dep_marker = any(marker in fb_lower for marker in _DEPENDENCY_FAILURE_MARKERS)

    if not matched_manifest_names and not has_dep_marker:
        return set()

    if matched_manifest_names:
        target_basenames: Set[str] = set()
        for group in _MANIFEST_ECOSYSTEM_GROUPS:
            if matched_manifest_names & group:
                target_basenames |= group
    else:
        target_basenames = _BUILD_MANIFEST_BASENAMES

    candidates: List[Tuple[int, str, str]] = []
    for orig_fp in merged:
        norm_fp = _normalize_path(orig_fp)
        base = os.path.basename(norm_fp).lower()
        if base in target_basenames:
            depth = norm_fp.count("/")
            candidates.append((depth, norm_fp, orig_fp))

    # Prioritize root manifests (depth 0) before nested module manifests.
    candidates.sort(key=lambda item: (item[0], item[1]))
    return {orig_fp for _, _, orig_fp in candidates[:max_manifests]}


def build_delta_file_context(
    repo_files_content: Dict[str, str],
    generated_files: Dict[str, str],
    feedback: str,
) -> Dict[str, str]:
    """Build delta file context keeping mentioned files in full and summarizing others.

    Files referenced in ``feedback`` retain their full content (with ``generated_files``
    taking precedence over ``repo_files_content``). Unmentioned files are replaced with
    compact one-line summaries. When ``feedback`` mentions a build manifest or reports
    dependency-resolution errors, root and sibling module manifests are also kept in full.
    When ``feedback`` mentions no specific files, all ``generated_files`` (plus any
    multi-module manifests on dependency failures) are kept in full while unchanged
    ``repo_files_content`` entries are summarized.
    """
    merged: Dict[str, str] = {**repo_files_content, **generated_files}
    if not merged:
        return {}

    mentioned = extract_mentioned_files(feedback, merged.keys())
    related_manifests = _extract_multimodule_manifests(mentioned, merged, feedback)
    delta_context: Dict[str, str] = {}

    if mentioned:
        # Include 1-hop imported project dependencies and related multi-module build
        # manifests in full so fix passes can inspect cross-module definitions/versions.
        expanded = (
            mentioned
            | _extract_imported_dependencies(mentioned, merged, feedback)
            | related_manifests
        )
        for filepath, content in merged.items():
            if filepath in expanded:
                delta_context[filepath] = content
            else:
                delta_context[filepath] = summarize_unchanged_file(filepath, content)
    else:
        kept = set(generated_files.keys()) | related_manifests
        for filepath, content in merged.items():
            if filepath in kept:
                delta_context[filepath] = content
            else:
                delta_context[filepath] = summarize_unchanged_file(filepath, content)

    return delta_context


def build_targeted_diff_context(
    file_path: str,
    old_content: str,
    new_content: str,
    context_lines: int = 10,
) -> str:
    """Generate a compact unified diff when both versions exist, or full content if small/new."""
    if not old_content or not new_content:
        return new_content

    safe_context = max(0, context_lines)
    old_lines = old_content.splitlines()
    new_lines = new_content.splitlines()

    if len(old_lines) <= safe_context and len(new_lines) <= safe_context:
        return new_content

    diff_lines = list(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{file_path}",
            tofile=f"b/{file_path}",
            n=safe_context,
            lineterm="",
        )
    )
    if not diff_lines:
        return summarize_unchanged_file(file_path, new_content)

    return "\n".join(diff_lines)
