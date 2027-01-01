"""Isolated subprocess compile, build, and automated test runner for Swainiti's QA gate.

Materializes staged files overlaid on top of the existing workspace inside a
temporary sandbox directory (never mutating the target workspace before review),
runs language-appropriate compile/build checks followed by the test suite in a
separate process group with strict timeout and orphan-process cleanup, and
returns structured pass/fail diagnostics.
"""

from __future__ import annotations

import html
import importlib.metadata
import importlib.util
import itertools
import json
import logging
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from swainiti.rich_compat import Console, Panel, Prompt
from swainiti.security.injection import sanitize_terminal_output

logger = logging.getLogger(__name__)

_NPM_CACHE_CHOWN_CMD = 'sudo chown -R $(id -u):$(id -g) "$HOME/.npm"'
_NPM_CACHE_CHOWN_HINT = (
    "Detected npm cache permission error (EACCES) on ~/.npm / _cacache. "
    f"Recommended permanent fix: {_NPM_CACHE_CHOWN_CMD}. "
    "If you cannot fix ~/.npm right now, Swainiti can retry npm install with a "
    "temporary isolated cache directory (NPM_CONFIG_CACHE)."
)
_MAX_NPM_EACCES_USER_RETRIES = 3

_SKIP_COPY_DIRS = frozenset(
    {
        ".git",
        ".swainiti",
        ".venv",
        "venv",
        "__pycache__",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        "node_modules",
        "dist",
        "build",
        "target",
    }
)

_SAFE_TEST_BINARIES = frozenset(
    {
        "python",
        "python3",
        "pytest",
        "uv",
        "npm",
        "npx",
        "pnpm",
        "yarn",
        "node",
        "go",
        "cargo",
        "mvn",
        "./mvnw",
        "mvnw",
        "gradle",
        "./gradlew",
        "gradlew",
        "dotnet",
        "ctest",
    }
)

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_VITEST_JEST_TESTS_LINE_RE = re.compile(r"^\s*Tests:?\s+(.+)$", re.IGNORECASE | re.MULTILINE)
_NODE_TEST_COUNT_RE = re.compile(r"^\s*#\s*(tests|pass|fail|skipped)\s+(\d+)\s*$", re.MULTILINE)

_UNITTEST_RAN_RE = re.compile(r"Ran\s+(\d+)\s+tests?", re.IGNORECASE)
_UNITTEST_FAIL_RE = re.compile(r"failures=(\d+)", re.IGNORECASE)
_UNITTEST_ERR_RE = re.compile(r"errors=(\d+)", re.IGNORECASE)
_UNITTEST_SKIP_RE = re.compile(r"skipped=(\d+)", re.IGNORECASE)

_PYTEST_PASSED_RE = re.compile(r"(\d+)\s+passed\b", re.IGNORECASE)
_PYTEST_FAILED_RE = re.compile(r"(\d+)\s+failed\b", re.IGNORECASE)
_PYTEST_ERROR_RE = re.compile(r"(\d+)\s+errors?\b", re.IGNORECASE)
_PYTEST_SKIPPED_RE = re.compile(r"(\d+)\s+skipped\b", re.IGNORECASE)

_SUREFIRE_SUMMARY_RE = re.compile(
    r"Tests\s+run:\s*(\d+),\s*Failures:\s*(\d+),\s*Errors:\s*(\d+)(?:,\s*Skipped:\s*(\d+))?",
    re.IGNORECASE,
)
_GRADLE_SUMMARY_RE = re.compile(
    r"(\d+)\s+tests?\s+completed(?:,\s*(\d+)\s+failed)?(?:,\s*(\d+)\s+skipped)?",
    re.IGNORECASE,
)
_GO_TEST_RESULT_RE = re.compile(r"^\s*---\s+(PASS|FAIL|SKIP):\s+(\S+)\s+\(", re.MULTILINE)
_GO_PKG_OK_RE = re.compile(r"^ok\s+\S+\s+", re.MULTILINE)
_GO_PKG_FAIL_RE = re.compile(r"^FAIL\s+\S+\s+", re.MULTILINE)
_GO_FAIL_LINE_RE = re.compile(r"^\s*\S+_test\.go:\d+:")
_GO_TEST_FUNC_RE = re.compile(r"^\s*func\s+(?:Test|Benchmark|Example|Fuzz)\w*\s*\(", re.MULTILINE)
_CARGO_TEST_SUMMARY_RE = re.compile(
    r"test result:\s*(?:ok|FAILED)\.\s*(\d+)\s+passed;\s*(\d+)\s+failed;\s*(\d+)\s+ignored;",
    re.IGNORECASE,
)
_JUNIT_TESTSUITE_RE = re.compile(r"<testsuite\b([^>]+)>", re.IGNORECASE)
_XML_ATTR_RE = re.compile(r"\b(tests|failures|errors|skipped)\s*=\s*['\"](\d+)['\"]", re.IGNORECASE)
_JUNIT_TESTCASE_RE = re.compile(
    r"<testcase\b([^>]*?)(?<!/)>(.*?)</testcase>", re.IGNORECASE | re.DOTALL
)
_JUNIT_FAILURE_RE = re.compile(
    r"<(failure|error)\b([^>]*?)(?:/>|>(.*?)</\1>)", re.IGNORECASE | re.DOTALL
)
_XML_STRING_ATTR_RE = re.compile(r"""\b([a-zA-Z_][\w:-]*)\s*=\s*(?:"([^"]*)"|'([^']*)')""")
_JUNIT_XML_HEADER = "[JUnit XML Failure Details]"
_JUNIT_XML_FOOTER = "[End JUnit XML Failure Details]"
_GRADLE_JUNIT_PLATFORM_HINT = (
    "[Gradle 9+ Hint] Gradle 9+ no longer auto-adds the JUnit Platform launcher. "
    'Add `testRuntimeOnly("org.junit.platform:junit-platform-launcher")` (Kotlin DSL) or '
    "`testRuntimeOnly 'org.junit.platform:junit-platform-launcher'` (Groovy DSL) to "
    "dependencies alongside `useJUnitPlatform()`."
)
_RUSTUP_TOOLCHAIN_HINT = (
    "[Rustup Toolchain Hint] `cargo` failed while syncing a toolchain or component declared in "
    "`rust-toolchain.toml`. Remove `rust-toolchain.toml` so Cargo uses the installed local "
    'toolchain (prefer `rust-version` in `Cargo.toml`), or set `channel = "stable"` with only '
    "valid rustup components (e.g. `rustfmt`, `clippy`)."
)

_SPEC_TEST_CMD_RE = re.compile(
    r"(?:test\s+command|run\s+tests?(?:\s+with)?|verification\s+command)\s*[:\-]\s*`([^`\n]+)`",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class BuildTestResult:
    """Structured outcome of isolated compilation, build, and automated test execution."""

    compiled: bool
    built: bool
    tests_passed: bool
    compile_command: str = ""
    build_command: str = ""
    test_command: str = ""
    exit_code: int = 0
    tests_run: int = 0
    failures: int = 0
    errors: int = 0
    skipped: int = 0
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    duration_seconds: float = 0.0
    summary: str = ""

    @property
    def passed(self) -> bool:
        return self.compiled and self.built and self.tests_passed and not self.timed_out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "compiled": self.compiled,
            "built": self.built,
            "tests_passed": self.tests_passed,
            "compile_command": self.compile_command,
            "build_command": self.build_command,
            "test_command": self.test_command,
            "exit_code": self.exit_code,
            "tests_run": self.tests_run,
            "failures": self.failures,
            "errors": self.errors,
            "skipped": self.skipped,
            "timed_out": self.timed_out,
            "duration_seconds": round(self.duration_seconds, 3),
            "summary": self.summary,
        }

    def to_markdown(self, *, attempt: int = 1) -> str:
        verdict = "PASSED" if self.passed else "FAILED"
        lines = [
            f"# QA Automated Build & Test Report (Attempt {attempt})",
            "",
            f"- **Overall Verdict:** `{verdict}`",
            f"- **Compiled:** `{self.compiled}`"
            + (f" (`{self.compile_command}`)" if self.compile_command else ""),
            f"- **Built:** `{self.built}`"
            + (f" (`{self.build_command}`)" if self.build_command else ""),
            f"- **Tests Passed:** `{self.tests_passed}`"
            + (f" (`{self.test_command}`)" if self.test_command else ""),
            f"- **Exit Code:** `{self.exit_code}`",
            f"- **Tests Run:** `{self.tests_run}` (failures=`{self.failures}`, errors=`{self.errors}`, skipped=`{self.skipped}`)",
            f"- **Timed Out:** `{self.timed_out}`",
            f"- **Duration:** `{self.duration_seconds:.2f}s`",
            f"- **Summary:** {self.summary}",
            "",
        ]
        if self.stdout.strip():
            lines.extend(
                [
                    "## Test Output (stdout)",
                    "```text",
                    truncate_head_tail(self.stdout.strip(), 4000),
                    "```",
                    "",
                ]
            )
        if self.stderr.strip():
            stderr_text = self.stderr.strip()
            if len(stderr_text) > 4000:
                xml_block, remainder = _split_junit_xml_block(stderr_text)
                if xml_block:
                    rem_budget = max(400, 4000 - len(xml_block) - 2)
                    stderr_text = (
                        f"{xml_block}\n\n{truncate_head_tail(remainder, rem_budget)}"
                        if remainder
                        else xml_block
                    )
                else:
                    stderr_text = truncate_head_tail(stderr_text, 4000)
            lines.extend(["## Diagnostics (stderr)", "```text", stderr_text, "```", ""])
        return "\n".join(lines)


def truncate_head_tail(text: str, max_chars: int, *, head_ratio: float = 0.6) -> str:
    """Truncate long logs while preserving both head (early ERROR/FAIL tracebacks) and tail (summary)."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    sample_banner = f"\n... [truncated {len(text)} chars] ...\n"
    if max_chars <= len(sample_banner) + 40:
        return text[-max_chars:]
    avail = max_chars - len(sample_banner)
    head_len = max(1, int(avail * head_ratio))
    tail_len = max(1, avail - head_len)
    omitted = len(text) - head_len - tail_len
    banner = f"\n... [truncated {omitted} chars] ...\n"
    return f"{text[:head_len]}{banner}{text[-tail_len:]}"


def _is_within_root(root: Path, target: Path) -> bool:
    try:
        os.path.commonpath([str(root.resolve()), str(target.resolve())])
    except ValueError:
        return False
    return os.path.commonpath([str(root.resolve()), str(target.resolve())]) == str(root.resolve())


def _materialize_isolated_sandbox(
    sandbox_dir: Path,
    repo_path: str,
    generated_files: Dict[str, str],
    deleted_files: Optional[Sequence[str]] = None,
) -> List[str]:
    """Copy existing repo files (excluding metadata/caches) and overlay ``generated_files``."""
    repo_root = Path(repo_path).resolve()
    if repo_root.is_dir():
        for dirpath, dirnames, filenames in os.walk(repo_root):
            dirnames[:] = [d for d in dirnames if d not in _SKIP_COPY_DIRS]
            rel_dir = Path(dirpath).relative_to(repo_root)
            for fname in filenames:
                src_file = Path(dirpath) / fname
                dest_file = sandbox_dir / rel_dir / fname
                if not _is_within_root(sandbox_dir, dest_file):
                    continue
                dest_file.parent.mkdir(parents=True, exist_ok=True)
                try:
                    shutil.copy2(src_file, dest_file)
                except OSError:
                    pass

    written: List[str] = []
    written_set: set[str] = set()
    for raw_rel, content in generated_files.items():
        clean_rel = str(raw_rel).strip().replace("\\", "/").lstrip("/")
        if not clean_rel or ".." in Path(clean_rel).parts:
            continue
        dest = (sandbox_dir / clean_rel).resolve()
        if not _is_within_root(sandbox_dir, dest):
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(str(content), encoding="utf-8")
        written.append(clean_rel)
        written_set.add(clean_rel)

    if deleted_files:
        for raw_del in deleted_files:
            clean_del = str(raw_del).strip().replace("\\", "/").lstrip("/")
            if not clean_del or ".." in Path(clean_del).parts or clean_del in written_set:
                continue
            target = (sandbox_dir / clean_del).resolve()
            if _is_within_root(sandbox_dir, target) and target.is_file():
                try:
                    target.unlink()
                except OSError:
                    pass

    return sorted(written)


def _kill_process_tree(proc: subprocess.Popen[str]) -> None:
    """Terminate a child process and its entire process group cleanly across OSes."""
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        proc.wait(timeout=3)
    except Exception:
        pass


def _run_isolated_command(
    cmd: Sequence[str],
    *,
    cwd: Path,
    timeout_seconds: float = 60.0,
    extra_env: Optional[Dict[str, str]] = None,
) -> Tuple[int, str, str, bool]:
    """Execute ``cmd`` in an isolated process group with strict timeout cleanup."""
    env = os.environ.copy()
    env["CI"] = "true"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if cmd and os.path.basename(str(cmd[0])).lower() in ("uv", "uv.exe"):
        env.pop("VIRTUAL_ENV", None)
    if extra_env:
        env.update(extra_env)

    ca_bundle = (
        env.get("SSL_CERT_FILE") or env.get("CURL_CA_BUNDLE") or env.get("REQUESTS_CA_BUNDLE") or ""
    ).strip()
    if ca_bundle and os.path.isfile(ca_bundle):
        env.setdefault("CARGO_HTTP_CAINFO", ca_bundle)
        env.setdefault("RUSTUP_USE_CURL", "1")

    extra_paths = [str(cwd)]
    src_dir = cwd / "src"
    if src_dir.is_dir():
        extra_paths.insert(0, str(src_dir))
    try:
        for child in sorted(cwd.iterdir()):
            if (
                not child.is_dir()
                or child.name.startswith(".")
                or child.name in _SKIP_COPY_DIRS
                or child.name in {"src", "tests", "test"}
            ):
                continue
            has_nested_layout = (
                (child / "tests").is_dir() or (child / "test").is_dir() or (child / "src").is_dir()
            )
            if has_nested_layout:
                nested_src = child / "src"
                if nested_src.is_dir():
                    extra_paths.append(str(nested_src))
                extra_paths.append(str(child))
    except OSError:
        pass
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(extra_paths + ([existing_pp] if existing_pp else []))

    popen_kwargs: Dict[str, Any] = {
        "cwd": str(cwd),
        "env": env,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
    }
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
    elif hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

    proc = subprocess.Popen(list(cmd), **popen_kwargs)
    try:
        stdout, stderr = proc.communicate(timeout=timeout_seconds)
        return (
            int(proc.returncode or 0),
            sanitize_terminal_output(stdout or ""),
            sanitize_terminal_output(stderr or ""),
            False,
        )
    except subprocess.TimeoutExpired:
        _kill_process_tree(proc)
        try:
            stdout, stderr = proc.communicate(timeout=2)
        except Exception:
            stdout, stderr = "", ""
        timeout_msg = f"Command timed out after {timeout_seconds:.0f}s: {' '.join(cmd)}"
        merged_err = f"{stderr}\n{timeout_msg}".strip() if stderr else timeout_msg
        return (
            124,
            sanitize_terminal_output(stdout or ""),
            sanitize_terminal_output(merged_err),
            True,
        )
    except BaseException:
        _kill_process_tree(proc)
        raise


def _split_junit_xml_block(text: str) -> Tuple[str, str]:
    """Split a leading/embedded ``[JUnit XML Failure Details]`` block from surrounding text."""
    start = text.find(_JUNIT_XML_HEADER)
    if start == -1:
        return "", text
    end = text.find(_JUNIT_XML_FOOTER, start)
    if end == -1:
        return text[start:].strip(), text[:start].strip()
    end_idx = end + len(_JUNIT_XML_FOOTER)
    xml_block = text[start:end_idx].strip()
    remainder = (text[:start] + "\n" + text[end_idx:]).strip()
    return xml_block, remainder


def extract_concise_failure_output(stdout: str, stderr: str, max_chars: int = 2500) -> str:
    """Strip noisy build-tool internal stack frames so real compiler/test errors stay visible.

    Preserves structured ``[JUnit XML Failure Details]`` blocks at the top so verbose
    Hibernate/Spring/Gradle stdout never hides expected-vs-actual assertion messages.
    """
    raw = f"{stdout}\n{stderr}".strip()
    if not raw:
        return ""
    xml_block, non_xml_raw = _split_junit_xml_block(raw)
    hint_suffix = (
        f"\n{_GRADLE_JUNIT_PLATFORM_HINT}" if "failed to load junit platform" in raw.lower() else ""
    )

    noisy_prefixes = (
        "at org.apache.maven.",
        "at org.codehaus.plexus.",
        "at org.gradle.",
        "at java.base/jdk.internal.reflect.",
        "[error] \tat org.apache.maven.",
        "[error] \tat org.codehaus.plexus.",
        "[error]         at org.apache.maven.",
        "[error]         at org.codehaus.plexus.",
        "[error] \tat java.base/jdk.internal.reflect.",
        "[error]         at java.base/jdk.internal.reflect.",
        "[error] to see the full stack trace",
        "[error] re-run maven using the -x",
        "[error] for more information about the errors",
        "[error] [help ",
        "compiling ",
        "downloading ",
        "downloaded ",
        "updating ",
        "locking ",
        "fetching ",
    )
    kept: List[str] = []
    for line in non_xml_raw.splitlines():
        stripped = line.strip().lower()
        if any(stripped.startswith(p) for p in noisy_prefixes):
            continue
        kept.append(line)
    cleaned = "\n".join(kept).strip()

    if xml_block:
        xml_budget = max(600, int(max_chars * 0.72))
        if len(xml_block) > xml_budget:
            xml_block = xml_block[: xml_budget - 4].rstrip() + "\n..."
        rem_budget = max(250, max_chars - len(xml_block) - len(hint_suffix) - 6)
        rem_part = truncate_head_tail(cleaned, rem_budget) if len(cleaned) > rem_budget else cleaned
        combined_out = f"{xml_block}\n---\n{rem_part}" if rem_part else xml_block
        return f"{combined_out}{hint_suffix}".strip()

    budget = max(400, max_chars - len(hint_suffix))
    if len(cleaned) <= budget:
        return f"{cleaned}{hint_suffix}".strip()
    # Preserve both the head (~60%, early ERROR/FAIL tracebacks) and tail (~40%, final summary),
    # plus high-signal root-cause lines (e.g. Spring Boot MockMvc 500 JSON error bodies,
    # SQL syntax errors, Caused by:) that would otherwise fall inside the omitted middle slice.
    head_len = max(1, int(budget * 0.6))
    tail_len = max(1, budget - head_len)
    omitted_middle = cleaned[head_len:-tail_len] if len(cleaned) > head_len + tail_len else ""
    root_cause_markers = (
        "body = {",
        "resolved exception:",
        "caused by:",
        "syntax error in sql",
        "org.springframework.dao.",
        "assertionerror:",
        "--- fail:",
        "---- ",
        "panicked at",
        "assertion ",
        "left:",
        "right:",
        "test result: failed",
        "failures:",
    )
    excerpts: List[str] = []
    seen_excerpts: set[str] = set()
    for line in omitted_middle.splitlines():
        low = line.strip().lower()
        if any(marker in low for marker in root_cause_markers) or _GO_FAIL_LINE_RE.search(line):
            compact_line = line.strip()[:300]
            if compact_line not in seen_excerpts:
                seen_excerpts.add(compact_line)
                excerpts.append(compact_line)
                if len(excerpts) >= 16:
                    break
    if excerpts:
        excerpt_block = "\n".join(excerpts)
        max_excerpt_chars = max(200, int(budget * 0.35))
        if len(excerpt_block) > max_excerpt_chars:
            excerpt_block = excerpt_block[:max_excerpt_chars].rstrip()
        rem_budget = max(240, budget - len(excerpt_block) - 80)
        adj_head = max(120, int(rem_budget * 0.6))
        adj_tail = max(120, rem_budget - adj_head)
        omitted_count = max(0, len(cleaned) - adj_head - adj_tail)
        return (
            f"{cleaned[:adj_head]}"
            f"\n... [truncated {omitted_count} chars; root-cause excerpts:] ...\n"
            f"{excerpt_block}"
            f"\n...\n{cleaned[-adj_tail:]}{hint_suffix}"
        ).strip()
    return f"{truncate_head_tail(cleaned, budget)}{hint_suffix}".strip()


_JVM_TEST_ANNOTATION_RE = re.compile(
    r"@(?:Test|ParameterizedTest|RepeatedTest|TestFactory|TestTemplate)\b"
)
_JVM_TEST_HINT_RE = re.compile(
    r"@(?:DisplayName|SpringBootTest|WebMvcTest|DataJpaTest|ExtendWith)\b|\bvoid\s+\w+\s*\("
)
_PY_TEST_DEF_RE = re.compile(r"^\s*(?:async\s+)?def\s+test_\w+\s*\(", re.MULTILINE)
_PY_TEST_CLASS_RE = re.compile(
    r"^\s*class\s+(?:Test\w+|\w+Test\w*)\s*\(|unittest\.TestCase\b", re.MULTILINE
)


def find_unannotated_test_files(generated_files: Dict[str, str]) -> List[str]:
    """Detect test files whose executable test annotations/methods were stripped or omitted.

    Catches silent test disabling (e.g. removing ``@Test`` from JUnit ``*IT.java`` methods while
    leaving ``@DisplayName`` intact) so build/QA gates cannot pass by dropping test execution.
    """
    flagged: List[str] = []
    for rel_path, content in sorted(generated_files.items()):
        if not content or not is_test_file_path(rel_path):
            continue
        lower = rel_path.replace("\\", "/").lower()
        if lower.endswith((".java", ".kt")):
            if _JVM_TEST_HINT_RE.search(content) and not _JVM_TEST_ANNOTATION_RE.search(content):
                flagged.append(rel_path)
        elif lower.endswith(".py"):
            if _PY_TEST_CLASS_RE.search(content) and not _PY_TEST_DEF_RE.search(content):
                flagged.append(rel_path)
        elif lower.endswith("_test.go"):
            if not _GO_TEST_FUNC_RE.search(content):
                flagged.append(rel_path)
    return flagged


def _is_jvm_compile_failure(output: str) -> bool:
    """Return True when Maven or Gradle output indicates a Java/Kotlin compilation failure."""
    lower = (output or "").lower()
    if "compilation error" in lower:
        return True
    if "maven-compiler-plugin" in lower and "compilation failure" in lower:
        return True
    if "task :compilejava failed" in lower or "task :compiletestjava failed" in lower:
        return True
    return False


def _iter_junit_xml_files(sandbox_dir: Path) -> Iterator[Path]:
    """Yield JUnit ``TEST-*.xml`` files from root and multi-module Maven/Gradle report dirs."""
    seen: set[Path] = set()
    skip_dirs = {".git", ".swainiti", "node_modules", ".venv", "venv", "__pycache__"}
    for dirpath, dirnames, filenames in os.walk(sandbox_dir):
        dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
        cur = Path(dirpath)
        parts_lower = {p.lower() for p in cur.parts}
        in_surefire = cur.name.lower() in {"surefire-reports", "failsafe-reports"}
        in_gradle = "test-results" in parts_lower
        if not (in_surefire or in_gradle):
            continue
        for fname in sorted(filenames):
            if fname.startswith("TEST-") and fname.endswith(".xml"):
                xml_path = cur / fname
                if xml_path not in seen:
                    seen.add(xml_path)
                    yield xml_path


def _parse_junit_xml_reports(sandbox_dir: Path) -> Tuple[int, int, int, int]:
    """Read standard Maven Surefire / Gradle JUnit XML reports (single- and multi-module)."""
    total_run = total_fail = total_err = total_skip = 0
    for xml_file in _iter_junit_xml_files(sandbox_dir):
        try:
            head = xml_file.read_text(encoding="utf-8", errors="replace")[:2048]
        except OSError:
            continue
        m = _JUNIT_TESTSUITE_RE.search(head)
        if not m:
            continue
        attrs = {k.lower(): int(v) for k, v in _XML_ATTR_RE.findall(m.group(1))}
        total_run += attrs.get("tests", 0)
        total_fail += attrs.get("failures", 0)
        total_err += attrs.get("errors", 0)
        total_skip += attrs.get("skipped", 0)
    return total_run, total_fail, total_err, total_skip


def _parse_xml_string_attrs(raw_attrs: str) -> Dict[str, str]:
    parsed: Dict[str, str] = {}
    for key, dq_val, sq_val in _XML_STRING_ATTR_RE.findall(raw_attrs or ""):
        parsed[key.lower()] = html.unescape(dq_val if dq_val != "" else sq_val)
    return parsed


_JUNIT_SKIP_FRAME_PREFIXES = (
    "at org.junit.",
    "at app//org.junit.",
    "at org.hamcrest.",
    "at app//org.hamcrest.",
    "at org.springframework.test.",
    "at app//org.springframework.test.",
    "at org.gradle.",
    "at org.apache.maven.",
    "at java.base/",
    "at java.base@",
    "at jdk.internal.",
    "at sun.reflect.",
)


def _format_junit_failure_entry(short_class: str, tc_name: str, fail_match: re.Match[str]) -> str:
    f_attrs = _parse_xml_string_attrs(fail_match.group(2))
    f_body = html.unescape(fail_match.group(3) or "").strip()
    f_type = f_attrs.get("type", "").strip()
    f_msg = " ".join((f_attrs.get("message") or "").split())
    if not f_msg and f_body:
        f_msg = " ".join(f_body.splitlines()[:3])

    detail_lines = [f"- {short_class} > {tc_name}:"]
    if f_msg:
        detail_lines.append(f"  {f_msg[:360]}")
    elif f_type:
        detail_lines.append(f"  {f_type}")

    caused_by_seen = 0
    app_frames_seen = 0
    for raw_line in f_body.splitlines():
        sline = raw_line.strip()
        if not sline:
            continue
        low = sline.lower()
        if low.startswith("caused by:") and caused_by_seen < 2:
            if sline[:80] not in f_msg:
                detail_lines.append(f"  {sline[:260]}")
                caused_by_seen += 1
        elif low.startswith("at ") and app_frames_seen < 3:
            if not any(low.startswith(p) for p in _JUNIT_SKIP_FRAME_PREFIXES):
                detail_lines.append(f"    {sline[:220]}")
                app_frames_seen += 1
    return "\n".join(detail_lines)


def _iter_junit_xml_failures(sandbox_dir: Path) -> Iterator[str]:
    for xml_file in _iter_junit_xml_files(sandbox_dir):
        try:
            content = xml_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for tc_match in _JUNIT_TESTCASE_RE.finditer(content):
            tc_attrs = _parse_xml_string_attrs(tc_match.group(1))
            classname = tc_attrs.get("classname", xml_file.stem.removeprefix("TEST-"))
            short_class = classname.rsplit(".", 1)[-1] if classname else "Test"
            tc_name = tc_attrs.get("name", "unknown")
            for fail_match in _JUNIT_FAILURE_RE.finditer(tc_match.group(2)):
                yield _format_junit_failure_entry(short_class, tc_name, fail_match)


def _extract_junit_xml_failures(sandbox_dir: Path, max_failures: int = 12) -> str:
    """Extract concise per-test failure/error assertion details from Surefire/Gradle XML reports.

    Gradle's default console output omits expected-vs-actual assertion messages and prints verbose
    Hibernate/Spring logs that truncate earlier failing suites; reading ``TEST-*.xml`` directly
    recovers exact assertion messages and application stack frames for both Maven and Gradle.
    """
    entries = list(itertools.islice(_iter_junit_xml_failures(sandbox_dir), max_failures))
    if not entries:
        return ""
    return "\n".join([_JUNIT_XML_HEADER, *entries, _JUNIT_XML_FOOTER])


def _parse_test_counts(output: str) -> Tuple[int, int, int, int]:
    """Extract ``(tests_run, failures, errors, skipped)`` from Surefire, Gradle, unittest, pytest, Vitest/Jest, Go, Cargo, or Node."""
    clean_output = _ANSI_ESCAPE_RE.sub("", output or "")
    if _is_jvm_compile_failure(clean_output):
        return 0, 0, 0, 0

    surefire_matches = _SUREFIRE_SUMMARY_RE.findall(clean_output)
    if surefire_matches:
        # The last Surefire summary line is the aggregated Results total across all test classes
        ran_s, fail_s, err_s, skip_s = surefire_matches[-1]
        return int(ran_s), int(fail_s), int(err_s), int(skip_s) if skip_s else 0

    m_gradle = _GRADLE_SUMMARY_RE.search(clean_output)
    if m_gradle:
        return (
            int(m_gradle.group(1)),
            int(m_gradle.group(2)) if m_gradle.group(2) else 0,
            0,
            int(m_gradle.group(3)) if m_gradle.group(3) else 0,
        )

    m_ran = _UNITTEST_RAN_RE.search(clean_output)
    if m_ran:
        ran = int(m_ran.group(1))
        m_fail = _UNITTEST_FAIL_RE.search(clean_output)
        m_err = _UNITTEST_ERR_RE.search(clean_output)
        m_skip = _UNITTEST_SKIP_RE.search(clean_output)
        return (
            ran,
            int(m_fail.group(1)) if m_fail else 0,
            int(m_err.group(1)) if m_err else 0,
            int(m_skip.group(1)) if m_skip else 0,
        )

    cargo_matches = _CARGO_TEST_SUMMARY_RE.findall(clean_output)
    if cargo_matches:
        passed = sum(int(p) for p, _, _ in cargo_matches)
        failed = sum(int(f) for _, f, _ in cargo_matches)
        skipped = sum(int(s) for _, _, s in cargo_matches)
        return passed + failed + skipped, failed, 0, skipped

    # Vitest / Jest summary line (e.g. "Tests  15 passed (15)" or "Tests: 2 failed, 10 passed, 12 total")
    # Checked before generic pytest regex so Vitest's "Test Files  2 passed" is not mistaken for Tests count.
    vitest_lines = _VITEST_JEST_TESTS_LINE_RE.findall(clean_output)
    if vitest_lines:
        tail = vitest_lines[-1]
        m_vp = _PYTEST_PASSED_RE.search(tail)
        m_vf = _PYTEST_FAILED_RE.search(tail)
        m_vs = _PYTEST_SKIPPED_RE.search(tail)
        if any((m_vp, m_vf, m_vs)):
            passed = int(m_vp.group(1)) if m_vp else 0
            failed = int(m_vf.group(1)) if m_vf else 0
            skipped = int(m_vs.group(1)) if m_vs else 0
            return passed + failed + skipped, failed, 0, skipped

    node_counts = dict(_NODE_TEST_COUNT_RE.findall(clean_output))
    if "tests" in node_counts:
        ran = int(node_counts["tests"])
        failed = int(node_counts.get("fail", "0"))
        skipped = int(node_counts.get("skipped", "0"))
        return ran, failed, 0, skipped

    m_p = _PYTEST_PASSED_RE.search(clean_output)
    m_f = _PYTEST_FAILED_RE.search(clean_output)
    m_e = _PYTEST_ERROR_RE.search(clean_output)
    m_s = _PYTEST_SKIPPED_RE.search(clean_output)
    if any((m_p, m_f, m_e, m_s)):
        passed = int(m_p.group(1)) if m_p else 0
        failed = int(m_f.group(1)) if m_f else 0
        errors = int(m_e.group(1)) if m_e else 0
        skipped = int(m_s.group(1)) if m_s else 0
        return passed + failed + errors + skipped, failed, errors, skipped

    go_entries = _GO_TEST_RESULT_RE.findall(clean_output)
    if go_entries:
        all_names = [name for _, name in go_entries]
        parent_names = {
            name for name in all_names if any(other.startswith(f"{name}/") for other in all_names)
        }
        leaf_entries = [(st, name) for st, name in go_entries if name not in parent_names]
        passed = sum(1 for st, _ in leaf_entries if st == "PASS")
        failed = sum(1 for st, _ in leaf_entries if st == "FAIL")
        skipped = sum(1 for st, _ in leaf_entries if st == "SKIP")
        return passed + failed + skipped, failed, 0, skipped

    go_ok_pkgs = len(_GO_PKG_OK_RE.findall(clean_output))
    go_fail_pkgs = len(_GO_PKG_FAIL_RE.findall(clean_output))
    if go_ok_pkgs or go_fail_pkgs:
        return go_ok_pkgs + go_fail_pkgs, go_fail_pkgs, 0, 0

    return 0, 0, 0, 0


def get_installed_python_test_tools() -> str:
    """Summarize Python test frameworks/plugins actually installed in ``sys.executable``."""
    installed = ["unittest (stdlib, including IsolatedAsyncioTestCase for async tests)"]
    missing = []
    for mod_name, label in (
        ("pytest", "pytest"),
        ("pytest_asyncio", "pytest-asyncio"),
        ("pytest_mock", "pytest-mock"),
    ):
        if importlib.util.find_spec(mod_name) is not None:
            installed.append(label)
        else:
            missing.append(label)
    summary = f"Installed Python test tools: {', '.join(installed)}."
    if missing:
        summary += (
            f" NOT installed (do NOT require or pass CLI flags for these): {', '.join(missing)}."
        )
    return summary


def _parse_safe_command(raw_cmd: str) -> Optional[List[str]]:
    """Parse a command string into argv only if it uses an allowlisted safe binary."""
    cleaned = (raw_cmd or "").strip()
    if not cleaned or any(tok in cleaned for tok in ("&&", "||", ";", "|", "`", "$(", ">", "<")):
        return None
    try:
        parts = shlex.split(cleaned)
    except ValueError:
        return None
    if not parts:
        return None
    head = parts[0]
    if head in ("python", "python3"):
        parts[0] = sys.executable
        return parts
    if head == "pytest" and (
        importlib.util.find_spec("pytest") is not None or _find_uv_executable() is not None
    ):
        return [sys.executable, "-m", "pytest", *parts[1:]]
    if head in _SAFE_TEST_BINARIES:
        return parts
    return None


def _extract_test_command_from_spec(spec_text: str) -> Optional[List[str]]:
    if not spec_text:
        return None
    match = _SPEC_TEST_CMD_RE.search(spec_text)
    if not match:
        return None
    return _parse_safe_command(match.group(1))


def is_test_file_path(filepath: str) -> bool:
    """Return True if ``filepath`` looks like an automated test source file."""
    norm = filepath.replace("\\", "/").lower()
    base = os.path.basename(norm)
    if (
        norm.startswith(("tests/", "src/test/"))
        or "/tests/" in norm
        or "/src/test/" in norm
        or "/__tests__/" in norm
    ):
        return True
    if base.startswith("test_") or base.endswith(
        (
            "_test.py",
            "test.java",
            "tests.java",
            "it.java",
            "itcase.java",
            "test.kt",
            "tests.kt",
            "it.kt",
            "itcase.kt",
            ".test.ts",
            ".test.js",
            ".spec.ts",
            ".spec.js",
            "_test.go",
        )
    ):
        return True
    return False


def has_test_files(generated_files: Dict[str, str], repo_path: str = "") -> bool:
    """Check whether any automated test files exist in staged output or target workspace."""
    if any(is_test_file_path(fp) for fp in generated_files):
        return True
    if repo_path and os.path.isdir(repo_path):
        for dirpath, dirnames, filenames in os.walk(repo_path):
            dirnames[:] = [d for d in dirnames if d not in _SKIP_COPY_DIRS]
            for fn in filenames:
                rel = os.path.relpath(os.path.join(dirpath, fn), repo_path)
                if is_test_file_path(rel):
                    return True
    return False


def _include_maven_integration_tests(cmd: List[str], sandbox_dir: Path) -> List[str]:
    """Ensure Maven ``test`` runs ``*IT``/``*ITCase`` integration tests when present.

    Maven Surefire skips ``*IT.java`` by default (leaving them for Failsafe ``verify``),
    so Spring Boot MockMvc/H2 integration tests would never execute under plain ``mvn test``.
    """
    if not cmd or cmd[0] not in ("mvn", "./mvnw", "mvnw"):
        return cmd
    if "test" not in cmd or "verify" in cmd:
        return cmd
    if any(arg.startswith("-Dtest=") for arg in cmd):
        return cmd
    has_it = False
    for dirpath, dirnames, filenames in os.walk(sandbox_dir):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_COPY_DIRS]
        norm_dir = dirpath.replace("\\", "/")
        if "/src/test" not in norm_dir:
            continue
        if any(fn.endswith(("IT.java", "IT.kt", "ITCase.java", "ITCase.kt")) for fn in filenames):
            has_it = True
            break
    if not has_it:
        return cmd
    return [*cmd, "-Dtest=*Test,*Tests,*IT,*ITCase", "-DfailIfNoTests=false"]


def _ensure_go_verbose_test(cmd: List[str]) -> List[str]:
    """Ensure ``go test`` runs with ``-v`` so individual test pass/fail counts are reported."""
    if len(cmd) < 2 or cmd[0] != "go" or cmd[1] != "test":
        return cmd
    if any(arg in ("-v", "-json") or arg.startswith("-v=") for arg in cmd[2:]):
        return cmd
    return [cmd[0], cmd[1], "-v", *cmd[2:]]


_DEP_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


def _parse_dep_package_name(spec: str) -> str:
    m = _DEP_NAME_RE.match(spec or "")
    return m.group(1) if m else ""


def _extract_pyproject_dependencies(sandbox_dir: Path) -> List[str]:
    """Extract declared Python dependency specifiers from ``pyproject.toml``."""
    pyproject = sandbox_dir / "pyproject.toml"
    if not pyproject.is_file():
        return []
    try:
        import tomllib

        data = tomllib.loads(pyproject.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return []

    raw_specs: List[str] = []
    project = data.get("project")
    if isinstance(project, dict):
        deps = project.get("dependencies")
        if isinstance(deps, list):
            raw_specs.extend(str(item).strip() for item in deps if isinstance(item, str))
        opt = project.get("optional-dependencies")
        if isinstance(opt, dict):
            for key in ("dev", "test", "tests", "testing"):
                group = opt.get(key)
                if isinstance(group, list):
                    raw_specs.extend(str(item).strip() for item in group if isinstance(item, str))

    dep_groups = data.get("dependency-groups")
    if isinstance(dep_groups, dict):
        for key in ("dev", "test", "tests", "testing"):
            group = dep_groups.get(key)
            if isinstance(group, list):
                raw_specs.extend(str(item).strip() for item in group if isinstance(item, str))

    tool_uv = (data.get("tool") or {}).get("uv") if isinstance(data.get("tool"), dict) else None
    if isinstance(tool_uv, dict):
        uv_dev = tool_uv.get("dev-dependencies")
        if isinstance(uv_dev, list):
            raw_specs.extend(str(item).strip() for item in uv_dev if isinstance(item, str))

    deduped: List[str] = []
    seen_names: set[str] = set()
    for spec in raw_specs:
        if not spec:
            continue
        pkg = _parse_dep_package_name(spec).lower().replace("_", "-")
        if not pkg or pkg in seen_names:
            continue
        seen_names.add(pkg)
        deduped.append(spec)
    return deduped


def _find_stdlib_deps_in_pyproject(deps: Sequence[str]) -> List[str]:
    """Return any Python standard-library module names mistakenly listed in ``pyproject.toml``."""
    stdlib: frozenset[str] = getattr(sys, "stdlib_module_names", frozenset())
    found: List[str] = []
    for spec in deps:
        pkg = _parse_dep_package_name(spec)
        if not pkg:
            continue
        norm = pkg.lower().replace("-", "_")
        if norm in stdlib:
            found.append(pkg)
    return found


def _missing_python_distributions(deps: Sequence[str]) -> List[str]:
    """Return dependency specifiers whose PyPI distribution is not installed in ``sys.executable``."""
    missing: List[str] = []
    for spec in deps:
        pkg = _parse_dep_package_name(spec)
        if not pkg:
            continue
        installed = False
        for candidate in (pkg, pkg.replace("_", "-"), pkg.replace("-", "_")):
            try:
                importlib.metadata.distribution(candidate)
                installed = True
                break
            except importlib.metadata.PackageNotFoundError:
                continue
        if not installed:
            missing.append(spec)
    return missing


def _find_uv_executable() -> Optional[str]:
    """Locate ``uv`` on ``PATH`` or standard user install directories."""
    if shutil.which("uv"):
        return "uv"
    uv_name = "uv.exe" if os.name == "nt" else "uv"
    home = Path.home()
    for candidate in (home / ".local" / "bin" / uv_name, home / ".cargo" / "bin" / uv_name):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def _uses_pytest_project(sandbox_dir: Path) -> bool:
    """Return True if ``sandbox_dir`` indicates a pytest-based Python test suite."""
    if (
        (sandbox_dir / "pytest.ini").is_file()
        or (sandbox_dir / "conftest.py").is_file()
        or (sandbox_dir / "tests" / "conftest.py").is_file()
    ):
        return True
    pyproject = sandbox_dir / "pyproject.toml"
    if pyproject.is_file():
        try:
            if "pytest" in pyproject.read_text(encoding="utf-8", errors="replace").lower():
                return True
        except OSError:
            pass
    pytest_import_re = re.compile(r"^\s*(?:import\s+pytest\b|from\s+pytest\s+import\b)", re.M)
    for py_path in sandbox_dir.rglob("*.py"):
        try:
            rel = py_path.relative_to(sandbox_dir).as_posix()
        except ValueError:
            continue
        if any(part in _SKIP_COPY_DIRS for part in py_path.relative_to(sandbox_dir).parts):
            continue
        if not is_test_file_path(rel):
            continue
        try:
            if pytest_import_re.search(py_path.read_text(encoding="utf-8", errors="replace")):
                return True
        except OSError:
            continue
    return False


def _maybe_wrap_python_with_uv(cmd: List[str], sandbox_dir: Path) -> List[str]:
    """Run Python tests via isolated ``uv run --no-project --with ...`` when third-party deps are missing."""
    if not cmd:
        return cmd
    head_base = os.path.basename(cmd[0]).lower()
    is_python_cmd = cmd[0] == sys.executable or head_base in (
        "python",
        "python3",
        "python.exe",
        "python3.exe",
    )
    if not is_python_cmd:
        return cmd
    uv_exe = _find_uv_executable()
    if not uv_exe:
        return cmd

    deps = _extract_pyproject_dependencies(sandbox_dir)
    stdlib_set = {name.lower().replace("-", "_") for name in _find_stdlib_deps_in_pyproject(deps)}
    third_party = [
        spec
        for spec in deps
        if _parse_dep_package_name(spec).lower().replace("-", "_") not in stdlib_set
    ]
    needs_pytest = "pytest" in cmd and importlib.util.find_spec("pytest") is None
    if not needs_pytest and (not third_party or not _missing_python_distributions(third_party)):
        return cmd

    with_args: List[str] = []
    seen_pkgs: set[str] = set()
    for spec in third_party:
        pkg = _parse_dep_package_name(spec).lower().replace("_", "-")
        if pkg not in seen_pkgs:
            seen_pkgs.add(pkg)
            with_args.extend(["--with", spec])
    if "pytest" in cmd and "pytest" not in seen_pkgs:
        with_args.extend(["--with", "pytest"])

    return [uv_exe, "run", "--no-project", *with_args, "python", *cmd[1:]]


def _normalize_test_command(cmd: List[str], sandbox_dir: Path) -> List[str]:
    normalized = _ensure_go_verbose_test(_include_maven_integration_tests(cmd, sandbox_dir))
    return _maybe_wrap_python_with_uv(normalized, sandbox_dir)


def resolve_test_command(
    sandbox_dir: Path,
    *,
    spec_text: str = "",
    tech_context: Optional[Dict[str, Any]] = None,
) -> Optional[List[str]]:
    """Determine the safest executable test command for ``sandbox_dir``."""
    # 1. Explicit brownfield discovered test command
    if isinstance(tech_context, dict):
        tc_cmd = tech_context.get("test_command")
        if isinstance(tc_cmd, str) and tc_cmd.strip():
            parsed = _parse_safe_command(tc_cmd)
            if parsed and (
                parsed[0] == sys.executable
                or shutil.which(parsed[0])
                or (sandbox_dir / parsed[0]).exists()
            ):
                return _normalize_test_command(parsed, sandbox_dir)

    # 2. Spec-provided test command
    spec_cmd = _extract_test_command_from_spec(spec_text)
    if spec_cmd:
        if spec_cmd[0] in ("./mvnw", "mvnw") and shutil.which("mvn"):
            wrapper_path = sandbox_dir / "mvnw"
            if not wrapper_path.is_file() or not os.access(wrapper_path, os.X_OK):
                return _normalize_test_command(["mvn", *spec_cmd[1:]], sandbox_dir)
        if spec_cmd[0] in ("./gradlew", "gradlew") and shutil.which("gradle"):
            wrapper_path = sandbox_dir / "gradlew"
            if not wrapper_path.is_file() or not os.access(wrapper_path, os.X_OK):
                return ["gradle", *spec_cmd[1:]]
        if (
            spec_cmd[0] == sys.executable
            or shutil.which(spec_cmd[0])
            or (sandbox_dir / spec_cmd[0]).exists()
        ):
            return _normalize_test_command(spec_cmd, sandbox_dir)

    # 3. Auto-detect by files in sandbox
    py_files = list(sandbox_dir.rglob("*.py"))
    if py_files:
        # Prefer pytest when configured/present; otherwise unittest discover (zero external deps)
        test_dir = "tests" if (sandbox_dir / "tests").is_dir() else "."
        can_run_pytest = (
            importlib.util.find_spec("pytest") is not None
            or shutil.which("pytest") is not None
            or _find_uv_executable() is not None
        )
        if _uses_pytest_project(sandbox_dir) and can_run_pytest:
            return _maybe_wrap_python_with_uv([sys.executable, "-m", "pytest", "-v"], sandbox_dir)
        return _maybe_wrap_python_with_uv(
            [sys.executable, "-m", "unittest", "discover", "-s", test_dir, "-v"], sandbox_dir
        )

    if (sandbox_dir / "go.mod").is_file() and shutil.which("go"):
        return ["go", "test", "-v", "./..."]

    if (sandbox_dir / "Cargo.toml").is_file() and shutil.which("cargo"):
        return ["cargo", "test"]

    if (sandbox_dir / "package.json").is_file() and shutil.which("npm"):
        return ["npm", "test"]

    if (sandbox_dir / "pom.xml").is_file():
        if (sandbox_dir / "mvnw").is_file() and os.name == "posix" and shutil.which("mvn"):
            return _include_maven_integration_tests(["mvn", "test"], sandbox_dir)
        if shutil.which("mvn"):
            return _include_maven_integration_tests(["mvn", "test"], sandbox_dir)

    if (
        (sandbox_dir / "build.gradle").is_file() or (sandbox_dir / "build.gradle.kts").is_file()
    ) and shutil.which("gradle"):
        return ["gradle", "test"]

    return None


@dataclass
class _TestExecutionOutcome:
    test_cmd_str: str
    rc: int
    stdout: str
    stderr: str
    timed_out: bool
    tests_run: int
    failures: int
    errors: int
    skipped: int


def _run_python_compile_gate(
    sandbox: Path, py_files: List[str], timeout_seconds: float, t0: float
) -> Tuple[str, Optional[BuildTestResult]]:
    """Run ``py_compile`` over all Python files in ``sandbox``."""
    if not py_files:
        return "", None

    compile_cmd = [sys.executable, "-m", "py_compile", *py_files]
    compile_cmd_str = " ".join(compile_cmd[:3]) + f" ({len(py_files)} files)"
    c_rc, c_out, c_err, c_to = _run_isolated_command(
        compile_cmd, cwd=sandbox, timeout_seconds=min(timeout_seconds, 30.0)
    )
    if c_rc == 0 and not c_to:
        return compile_cmd_str, None

    return compile_cmd_str, BuildTestResult(
        compiled=False,
        built=False,
        tests_passed=False,
        compile_command=compile_cmd_str,
        exit_code=c_rc,
        stdout=c_out,
        stderr=c_err,
        timed_out=c_to,
        duration_seconds=time.monotonic() - t0,
        summary=f"Compilation failed (exit {c_rc}): {(c_err or c_out).strip()[:300]}",
    )


def _node_dependency_signature(pkg_data: Dict[str, Any]) -> Dict[str, Any]:
    """Return dependency sections of a parsed ``package.json`` for cache/symlink comparison."""
    return {
        key: pkg_data.get(key)
        for key in ("dependencies", "devDependencies", "optionalDependencies", "workspaces")
        if pkg_data.get(key)
    }


def _is_npm_cache_eacces_error(stdout: str, stderr: str) -> bool:
    """Return True when ``npm install`` failed due to ``EACCES`` on ``~/.npm`` / ``_cacache``."""
    combined = f"{stdout}\n{stderr}".lower()
    if "eacces" not in combined and "permission denied" not in combined:
        return False
    return any(marker in combined for marker in (".npm", "_cacache", "npm_config_cache"))


def _is_interactive_tty() -> bool:
    """Return True when running on an interactive TTY without CI/non-interactive flags."""
    for env_key in ("CI", "SWAINITI_NON_INTERACTIVE"):
        if os.environ.get(env_key, "").strip().lower() in ("1", "true", "yes", "on"):
            return False
    stdin = getattr(sys, "stdin", None)
    isatty = getattr(stdin, "isatty", None)
    if not callable(isatty):
        return False
    try:
        return bool(isatty())
    except (OSError, ValueError):
        return False


def _prompt_npm_cache_eacces_action() -> str:
    """Prompt an interactive user to fix ``~/.npm`` ownership, use a temp cache, or abort."""
    console = Console()
    console.print(
        Panel(
            "[bold yellow]npm install failed with EACCES on ~/.npm / _cacache.[/bold yellow]\n\n"
            "Recommended permanent fix (run in another terminal):\n"
            f"  [bold cyan]{_NPM_CACHE_CHOWN_CMD}[/bold cyan]\n\n"
            "Options:\n"
            "  - [bold green]retry[/bold green]: Retry npm install with your default ~/.npm cache after running the fix\n"
            "  - [bold yellow]temp[/bold yellow]:  Retry once using a temporary isolated sandbox cache (NPM_CONFIG_CACHE)\n"
            "  - [bold red]abort[/bold red]: Stop and fail the QA build gate with this diagnostic",
            title="[bold yellow]npm Cache Permission Error (EACCES)[/bold yellow]",
            border_style="yellow",
        )
    )
    try:
        choice = str(
            Prompt.ask(
                "How would you like to proceed?",
                choices=["retry", "temp", "abort"],
                default="retry",
            )
        )
    except EOFError:
        return "temp"
    cleaned = choice.strip().lower()
    return cleaned if cleaned in ("retry", "temp", "abort") else "temp"


def _select_node_install_command(sandbox: Path) -> Optional[List[str]]:
    """Choose the best available Node package-manager install command for ``sandbox``."""
    if (sandbox / "pnpm-lock.yaml").is_file() and shutil.which("pnpm"):
        return ["pnpm", "install", "--prefer-offline"]
    if (sandbox / "yarn.lock").is_file() and shutil.which("yarn"):
        return ["yarn", "install", "--prefer-offline"]
    if shutil.which("npm"):
        return ["npm", "install", "--no-audit", "--no-fund", "--prefer-offline"]
    return None


def _run_node_build_gate(
    sandbox: Path,
    compile_cmd_str: str,
    timeout_seconds: float,
    t0: float,
    *,
    repo_path: str = "",
) -> Tuple[str, str, Optional[BuildTestResult]]:
    """Validate ``package.json``, hydrate ``node_modules`` in sandbox, and typecheck TypeScript."""
    pkg_file = sandbox / "package.json"
    if not pkg_file.is_file():
        return compile_cmd_str, "", None

    try:
        pkg_data = json.loads(pkg_file.read_text(encoding="utf-8"))
        if not isinstance(pkg_data, dict):
            raise ValueError("package.json root must be a JSON object")
    except Exception as exc:
        return (
            compile_cmd_str,
            "json.loads(package.json)",
            BuildTestResult(
                compiled=True,
                built=False,
                tests_passed=False,
                compile_command=compile_cmd_str,
                build_command="json.loads(package.json)",
                exit_code=1,
                stderr=f"Invalid package.json: {exc}",
                duration_seconds=time.monotonic() - t0,
                summary=f"Invalid package.json: {exc}",
            ),
        )

    build_steps: List[str] = []
    sandbox_deps = _node_dependency_signature(pkg_data)
    sandbox_nm = sandbox / "node_modules"

    if sandbox_deps and not sandbox_nm.exists():
        linked = False
        if repo_path:
            repo_root = Path(repo_path).resolve()
            repo_nm = repo_root / "node_modules"
            repo_pkg = repo_root / "package.json"
            if repo_nm.is_dir() and repo_pkg.is_file():
                try:
                    repo_pkg_data = json.loads(repo_pkg.read_text(encoding="utf-8"))
                    if (
                        isinstance(repo_pkg_data, dict)
                        and _node_dependency_signature(repo_pkg_data) == sandbox_deps
                    ):
                        os.symlink(repo_nm, sandbox_nm, target_is_directory=True)
                        linked = True
                        build_steps.append("symlink(node_modules)")
                except (OSError, ValueError):
                    linked = False

        if not linked:
            install_cmd = _select_node_install_command(sandbox)
            if install_cmd is not None:
                install_cmd_str = " ".join(install_cmd)
                build_steps.append(install_cmd_str)
                install_timeout = (
                    max(timeout_seconds, 120.0) if timeout_seconds >= 30.0 else timeout_seconds
                )
                i_rc, i_out, i_err, i_to = _run_isolated_command(
                    install_cmd, cwd=sandbox, timeout_seconds=install_timeout
                )
                saw_eacces_hint = False
                if (
                    i_rc != 0
                    and not i_to
                    and os.path.basename(str(install_cmd[0])).lower() in ("npm", "npm.cmd")
                    and not os.environ.get("NPM_CONFIG_CACHE", "").strip()
                    and _is_npm_cache_eacces_error(i_out, i_err)
                ):
                    saw_eacces_hint = True
                    logger.warning("%s", _NPM_CACHE_CHOWN_HINT)

                    def _retry_with_temp_cache() -> Tuple[int, str, str, bool]:
                        temp_cache_dir = sandbox / ".swainiti-npm-cache"
                        temp_cache_dir.mkdir(parents=True, exist_ok=True)
                        logger.warning(
                            "Retrying npm install with temporary isolated cache (NPM_CONFIG_CACHE=%s).",
                            temp_cache_dir,
                        )
                        build_steps.append(f"{install_cmd_str} (isolated NPM_CONFIG_CACHE)")
                        return _run_isolated_command(
                            install_cmd,
                            cwd=sandbox,
                            timeout_seconds=install_timeout,
                            extra_env={"NPM_CONFIG_CACHE": str(temp_cache_dir)},
                        )

                    if _is_interactive_tty():
                        for _ in range(_MAX_NPM_EACCES_USER_RETRIES):
                            action = _prompt_npm_cache_eacces_action()
                            if action == "retry":
                                build_steps.append(f"{install_cmd_str} (retry)")
                                i_rc, i_out, i_err, i_to = _run_isolated_command(
                                    install_cmd, cwd=sandbox, timeout_seconds=install_timeout
                                )
                                if (
                                    i_rc == 0
                                    or i_to
                                    or not _is_npm_cache_eacces_error(i_out, i_err)
                                ):
                                    break
                            elif action == "temp":
                                i_rc, i_out, i_err, i_to = _retry_with_temp_cache()
                                break
                            else:
                                break
                    else:
                        Console().print(
                            f"[bold yellow]Warning: {_NPM_CACHE_CHOWN_HINT}[/bold yellow]"
                        )
                        i_rc, i_out, i_err, i_to = _retry_with_temp_cache()
                if i_rc != 0 or i_to:
                    diag_err = (
                        f"{_NPM_CACHE_CHOWN_HINT}\n{i_err}".strip() if saw_eacces_hint else i_err
                    )
                    return (
                        compile_cmd_str,
                        " && ".join(build_steps),
                        BuildTestResult(
                            compiled=True,
                            built=False,
                            tests_passed=False,
                            compile_command=compile_cmd_str,
                            build_command=" && ".join(build_steps),
                            exit_code=i_rc,
                            stdout=i_out,
                            stderr=diag_err,
                            timed_out=i_to,
                            duration_seconds=time.monotonic() - t0,
                            summary=(
                                f"Node dependency install failed (exit {i_rc}): "
                                f"{(diag_err or i_out).strip()[:300]}"
                            ),
                        ),
                    )

    effective_compile = compile_cmd_str
    if (sandbox / "tsconfig.json").is_file():
        tsc_name = "tsc.cmd" if os.name == "nt" else "tsc"
        local_tsc = sandbox_nm / ".bin" / tsc_name
        tsc_bin = str(local_tsc) if local_tsc.is_file() else shutil.which("tsc")
        if tsc_bin:
            tsc_cmd = [tsc_bin, "--noEmit"]
            effective_compile = "tsc --noEmit"
            build_steps.append(effective_compile)
            t_rc, t_out, t_err, t_to = _run_isolated_command(
                tsc_cmd, cwd=sandbox, timeout_seconds=timeout_seconds
            )
            if t_rc != 0 or t_to:
                return (
                    effective_compile,
                    " && ".join(build_steps),
                    BuildTestResult(
                        compiled=False,
                        built=False,
                        tests_passed=False,
                        compile_command=effective_compile,
                        build_command=" && ".join(build_steps),
                        exit_code=t_rc,
                        stdout=t_out,
                        stderr=t_err,
                        timed_out=t_to,
                        duration_seconds=time.monotonic() - t0,
                        summary=(
                            f"TypeScript compilation failed (exit {t_rc}): "
                            f"{(t_err or t_out).strip()[:300]}"
                        ),
                    ),
                )

    return effective_compile, " && ".join(build_steps) or "json.loads(package.json)", None


def _run_language_build_gate(
    sandbox: Path,
    compile_cmd_str: str,
    timeout_seconds: float,
    t0: float,
    *,
    repo_path: str = "",
) -> Tuple[str, Optional[BuildTestResult]]:
    """Run stack-specific compile/manifest checks (Go, Cargo, Node/TypeScript, pyproject.toml)."""
    for manifest, tool, cmd, label in (
        ("go.mod", "go", ["go", "build", "./..."], "Go build"),
        ("Cargo.toml", "cargo", ["cargo", "check"], "Cargo check"),
    ):
        if (sandbox / manifest).is_file() and shutil.which(tool):
            build_cmd_str = " ".join(cmd)
            b_rc, b_out, b_err, b_to = _run_isolated_command(
                cmd, cwd=sandbox, timeout_seconds=timeout_seconds
            )
            if b_rc == 0 and not b_to:
                return build_cmd_str, None
            diag_err = b_err
            if tool == "cargo" and (sandbox / "rust-toolchain.toml").is_file():
                combined_err = f"{b_out}\n{b_err}".lower()
                if any(
                    marker in combined_err
                    for marker in (
                        "syncing channel updates",
                        "rust-toolchain",
                        "does not contain component",
                        "unknown component",
                    )
                ):
                    diag_err = (
                        f"{b_err}\n\n{_RUSTUP_TOOLCHAIN_HINT}".strip()
                        if b_err
                        else _RUSTUP_TOOLCHAIN_HINT
                    )
            return build_cmd_str, BuildTestResult(
                compiled=False,
                built=False,
                tests_passed=False,
                compile_command=compile_cmd_str,
                build_command=build_cmd_str,
                exit_code=b_rc,
                stdout=b_out,
                stderr=diag_err,
                timed_out=b_to,
                duration_seconds=time.monotonic() - t0,
                summary=f"{label} failed (exit {b_rc}): {(diag_err or b_out).strip()[:300]}",
            )

    if (sandbox / "package.json").is_file():
        _, node_build_cmd, node_failure = _run_node_build_gate(
            sandbox,
            compile_cmd_str,
            timeout_seconds,
            t0,
            repo_path=repo_path,
        )
        return node_build_cmd, node_failure

    if (sandbox / "pyproject.toml").is_file():
        try:
            import tomllib

            tomllib.loads((sandbox / "pyproject.toml").read_text(encoding="utf-8"))
        except Exception as exc:
            return "tomllib.loads(pyproject.toml)", BuildTestResult(
                compiled=True,
                built=False,
                tests_passed=False,
                compile_command=compile_cmd_str,
                build_command="tomllib.loads(pyproject.toml)",
                exit_code=1,
                stderr=f"Invalid pyproject.toml: {exc}",
                duration_seconds=time.monotonic() - t0,
                summary=f"Invalid pyproject.toml: {exc}",
            )
        stdlib_deps = _find_stdlib_deps_in_pyproject(_extract_pyproject_dependencies(sandbox))
        if stdlib_deps:
            bad = ", ".join(stdlib_deps)
            msg = (
                f"Invalid pyproject.toml: Python standard library module(s) must not be listed "
                f"in dependencies ({bad}). Remove them from pyproject.toml."
            )
            return "tomllib.loads(pyproject.toml)", BuildTestResult(
                compiled=True,
                built=False,
                tests_passed=False,
                compile_command=compile_cmd_str,
                build_command="tomllib.loads(pyproject.toml)",
                exit_code=1,
                stderr=msg,
                duration_seconds=time.monotonic() - t0,
                summary=msg,
            )
        return "tomllib.loads(pyproject.toml)", None

    return "", None


def _retry_zero_discovered_python_tests(
    sandbox: Path,
    py_files: List[str],
    timeout_seconds: float,
    outcome: _TestExecutionOutcome,
) -> _TestExecutionOutcome:
    """Retry directly against discovered Python test files when ``unittest discover`` finds 0."""
    py_test_files = [
        fp
        for fp in py_files
        if is_test_file_path(fp)
        and os.path.basename(fp).lower() not in {"__init__.py", "conftest.py"}
    ]
    if not py_test_files:
        return outcome

    can_run_pytest = (
        importlib.util.find_spec("pytest") is not None or _find_uv_executable() is not None
    )
    direct_cmd = _maybe_wrap_python_with_uv(
        [sys.executable, "-m", "unittest", "-v", *py_test_files], sandbox
    )
    pytest_cmd = (
        _maybe_wrap_python_with_uv([sys.executable, "-m", "pytest", "-v", *py_test_files], sandbox)
        if can_run_pytest
        else None
    )

    attempts: List[Tuple[str, List[str]]] = []
    if _uses_pytest_project(sandbox) and pytest_cmd is not None:
        attempts.append(("pytest", pytest_cmd))
        attempts.append(("unittest", direct_cmd))
    else:
        attempts.append(("unittest", direct_cmd))
        if pytest_cmd is not None:
            attempts.append(("pytest", pytest_cmd))

    for kind, cmd in attempts:
        r_rc, r_out, r_err, r_to = _run_isolated_command(
            cmd, cwd=sandbox, timeout_seconds=timeout_seconds
        )
        r_run, r_fail, r_errors, r_skip = _parse_test_counts(f"{r_out}\n{r_err}")
        meaningful_rc = r_rc not in (0, 5) if kind == "pytest" else r_rc != 0
        if r_run > 0 or meaningful_rc or r_to:
            return _TestExecutionOutcome(
                test_cmd_str=" ".join(cmd),
                rc=r_rc,
                stdout=r_out,
                stderr=r_err,
                timed_out=r_to,
                tests_run=r_run,
                failures=r_fail,
                errors=r_errors,
                skipped=r_skip,
            )

    return outcome


def _execute_test_command_with_retries(
    sandbox: Path, test_cmd: List[str], py_files: List[str], timeout_seconds: float
) -> Tuple[_TestExecutionOutcome, str]:
    """Execute ``test_cmd`` with pytest CLI-flag fallback, JUnit XML count recovery, and direct retry."""
    test_cmd_str = " ".join(test_cmd)
    rc, out, err, timed_out = _run_isolated_command(
        test_cmd, cwd=sandbox, timeout_seconds=timeout_seconds
    )
    # If a spec/config pytest command failed due to an uninstalled plugin CLI flag (exit 4),
    # retry cleanly with plain `python -m pytest -v` (or `unittest` if pytest is absent).
    if (
        rc == 4
        and not timed_out
        and "pytest" in test_cmd_str
        and "unrecognized arguments" in err.lower()
    ):
        fallback_base = (
            [sys.executable, "-m", "pytest", "-v"]
            if (importlib.util.find_spec("pytest") is not None or _find_uv_executable() is not None)
            else [
                sys.executable,
                "-m",
                "unittest",
                "discover",
                "-s",
                "tests" if (sandbox / "tests").is_dir() else ".",
                "-v",
            ]
        )
        fallback_cmd = _maybe_wrap_python_with_uv(fallback_base, sandbox)
        test_cmd_str = " ".join(fallback_cmd)
        rc, out, err, timed_out = _run_isolated_command(
            fallback_cmd, cwd=sandbox, timeout_seconds=timeout_seconds
        )

    combined = f"{out}\n{err}"
    tests_run, failures, errors, skipped = _parse_test_counts(combined)
    if not _is_jvm_compile_failure(combined):
        has_jvm_build = any(
            (sandbox / name).is_file() for name in ("pom.xml", "build.gradle", "build.gradle.kts")
        )
        if tests_run == 0 or has_jvm_build:
            xml_run, xml_fail, xml_err, xml_skip = _parse_junit_xml_reports(sandbox)
            if xml_run > tests_run or (tests_run == 0 and xml_run > 0):
                tests_run, failures, errors, skipped = xml_run, xml_fail, xml_err, xml_skip

    outcome = _TestExecutionOutcome(
        test_cmd_str=test_cmd_str,
        rc=rc,
        stdout=out,
        stderr=err,
        timed_out=timed_out,
        tests_run=tests_run,
        failures=failures,
        errors=errors,
        skipped=skipped,
    )
    if outcome.tests_run == 0 and not outcome.timed_out and py_files and outcome.rc in (0, 5):
        outcome = _retry_zero_discovered_python_tests(sandbox, py_files, timeout_seconds, outcome)
    return outcome, combined


def _classify_test_outcome(
    sandbox: Path,
    outcome: _TestExecutionOutcome,
    combined: str,
    py_files: List[str],
    compile_cmd_str: str,
    build_cmd_str: str,
    timeout_seconds: float,
    require_tests_run: bool,
    t0: float,
) -> BuildTestResult:
    """Translate a completed ``_TestExecutionOutcome`` into a ``BuildTestResult``."""
    elapsed = time.monotonic() - t0

    def _result(
        *,
        tests_passed: bool,
        summary: str,
        compiled: bool = True,
        built: bool = True,
        compile_command: str = compile_cmd_str,
        exit_code: int = outcome.rc,
        tests_run: int = outcome.tests_run,
        failures: int = outcome.failures,
        errors: int = outcome.errors,
        skipped: int = outcome.skipped,
        stderr: str = outcome.stderr,
        timed_out: bool = False,
    ) -> BuildTestResult:
        return BuildTestResult(
            compiled=compiled,
            built=built,
            tests_passed=tests_passed,
            compile_command=compile_command,
            build_command=build_cmd_str,
            test_command=outcome.test_cmd_str,
            exit_code=exit_code,
            tests_run=tests_run,
            failures=failures,
            errors=errors,
            skipped=skipped,
            stdout=outcome.stdout,
            stderr=stderr,
            timed_out=timed_out,
            duration_seconds=elapsed,
            summary=summary,
        )

    if outcome.timed_out:
        return _result(
            tests_passed=False,
            timed_out=True,
            summary=f"Test execution timed out after {timeout_seconds:.0f}s.",
        )

    if outcome.rc != 0 and _is_jvm_compile_failure(combined):
        return _result(
            compiled=False,
            built=False,
            tests_passed=False,
            compile_command=outcome.test_cmd_str,
            tests_run=0,
            failures=0,
            errors=0,
            skipped=0,
            summary=f"Compilation failed ({outcome.test_cmd_str}, exit={outcome.rc}).",
        )

    has_jvm_build = any(
        (sandbox / name).is_file() for name in ("pom.xml", "build.gradle", "build.gradle.kts")
    )
    if (
        require_tests_run
        and outcome.tests_run == 0
        and (py_files or has_jvm_build)
        and outcome.rc in (0, 5)
    ):
        return _result(
            tests_passed=False,
            exit_code=outcome.rc or 1,
            tests_run=0,
            failures=0,
            errors=0,
            skipped=0,
            stderr=outcome.stderr or "No tests were discovered or executed.",
            summary="0 tests discovered/executed; automated tests are mandatory.",
        )

    if not require_tests_run and outcome.tests_run == 0 and outcome.rc == 5:
        return _result(
            tests_passed=True,
            exit_code=0,
            tests_run=0,
            failures=0,
            errors=0,
            skipped=0,
            summary="Compile/build passed (0 tests collected; none required at this step).",
        )

    if outcome.rc != 0:
        xml_failures = _extract_junit_xml_failures(sandbox)
        enriched_err = (
            f"{xml_failures}\n\n{outcome.stderr}".strip() if xml_failures else outcome.stderr
        )
        return _result(
            tests_passed=False,
            stderr=enriched_err,
            summary=(
                f"Tests failed (exit={outcome.rc}, run={outcome.tests_run}, "
                f"failures={outcome.failures}, errors={outcome.errors})."
            ),
        )

    return _result(
        tests_passed=True,
        exit_code=0,
        summary=f"All {outcome.tests_run} test(s) passed (skipped={outcome.skipped}).",
    )


def run_build_and_tests(
    repo_path: str,
    generated_files: Dict[str, str],
    *,
    spec_text: str = "",
    tech_context: Optional[Dict[str, Any]] = None,
    timeout_seconds: float = 60.0,
    require_tests_run: bool = True,
    deleted_files: Optional[Sequence[str]] = None,
) -> BuildTestResult:
    """Compile, build, and execute automated tests inside an isolated temporary sandbox."""
    t0 = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="swainiti-qa-sandbox-") as tmpdir:
        sandbox = Path(tmpdir)
        _materialize_isolated_sandbox(
            sandbox, repo_path, generated_files, deleted_files=deleted_files
        )

        py_files = sorted(str(p.relative_to(sandbox)) for p in sandbox.rglob("*.py") if p.is_file())

        compile_cmd_str, compile_failure = _run_python_compile_gate(
            sandbox, py_files, timeout_seconds, t0
        )
        if compile_failure is not None:
            return compile_failure

        build_cmd_str, build_failure = _run_language_build_gate(
            sandbox, compile_cmd_str, timeout_seconds, t0, repo_path=repo_path
        )
        if build_failure is not None:
            return build_failure
        if not compile_cmd_str and "tsc --noEmit" in build_cmd_str:
            compile_cmd_str = "tsc --noEmit"

        test_cmd = resolve_test_command(sandbox, spec_text=spec_text, tech_context=tech_context)
        if not test_cmd:
            return BuildTestResult(
                compiled=True,
                built=True,
                tests_passed=not require_tests_run,
                compile_command=compile_cmd_str,
                build_command=build_cmd_str,
                test_command="",
                exit_code=0 if not require_tests_run else 2,
                duration_seconds=time.monotonic() - t0,
                summary=(
                    "No compatible test runner available for this project stack."
                    if require_tests_run
                    else "Compile/build passed; no test runner required."
                ),
            )

        outcome, combined = _execute_test_command_with_retries(
            sandbox, test_cmd, py_files, timeout_seconds
        )
        return _classify_test_outcome(
            sandbox,
            outcome,
            combined,
            py_files,
            compile_cmd_str,
            build_cmd_str,
            timeout_seconds,
            require_tests_run,
            t0,
        )
