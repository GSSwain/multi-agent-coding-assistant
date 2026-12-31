"""Zero-dependency authenticated execution bridge for containerized Swainiti.

Supports two mediated execution targets (configured when starting the bridge on
the host via ``local/scripts/swainiti-docker-devcontainer.{sh,ps1}``,
``local/scripts/swainiti-docker-host.{sh,ps1}``, or ``swainiti-host-exec``):

1. **Dev Container target (default, strongest isolation):**
   ``--target-container <name-or-id>`` mediates allowlisted tool lookups and
   commands via ``docker exec -w /workspace/<rel_cwd> <target_container> ...``
   into a locked-down project or ephemeral Dev Container. The Swainiti container
   never receives ``/var/run/docker.sock`` and the host never executes
   LLM-generated build or test code.

2. **Hardened host-tool target (explicit ``--host-tools`` opt-in):**
   Executes allowlisted development/build/test binaries on the host inside the
   mapped workspace with defense-in-depth guardrails:
   - per-session 256-bit Bearer token authentication (``hmac.compare_digest``),
   - strict binary allowlist + subcommand validation (blocks ``python -c``,
     ``node -e``, ``npm -g``, etc.) and ``shell=False``,
   - strict workspace path containment (blocks ``..`` and symlink escapes),
   - isolated per-workspace tool caches (``GRADLE_USER_HOME``,
     ``npm_config_cache``, ``GOPATH``, ``CARGO_HOME``), Gradle ``--no-daemon``,
     and ``npm install --ignore-scripts``,
   - OS-level filesystem write-jail via macOS ``sandbox-exec`` (denying host
     writes outside workspace sandbox/cache and blocking reads of ``~/.ssh``,
     ``~/.aws``, ``~/.gnupg``, and macOS Keychains) when available.
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

MAX_REQUEST_BYTES = 65_536
MAX_OUTPUT_CHARS = 512_000
MAX_TIMEOUT_SECONDS = 300.0
DEFAULT_TIMEOUT_SECONDS = 60.0
MAX_CMD_ARGS = 128
MAX_ARG_LENGTH = 512

# Strict safe CLI argument character set (rejects shell metacharacters, control chars, and newlines).
_SAFE_CLI_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_./:=,@+-[]<>~^"
# Strict safe path segment character set for workspace-relative paths (excludes separators & control chars).
_SAFE_PATH_SEGMENT_CHARS = (
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.:,@+- ()[]"
)


def _copy_safe_token(raw: str) -> str:
    """Validate and reconstruct ``raw`` strictly from static ``_SAFE_CLI_CHARS`` constants."""
    out: List[str] = []
    for ch in raw:
        matched: Optional[str] = None
        for allowed in _SAFE_CLI_CHARS:
            if ch == allowed:
                matched = allowed
                break
        if matched is None:
            raise PermissionError(f"Command argument contains disallowed characters: {raw!r}")
        out.append(matched)
    return "".join(out)


def _copy_safe_path_segment(raw: str) -> str:
    """Validate and reconstruct a single path segment strictly from static constants."""
    if not raw or raw in (".", ".."):
        raise PermissionError(f"Invalid relative path segment: {raw!r}")
    out: List[str] = []
    for ch in raw:
        matched: Optional[str] = None
        for allowed in _SAFE_PATH_SEGMENT_CHARS:
            if ch == allowed:
                matched = allowed
                break
        if matched is None:
            raise PermissionError(f"Path segment contains disallowed characters: {raw!r}")
        out.append(matched)
    return "".join(out)


def _reconstruct_contained_path(root_str: str, verified_abs_path: str) -> str:
    """Reconstruct a verified contained path from untainted ``root_str`` and static path chars."""
    rel_posix = os.path.relpath(verified_abs_path, root_str).replace("\\", "/")
    safe_parts = [_copy_safe_path_segment(part) for part in rel_posix.split("/") if part]
    if not safe_parts:
        raise PermissionError("Resolved wrapper path cannot point to workspace root.")
    return os.path.join(root_str, *safe_parts)


# Static canonical lookup maps so resolved executable names come exclusively from constants.
_CANONICAL_BINARIES: Dict[str, str] = {
    "python": "python",
    "python3": "python3",
    "pytest": "pytest",
    "uv": "uv",
    "node": "node",
    "npm": "npm",
    "npx": "npx",
    "pnpm": "pnpm",
    "yarn": "yarn",
    "tsc": "tsc",
    "go": "go",
    "cargo": "cargo",
    "rustc": "rustc",
    "java": "java",
    "javac": "javac",
    "mvn": "mvn",
    "gradle": "gradle",
    "dotnet": "dotnet",
    "ctest": "ctest",
    "cmake": "cmake",
    "make": "make",
    "ruby": "ruby",
    "bundle": "bundle",
    "php": "php",
    "composer": "composer",
    "mix": "mix",
    "dart": "dart",
    "flutter": "flutter",
    "swift": "swift",
}

_CANONICAL_WRAPPERS: Dict[str, str] = {
    "./mvnw": "mvnw",
    "mvnw": "mvnw",
    "./gradlew": "gradlew",
    "gradlew": "gradlew",
    "./node_modules/.bin/tsc": "node_modules/.bin/tsc",
    "node_modules/.bin/tsc": "node_modules/.bin/tsc",
    "./node_modules/.bin/vitest": "node_modules/.bin/vitest",
    "node_modules/.bin/vitest": "node_modules/.bin/vitest",
    "./node_modules/.bin/jest": "node_modules/.bin/jest",
    "node_modules/.bin/jest": "node_modules/.bin/jest",
}

ALLOWED_HOST_BINARIES: FrozenSet[str] = frozenset(
    set(_CANONICAL_BINARIES.keys()) | set(_CANONICAL_WRAPPERS.keys())
)
_WORKSPACE_RELATIVE_WRAPPERS: FrozenSet[str] = frozenset(_CANONICAL_WRAPPERS.keys())

_BLOCKED_PYTHON_FLAGS: FrozenSet[str] = frozenset({"-c", "--command"})
_BLOCKED_NODE_FLAGS: FrozenSet[str] = frozenset({"-e", "--eval", "-p", "--print"})
_BLOCKED_GLOBAL_NPM_FLAGS: FrozenSet[str] = frozenset({"-g", "--global"})


def _normalize_rel_path(raw: str) -> str:
    cleaned = (raw or "").strip().replace("\\", "/")
    if cleaned in ("", "."):
        return "."
    return cleaned


def _base_binary_name(binary: str) -> str:
    norm = (binary or "").strip().replace("\\", "/")
    base = norm.rsplit("/", 1)[-1].lower()
    for ext in (".exe", ".cmd", ".bat"):
        if base.endswith(ext):
            return base[: -len(ext)]
    return base


def _lookup_canonical_binary(binary: str) -> Optional[str]:
    """Return a static constant binary name if ``binary`` is allowlisted, else ``None``."""
    raw = (binary or "").strip()
    if not raw or "\x00" in raw:
        return None
    norm = raw.replace("\\", "/")
    if norm in _CANONICAL_WRAPPERS:
        return _CANONICAL_WRAPPERS[norm]
    if "/" in norm or "\\" in raw:
        return None
    base_no_ext = _base_binary_name(norm)
    return _CANONICAL_BINARIES.get(base_no_ext)


def _is_allowlisted_binary_name(binary: str) -> bool:
    return _lookup_canonical_binary(binary) is not None


def _sanitize_cli_args(args: Sequence[str]) -> List[str]:
    """Validate and normalize CLI arguments using an explicit safe-character allowlist.

    Normalizes Windows path separators (``\\`` -> ``/``) so relative workspace file paths
    from Windows test runners (e.g. ``tests\\test_math_ops.py``) work cross-platform.
    """
    if len(args) > MAX_CMD_ARGS:
        raise ValueError(f"Too many command arguments (max {MAX_CMD_ARGS}).")
    sanitized: List[str] = []
    for raw in args:
        arg = str(raw).replace("\\", "/")
        if not arg or len(arg) > MAX_ARG_LENGTH:
            raise PermissionError(f"Command argument is empty or too long: {arg!r}")
        sanitized.append(_copy_safe_token(arg))
    return sanitized


def validate_command_args(
    cmd: Sequence[str], *, strict_host_mode: bool = False
) -> Tuple[str, List[str]]:
    """Validate command binary and arguments, returning ``(canonical_head, sanitized_args)``."""
    if not isinstance(cmd, (list, tuple)) or not cmd:
        raise ValueError("cmd must be a non-empty list of strings.")
    str_cmd = [str(part) for part in cmd]
    if any("\x00" in part for part in str_cmd):
        raise ValueError("Null bytes are not permitted in command arguments.")

    head = str_cmd[0].strip()
    canonical = _lookup_canonical_binary(head)
    if canonical is None:
        raise PermissionError(f"Executable is not allowlisted: {head}")

    args = _sanitize_cli_args(str_cmd[1:])
    if not strict_host_mode:
        return canonical, args

    base = _base_binary_name(canonical)
    if base in ("python", "python3"):
        for arg in args:
            if arg in _BLOCKED_PYTHON_FLAGS or arg.startswith("-c"):
                raise PermissionError(
                    "Inline Python execution (-c) is blocked in hardened host-tools mode."
                )
    elif base == "node":
        for arg in args:
            if arg in _BLOCKED_NODE_FLAGS:
                raise PermissionError(
                    "Inline Node evaluation (-e/-p) is blocked in hardened host-tools mode."
                )
    elif base in ("npm", "pnpm", "yarn"):
        for arg in args:
            if arg in _BLOCKED_GLOBAL_NPM_FLAGS or arg == "global":
                raise PermissionError(
                    "Global package installation (-g/--global) is blocked in hardened host-tools mode."
                )
    return canonical, args


def _harden_host_command_args(binary_name: str, args: List[str]) -> List[str]:
    """Add safe non-persistent flags for host-executed Gradle/npm commands."""
    base = _base_binary_name(binary_name)
    hardened = list(args)
    if base in ("gradle", "gradlew"):
        if "--no-daemon" not in hardened and "--version" not in hardened and "-v" not in hardened:
            hardened.append("--no-daemon")
    elif base == "npm":
        if (
            hardened
            and hardened[0] in ("install", "i", "ci")
            and "--ignore-scripts" not in hardened
        ):
            hardened.append("--ignore-scripts")
    return hardened


def resolve_contained_cwd(workspace_root: Path, rel_cwd: str) -> Path:
    """Resolve ``rel_cwd`` under ``workspace_root``, rejecting escapes or absolute paths."""
    root_str = os.path.realpath(str(workspace_root))
    normalized = _normalize_rel_path(rel_cwd)
    if normalized == ".":
        return Path(root_str)
    if (
        normalized.startswith("/")
        or os.path.isabs(normalized)
        or (len(normalized) >= 2 and normalized[1] == ":")
    ):
        raise PermissionError("Absolute paths are not permitted for rel_cwd.")
    joined = os.path.normpath(os.path.join(root_str, normalized))
    if joined == root_str:
        return Path(root_str)
    if not joined.startswith(root_str + os.sep):
        raise PermissionError(f"Requested directory escapes workspace root: {rel_cwd}")
    real_full = os.path.realpath(joined)
    if real_full == root_str:
        return Path(root_str)
    if not real_full.startswith(root_str + os.sep):
        raise PermissionError(f"Requested directory escapes workspace root via symlink: {rel_cwd}")
    if not os.path.isdir(real_full):
        raise FileNotFoundError(f"Working directory does not exist on host: {rel_cwd}")
    return Path(real_full)


def _resolve_allowed_binary(binary: str, cwd: Path, workspace_root: Path) -> Optional[str]:
    """Validate ``binary`` against the allowlist and resolve its executable path on the host."""
    raw = (binary or "").strip()
    norm = raw.replace("\\", "/")
    root_str = os.path.realpath(str(workspace_root))
    cwd_str = os.path.realpath(str(cwd))
    if cwd_str != root_str and not cwd_str.startswith(root_str + os.sep):
        return None

    # Allow project-local wrappers strictly contained inside workspace_root using static rel literals.
    wrapper_rel = _CANONICAL_WRAPPERS.get(norm)
    if wrapper_rel is not None:
        full_cand = os.path.normpath(os.path.realpath(os.path.join(cwd_str, wrapper_rel)))
        if not full_cand.startswith(root_str + os.sep):
            return None
        if os.name == "nt":
            for suffix in (".cmd", ".bat", ".exe", ""):
                win_path = full_cand + suffix
                if win_path.startswith(root_str + os.sep) and os.path.isfile(win_path):
                    return _reconstruct_contained_path(root_str, win_path)
            return None
        if os.path.isfile(full_cand) and os.access(full_cand, os.X_OK):
            return _reconstruct_contained_path(root_str, full_cand)
        return None

    canonical = _lookup_canonical_binary(raw)
    if canonical is None:
        return None

    found = shutil.which(canonical)
    if found:
        return found
    if canonical == "python3" and os.name == "nt":
        found = shutil.which("python")
        if found:
            return found
    if canonical == "uv":
        uv_name = "uv.exe" if os.name == "nt" else "uv"
        home = Path.home()
        for candidate in (home / ".local" / "bin" / uv_name, home / ".cargo" / "bin" / uv_name):
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
    return None


def _kill_process_tree(proc: subprocess.Popen[str]) -> None:
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=3)
                return
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.terminate()
            try:
                proc.wait(timeout=3)
                return
            except subprocess.TimeoutExpired:
                proc.kill()
        proc.wait(timeout=3)
    except Exception:
        pass


def build_macos_seatbelt_profile(
    workspace_root: Path,
    tool_cache_dir: Path,
    temp_dir: Path,
) -> str:
    """Build a macOS Seatbelt (``sandbox-exec``) profile restricting host writes and secret reads."""

    def _sb_escape(path: Path) -> str:
        return str(path.resolve()).replace("\\", "\\\\").replace('"', '\\"')

    home = Path.home().resolve()
    ws_str = _sb_escape(workspace_root)
    cache_str = _sb_escape(tool_cache_dir)
    tmp_str = _sb_escape(temp_dir)

    deny_read_dirs = [
        home / ".ssh",
        home / ".aws",
        home / ".gnupg",
        home / ".kube",
        home / "Library" / "Keychains",
    ]
    deny_rules = "\n".join(
        f'(deny file-read* (subpath "{_sb_escape(secret_dir)}"))' for secret_dir in deny_read_dirs
    )

    return (
        "(version 1)\n"
        "(allow default)\n"
        f"{deny_rules}\n"
        "(deny file-write*)\n"
        f'(allow file-write* (subpath "{ws_str}"))\n'
        f'(allow file-write* (subpath "{cache_str}"))\n'
        f'(allow file-write* (subpath "{tmp_str}"))\n'
        '(allow file-write* (literal "/dev/null") (literal "/dev/tty"))\n'
    )


def _run_popen_captured(
    exec_cmd: Sequence[str],
    *,
    cwd: Path,
    env: Dict[str, str],
    timeout_seconds: float,
    display_cmd: Sequence[str],
) -> Dict[str, Any]:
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

    proc = subprocess.Popen(list(exec_cmd), **popen_kwargs)
    try:
        stdout, stderr = proc.communicate(timeout=timeout_seconds)
        return {
            "returncode": int(proc.returncode or 0),
            "stdout": (stdout or "")[:MAX_OUTPUT_CHARS],
            "stderr": (stderr or "")[:MAX_OUTPUT_CHARS],
            "timed_out": False,
        }
    except subprocess.TimeoutExpired:
        _kill_process_tree(proc)
        try:
            stdout, stderr = proc.communicate(timeout=2)
        except Exception:
            stdout, stderr = "", ""
        timeout_msg = f"Command timed out after {timeout_seconds:.0f}s: {' '.join(display_cmd)}"
        merged_err = f"{stderr}\n{timeout_msg}".strip() if stderr else timeout_msg
        return {
            "returncode": 124,
            "stdout": (stdout or "")[:MAX_OUTPUT_CHARS],
            "stderr": merged_err[:MAX_OUTPUT_CHARS],
            "timed_out": True,
        }
    except BaseException:
        _kill_process_tree(proc)
        raise


def _safe_container_cwd(workspace_root: Path, resolved_cwd: Path, target_workdir: str) -> str:
    root_str = os.path.realpath(str(workspace_root))
    cwd_str = os.path.realpath(str(resolved_cwd))
    base_wd = target_workdir.rstrip("/") or "/workspace"
    if cwd_str == root_str:
        return base_wd
    rel_posix = os.path.relpath(cwd_str, root_str).replace("\\", "/")
    safe_parts = [_copy_safe_path_segment(part) for part in rel_posix.split("/") if part]
    return f"{base_wd}/{'/'.join(safe_parts)}" if safe_parts else base_wd


def which_devcontainer_binary(
    workspace_root: Path,
    target_container: str,
    target_workdir: str,
    binary: str,
    *,
    rel_cwd: str = ".",
) -> Optional[str]:
    """Check whether an allowlisted ``binary`` exists inside ``target_container``."""
    raw = (binary or "").strip()
    norm = raw.replace("\\", "/")
    canonical = _lookup_canonical_binary(raw)
    if canonical is None:
        return None
    resolved_cwd = resolve_contained_cwd(workspace_root, rel_cwd)
    docker_bin = shutil.which("docker")
    if not docker_bin:
        return None

    wrapper_rel = _CANONICAL_WRAPPERS.get(norm)
    if wrapper_rel is not None:
        root_str = os.path.realpath(str(workspace_root))
        cwd_str = os.path.realpath(str(resolved_cwd))
        cand = os.path.normpath(os.path.join(cwd_str, wrapper_rel))
        if not cand.startswith(root_str + os.sep):
            return None
        return f"./{wrapper_rel}" if os.path.isfile(cand) else None

    base_wd = target_workdir.rstrip("/") or "/workspace"
    proc = subprocess.run(
        [
            docker_bin,
            "exec",
            "-w",
            base_wd,
            target_container,
            "sh",
            "-c",
            'command -v "$1"',
            "_",
            canonical,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=8.0,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip().splitlines()[0].strip()
    return None


def execute_devcontainer_command(
    workspace_root: Path,
    target_container: str,
    target_workdir: str,
    cmd: Sequence[str],
    *,
    rel_cwd: str = ".",
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """Execute an allowlisted command inside ``target_container`` via ``docker exec``."""
    canonical_head, safe_args = validate_command_args(cmd, strict_host_mode=False)
    resolved_cwd = resolve_contained_cwd(workspace_root, rel_cwd)

    docker_bin = shutil.which("docker")
    if not docker_bin:
        raise RuntimeError("docker CLI not found on host for Dev Container mediation.")

    container_cwd = _safe_container_cwd(workspace_root, resolved_cwd, target_workdir)
    effective_timeout = max(1.0, min(float(timeout_seconds), MAX_TIMEOUT_SECONDS))
    raw_head_norm = str(cmd[0]).strip().replace("\\", "/")
    dc_head = f"./{canonical_head}" if raw_head_norm in _CANONICAL_WRAPPERS else canonical_head

    exec_cmd = [
        docker_bin,
        "exec",
        "-w",
        container_cwd,
        "-e",
        "CI=true",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "PYTHONIOENCODING=utf-8",
        target_container,
        dc_head,
        *safe_args,
    ]
    return _run_popen_captured(
        exec_cmd,
        cwd=workspace_root,
        env=os.environ.copy(),
        timeout_seconds=effective_timeout,
        display_cmd=[dc_head, *safe_args],
    )


def execute_host_command(
    workspace_root: Path,
    cmd: Sequence[str],
    *,
    rel_cwd: str = ".",
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    sandbox_host: bool = True,
) -> Dict[str, Any]:
    """Execute an allowlisted command on the host inside ``workspace_root / rel_cwd``."""
    canonical_head, safe_args = validate_command_args(cmd, strict_host_mode=True)

    cwd = resolve_contained_cwd(workspace_root, rel_cwd)
    resolved_exe = _resolve_allowed_binary(str(cmd[0]), cwd, workspace_root)
    if not resolved_exe:
        raise PermissionError(
            f"Executable is not allowlisted or not found on host: {canonical_head}"
        )

    effective_timeout = max(1.0, min(float(timeout_seconds), MAX_TIMEOUT_SECONDS))
    hardened_args = _harden_host_command_args(canonical_head, safe_args)

    # Isolate host tool caches inside the workspace so host ~/.gradle, ~/.npm, etc. stay untouched.
    tool_cache_dir = (workspace_root.resolve() / ".swainiti" / ".tool-cache").resolve()
    tool_cache_dir.mkdir(parents=True, exist_ok=True)
    gradle_cache = tool_cache_dir / "gradle"
    npm_cache = tool_cache_dir / "npm"
    go_cache = tool_cache_dir / "go"
    cargo_cache = tool_cache_dir / "cargo"
    tmp_cache = tool_cache_dir / "tmp"
    for cache_dir in (gradle_cache, npm_cache, go_cache, cargo_cache, tmp_cache):
        cache_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["CI"] = "true"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["GRADLE_USER_HOME"] = str(gradle_cache)
    env["npm_config_cache"] = str(npm_cache)
    env["GOPATH"] = str(go_cache)
    env["CARGO_HOME"] = str(cargo_cache)
    env["TMPDIR"] = str(tmp_cache)
    if canonical_head == "uv":
        env.pop("VIRTUAL_ENV", None)

    root_str = os.path.realpath(str(workspace_root))
    cwd_str = os.path.realpath(str(cwd))
    extra_paths = [cwd_str]
    src_dir_str = os.path.normpath(os.path.join(cwd_str, "src"))
    if src_dir_str.startswith(root_str + os.sep) and os.path.isdir(src_dir_str):
        extra_paths.insert(0, src_dir_str)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(extra_paths + ([existing_pp] if existing_pp else []))

    exec_cmd = [resolved_exe, *hardened_args]
    profile_path: Optional[Path] = None
    try:
        if sandbox_host and sys.platform == "darwin" and shutil.which("sandbox-exec"):
            profile = build_macos_seatbelt_profile(workspace_root, tool_cache_dir, tmp_cache)
            fd, raw_path = tempfile.mkstemp(prefix="swainiti-sb-", suffix=".sb", dir=str(tmp_cache))
            profile_path = Path(raw_path)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(profile)
            exec_cmd = ["sandbox-exec", "-f", str(profile_path), *exec_cmd]

        return _run_popen_captured(
            exec_cmd,
            cwd=cwd,
            env=env,
            timeout_seconds=effective_timeout,
            display_cmd=[canonical_head, *hardened_args],
        )
    finally:
        if profile_path is not None:
            try:
                profile_path.unlink(missing_ok=True)
            except OSError:
                pass


def create_host_exec_server(
    workspace_root: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    token: Optional[str] = None,
    target_container: str = "",
    target_workdir: str = "/workspace",
    sandbox_host: bool = True,
) -> Tuple[ThreadingHTTPServer, str]:
    """Create a bound ``ThreadingHTTPServer`` mediating Dev Container or hardened host execution."""
    resolved_root = workspace_root.resolve()
    auth_token = (token or "").strip() or secrets.token_urlsafe(32)
    container_target = (target_container or "").strip()
    container_workdir = (target_workdir or "/workspace").strip() or "/workspace"

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _is_authorized(self) -> bool:
            header = self.headers.get("Authorization", "")
            prefix = "Bearer "
            if not header.startswith(prefix):
                return False
            supplied = header[len(prefix) :].strip()
            return hmac.compare_digest(supplied, auth_token)

        def _read_json_body(self) -> Optional[Dict[str, Any]]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length header"})
                return None
            if length < 0 or length > MAX_REQUEST_BYTES:
                self._send_json(413, {"error": "Request body exceeds maximum size"})
                return None
            raw = self.rfile.read(length) if length else b"{}"
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except Exception:
                self._send_json(400, {"error": "Malformed JSON payload"})
                return None
            if not isinstance(parsed, dict):
                self._send_json(400, {"error": "JSON body must be an object"})
                return None
            return parsed

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                if not self._is_authorized():
                    self._send_json(401, {"error": "Unauthorized"})
                    return
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "platform": sys.platform,
                        "mode": "devcontainer" if container_target else "host",
                        "sandbox_host": bool(sandbox_host) and not bool(container_target),
                    },
                )
                return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._is_authorized():
                self._send_json(401, {"error": "Unauthorized"})
                return
            payload = self._read_json_body()
            if payload is None:
                return

            if self.path == "/which":
                executable = str(payload.get("executable") or "").strip()
                rel_cwd = str(payload.get("rel_cwd") or ".")
                try:
                    if container_target:
                        found = which_devcontainer_binary(
                            resolved_root,
                            container_target,
                            container_workdir,
                            executable,
                            rel_cwd=rel_cwd,
                        )
                    else:
                        cwd = resolve_contained_cwd(resolved_root, rel_cwd)
                        found = _resolve_allowed_binary(executable, cwd, resolved_root)
                except (PermissionError, FileNotFoundError) as exc:
                    self._send_json(403, {"error": str(exc)})
                    return
                self._send_json(200, {"found": bool(found), "path": found or ""})
                return

            if self.path == "/exec":
                cmd = payload.get("cmd")
                rel_cwd = str(payload.get("rel_cwd") or ".")
                raw_timeout = payload.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS)
                try:
                    timeout_val = float(raw_timeout)
                except (TypeError, ValueError):
                    self._send_json(400, {"error": "timeout_seconds must be numeric"})
                    return
                try:
                    cmd_list = cmd if isinstance(cmd, list) else []
                    if container_target:
                        result = execute_devcontainer_command(
                            resolved_root,
                            container_target,
                            container_workdir,
                            cmd_list,
                            rel_cwd=rel_cwd,
                            timeout_seconds=timeout_val,
                        )
                    else:
                        result = execute_host_command(
                            resolved_root,
                            cmd_list,
                            rel_cwd=rel_cwd,
                            timeout_seconds=timeout_val,
                            sandbox_host=sandbox_host,
                        )
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                except PermissionError as exc:
                    self._send_json(403, {"error": str(exc)})
                    return
                except FileNotFoundError as exc:
                    self._send_json(404, {"error": str(exc)})
                    return
                except Exception as exc:
                    self._send_json(500, {"error": f"Execution error: {exc}"})
                    return
                self._send_json(200, result)
                return

            self._send_json(404, {"error": "Not found"})

    server = ThreadingHTTPServer((host, port), _Handler)
    return server, auth_token


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the authenticated Dev Container / host tool execution bridge for Swainiti."
    )
    parser.add_argument(
        "--workspace",
        default=".",
        help="Host workspace root directory mapped to /workspace inside Swainiti and Dev Container.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host address (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="TCP port to listen on (0 selects an available ephemeral port).",
    )
    parser.add_argument(
        "--target-container",
        default="",
        help=(
            "Target Dev Container name or ID. When set, all allowlisted commands run "
            "inside this container via `docker exec` instead of on the host."
        ),
    )
    parser.add_argument(
        "--target-workdir",
        default="/workspace",
        help="Workspace mount path inside --target-container (default: /workspace).",
    )
    parser.add_argument(
        "--no-host-sandbox",
        action="store_true",
        help="Disable macOS sandbox-exec write-jail in opt-in host-tools mode.",
    )
    parser.add_argument(
        "--token-env",
        default="SWAINITI_HOST_EXEC_TOKEN",
        help="Environment variable name to read a pre-generated token from (optional).",
    )
    parser.add_argument(
        "--ready-file",
        default="",
        help="Optional path where JSON {host, port, token} is written once listening.",
    )
    parser.add_argument(
        "--token-file",
        default="",
        help="Optional path where only the raw Bearer token is written with 0600 permissions.",
    )
    args = parser.parse_args(argv)

    workspace = Path(args.workspace).resolve()
    if not workspace.is_dir():
        print(f"Error: workspace directory does not exist: {workspace}", file=sys.stderr)
        return 2

    env_token = os.environ.get(args.token_env, "").strip() if args.token_env else ""
    server, token = create_host_exec_server(
        workspace,
        host=args.host,
        port=args.port,
        token=env_token or None,
        target_container=args.target_container,
        target_workdir=args.target_workdir,
        sandbox_host=not args.no_host_sandbox,
    )
    bound_host, bound_port = server.server_address[:2]

    if args.token_file:
        token_path = Path(args.token_file)
        token_path.parent.mkdir(parents=True, exist_ok=True)
        tfd = os.open(str(token_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(tfd, "w", encoding="utf-8") as tfh:
            tfh.write(token)

    info = {
        "host": bound_host,
        "port": bound_port,
        "token": token,
        "mode": "devcontainer" if args.target_container else "host",
    }
    if args.ready_file:
        ready_path = Path(args.ready_file)
        ready_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(ready_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(info, fh)
    else:
        print(json.dumps(info), flush=True)

    def _handle_signal(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
