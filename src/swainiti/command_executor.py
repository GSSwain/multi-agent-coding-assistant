"""Pluggable command execution and tool discovery backend for Swainiti.

Supports three execution modes (configured via ``SWAINITI_EXEC_MODE``):
- ``local`` (default): run build/test/probe commands directly in the current
  host/container environment via ``subprocess.Popen``.
- ``host-bridge``: when Swainiti runs inside a Docker container with a host
  workspace bind-mounted to ``/workspace``, delegate allowlisted tool discovery
  and execution over an authenticated loopback/gateway HTTP bridge
  (``SWAINITI_HOST_EXEC_URL`` + ``SWAINITI_HOST_EXEC_TOKEN``) so host-installed
  toolchains (SDKMAN JDKs, nvm Node, Maven, Gradle, Go, Rust, etc.) run
  directly against the shared workspace.
- ``devcontainer``: delegate tool discovery and execution into a project's
  running Dev Container (``SWAINITI_DEVCONTAINER_CONTAINER`` via ``docker exec``)
  or Dev Container workspace (``SWAINITI_DEVCONTAINER_WORKSPACE`` via
  ``devcontainer exec``).
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REMOTE_WHICH_CACHE: Dict[Tuple[str, str], Optional[str]] = {}
_LOCAL_BRIDGE_HOSTS = frozenset(
    {
        "localhost",
        "127.0.0.1",
        "::1",
        "host.docker.internal",
        "gateway.docker.internal",
    }
)
_PROXY_ENV_VARS = (
    "HTTP_PROXY",
    "http_proxy",
    "HTTPS_PROXY",
    "https_proxy",
    "ALL_PROXY",
    "all_proxy",
)


def clear_executor_caches() -> None:
    """Clear cached remote tool lookups (primarily for tests)."""
    _REMOTE_WHICH_CACHE.clear()


def _read_bridge_token() -> str:
    """Read bridge Bearer token from ``SWAINITI_HOST_EXEC_TOKEN_FILE`` (preferred) or env var."""
    token_file = os.environ.get("SWAINITI_HOST_EXEC_TOKEN_FILE", "").strip()
    if token_file:
        try:
            secret = Path(token_file).read_text(encoding="utf-8").strip()
            if secret:
                return secret
        except OSError:
            pass
    return os.environ.get("SWAINITI_HOST_EXEC_TOKEN", "").strip()


def get_exec_mode() -> str:
    """Resolve the active command execution mode: ``local``, ``host-bridge``, or ``devcontainer``."""
    raw = os.environ.get("SWAINITI_EXEC_MODE", "auto").strip().lower()
    if raw in ("local", "host-bridge", "devcontainer"):
        return raw
    if os.environ.get("SWAINITI_HOST_EXEC_URL", "").strip() and _read_bridge_token():
        return "host-bridge"
    if (
        os.environ.get("SWAINITI_DEVCONTAINER_CONTAINER", "").strip()
        or os.environ.get("SWAINITI_DEVCONTAINER_WORKSPACE", "").strip()
    ):
        return "devcontainer"
    return "local"


def uses_external_executor() -> bool:
    """Return True when build/test/probe commands execute outside the local Swainiti process."""
    return get_exec_mode() != "local"


def _workspace_root_path(repo_path: Optional[Path] = None) -> Path:
    configured = os.environ.get("SWAINITI_CONTAINER_WORKSPACE", "").strip()
    if configured:
        return Path(configured).resolve()
    if repo_path is not None:
        return repo_path.resolve()
    return Path.cwd().resolve()


def _to_workspace_rel_path(target_dir: Path, *, repo_path: Optional[Path] = None) -> str:
    root = _workspace_root_path(repo_path)
    resolved = target_dir.resolve()
    try:
        rel = resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"Directory {resolved} is outside workspace root {root}; "
            "external command execution requires a shared workspace path."
        ) from exc
    posix = rel.as_posix()
    return "." if posix in ("", ".") else posix


def _open_bridge_url(req: urllib.request.Request, timeout: float) -> Any:
    has_proxy_env = any(bool(os.environ.get(var, "").strip()) for var in _PROXY_ENV_VARS)
    is_real_urlopen = getattr(urllib.request.urlopen, "__module__", "") == "urllib.request"
    try:
        host = (urllib.parse.urlparse(req.full_url).hostname or "").strip().lower()
    except Exception:
        host = ""
    if has_proxy_env and is_real_urlopen and host in _LOCAL_BRIDGE_HOSTS:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


def _bridge_post_json(
    endpoint: str, payload: Dict[str, Any], *, timeout: float
) -> Tuple[int, Dict[str, Any]]:
    base_url = os.environ.get("SWAINITI_HOST_EXEC_URL", "").strip().rstrip("/")
    token = _read_bridge_token()
    if not base_url or not token:
        raise RuntimeError(
            "Bridge mode requires SWAINITI_HOST_EXEC_URL and SWAINITI_HOST_EXEC_TOKEN_FILE (or SWAINITI_HOST_EXEC_TOKEN)."
        )
    url = f"{base_url}{endpoint}"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
    )
    try:
        with _open_bridge_url(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200))
            raw = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw) if raw.strip() else {}
            return status, data if isinstance(data, dict) else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            data = json.loads(raw)
        except Exception:
            data = {"error": raw or str(exc)}
        return int(exc.code), data if isinstance(data, dict) else {"error": str(exc)}


def _normalize_remote_executable(executable: str) -> str:
    """Translate container-internal ``sys.executable`` into a portable ``python3`` lookup."""
    if executable == sys.executable:
        return "python3"
    return executable


def _devcontainer_exec_prefix(rel_cwd: str) -> Optional[List[str]]:
    container = os.environ.get("SWAINITI_DEVCONTAINER_CONTAINER", "").strip()
    if container:
        dc_workdir = (
            os.environ.get("SWAINITI_DEVCONTAINER_WORKDIR", "/workspace").strip().rstrip("/")
        )
        target_cwd = dc_workdir if rel_cwd in ("", ".") else f"{dc_workdir}/{rel_cwd}"
        docker_bin = shutil.which("docker")
        if not docker_bin:
            return None
        return [docker_bin, "exec", "-w", target_cwd, container]

    dc_workspace = os.environ.get("SWAINITI_DEVCONTAINER_WORKSPACE", "").strip()
    if dc_workspace:
        dc_cli = shutil.which("devcontainer")
        if not dc_cli:
            return None
        return [dc_cli, "exec", "--workspace-folder", dc_workspace]

    return None


def which_tool(executable: str, *, cwd: Optional[Path] = None) -> Optional[str]:
    """Check whether ``executable`` is available in the active execution environment."""
    if not executable:
        return None
    mode = get_exec_mode()
    if mode == "local":
        if os.path.isabs(executable) and os.path.isfile(executable):
            return executable
        found = shutil.which(executable)
        if found:
            return found
        if executable == "uv":
            uv_name = "uv.exe" if os.name == "nt" else "uv"
            home = Path.home()
            for candidate in (
                home / ".local" / "bin" / uv_name,
                home / ".cargo" / "bin" / uv_name,
            ):
                if candidate.is_file() and os.access(candidate, os.X_OK):
                    return str(candidate)
        return None

    normalized = _normalize_remote_executable(executable)
    cache_key = (mode, normalized)
    if cache_key in _REMOTE_WHICH_CACHE:
        return _REMOTE_WHICH_CACHE[cache_key]

    resolved: Optional[str] = None
    if mode == "host-bridge":
        rel_cwd = "."
        if cwd is not None:
            try:
                rel_cwd = _to_workspace_rel_path(cwd)
            except ValueError:
                rel_cwd = "."
        try:
            status, data = _bridge_post_json(
                "/which",
                {"executable": normalized, "rel_cwd": rel_cwd},
                timeout=5.0,
            )
            if status == 200 and data.get("found"):
                resolved = str(data.get("path") or normalized)
        except Exception:
            resolved = None
    elif mode == "devcontainer":
        prefix = _devcontainer_exec_prefix(".")
        if prefix:
            try:
                proc = subprocess.run(
                    [*prefix, "sh", "-lc", f"command -v {shlex.quote(normalized)}"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=5.0,
                    check=False,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    resolved = proc.stdout.strip().splitlines()[0].strip()
            except Exception:
                resolved = None

    _REMOTE_WHICH_CACHE[cache_key] = resolved
    return resolved


def kill_process_tree(proc: subprocess.Popen[str]) -> None:
    """Terminate a subprocess and its process group cleanly."""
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


def _run_local_command(
    cmd: Sequence[str],
    *,
    cwd: Path,
    timeout_seconds: float = 60.0,
) -> Tuple[int, str, str, bool]:
    env = os.environ.copy()
    env["CI"] = "true"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if cmd and os.path.basename(str(cmd[0])).lower() in ("uv", "uv.exe"):
        env.pop("VIRTUAL_ENV", None)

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
        return int(proc.returncode or 0), stdout or "", stderr or "", False
    except subprocess.TimeoutExpired:
        kill_process_tree(proc)
        try:
            stdout, stderr = proc.communicate(timeout=2)
        except Exception:
            stdout, stderr = "", ""
        timeout_msg = f"Command timed out after {timeout_seconds:.0f}s: {' '.join(cmd)}"
        merged_err = f"{stderr}\n{timeout_msg}".strip() if stderr else timeout_msg
        return 124, stdout or "", merged_err, True
    except BaseException:
        kill_process_tree(proc)
        raise


def run_command(
    cmd: Sequence[str],
    *,
    cwd: Path,
    timeout_seconds: float = 60.0,
) -> Tuple[int, str, str, bool]:
    """Execute ``cmd`` in ``cwd`` via the active execution mode (local, host-bridge, devcontainer)."""
    mode = get_exec_mode()
    if mode == "local":
        return _run_local_command(cmd, cwd=cwd, timeout_seconds=timeout_seconds)

    str_cmd = [str(part) for part in cmd]
    if str_cmd:
        str_cmd[0] = _normalize_remote_executable(str_cmd[0])

    rel_cwd = _to_workspace_rel_path(cwd)

    if mode == "host-bridge":
        try:
            status, data = _bridge_post_json(
                "/exec",
                {
                    "cmd": str_cmd,
                    "rel_cwd": rel_cwd,
                    "timeout_seconds": float(timeout_seconds),
                },
                timeout=float(timeout_seconds) + 15.0,
            )
        except Exception as exc:
            return 1, "", f"Host execution bridge request failed: {exc}", False

        if status != 200:
            err = str(data.get("error") or f"Host bridge returned HTTP {status}")
            return 1, "", err, False

        return (
            int(data.get("returncode", 1)),
            str(data.get("stdout", "")),
            str(data.get("stderr", "")),
            bool(data.get("timed_out", False)),
        )

    if mode == "devcontainer":
        prefix = _devcontainer_exec_prefix(rel_cwd)
        if not prefix:
            return (
                1,
                "",
                "Dev Container executor is enabled but neither docker nor devcontainer CLI is available.",
                False,
            )
        # When using `devcontainer exec`, explicitly cd into rel_cwd if nested.
        if prefix[0].endswith("devcontainer") and rel_cwd not in ("", "."):
            full_cmd = [
                *prefix,
                "sh",
                "-lc",
                f"cd {shlex.quote(rel_cwd)} && {shlex.join(str_cmd)}",
            ]
        else:
            full_cmd = [*prefix, *str_cmd]
        return _run_local_command(full_cmd, cwd=cwd, timeout_seconds=timeout_seconds)

    return _run_local_command(cmd, cwd=cwd, timeout_seconds=timeout_seconds)


def create_qa_sandbox_dir(repo_path: str) -> tempfile.TemporaryDirectory[str]:
    """Create a QA sandbox directory visible to the active command executor.

    In ``local`` mode, creates a standard OS temporary directory. In
    ``host-bridge`` / ``devcontainer`` modes, places the temporary directory
    under ``<repo_path>/.swainiti/.qa-sandbox/`` so both the Swainiti container and the
    host or sibling Dev Container see the exact same bind-mounted files.
    """
    if not uses_external_executor():
        return tempfile.TemporaryDirectory(prefix="swainiti-qa-sandbox-")
    sandbox_parent = Path(repo_path).resolve() / ".swainiti" / ".qa-sandbox"
    sandbox_parent.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix="run-", dir=str(sandbox_parent))
