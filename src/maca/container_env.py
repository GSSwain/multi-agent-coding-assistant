"""Container environment detection, cgroup memory limits, and Ollama URL helpers.

Supports Docker, Podman, VS Code / JetBrains Dev Containers, DevPod, and GitHub
Codespaces without external dependencies.
"""

from __future__ import annotations

import os
import socket
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

DEFAULT_OLLAMA_API_URL: str = "http://localhost:11434"
DEFAULT_OLLAMA_PORT: int = 11434
_WILDCARD_BIND_HOSTS: frozenset[str] = frozenset({".".join(("0", "0", "0", "0")), "::"})

LOOPBACK_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})
CONTAINER_HOST_ALIASES: frozenset[str] = frozenset(
    {
        "host.docker.internal",
        "host.containers.internal",
        "gateway.docker.internal",
    }
)
CONTAINER_OLLAMA_CANDIDATES: Tuple[str, ...] = (
    "http://host.docker.internal:11434",
    "http://host.containers.internal:11434",
)

_CONTAINER_ENV_MARKERS: Tuple[str, ...] = (
    "REMOTE_CONTAINERS",
    "CODESPACES",
    "DEVCONTAINER",
    "DEVPOD",
    "KUBERNETES_SERVICE_HOST",
    "container",
)
_CONTAINER_CGROUP_TOKENS: Tuple[str, ...] = (
    "docker",
    "containerd",
    "kubepods",
    "podman",
    "libpod",
    "lxc",
)
_PROXY_ENV_VARS: Tuple[str, ...] = (
    "HTTP_PROXY",
    "http_proxy",
    "HTTPS_PROXY",
    "https_proxy",
    "ALL_PROXY",
    "all_proxy",
)

# Cgroup v1 reports "unlimited" using values near LONG_MAX (~9.2e18); anything >= 1 PiB
# is treated as effectively unbounded.
_UNLIMITED_MEMORY_SENTINEL_BYTES: int = 1 << 50


def is_running_in_container(
    *,
    env: Optional[Dict[str, str]] = None,
    dockerenv_path: Path = Path("/.dockerenv"),
    containerenv_path: Path = Path("/run/.containerenv"),
    cgroup_path: Path = Path("/proc/1/cgroup"),
) -> bool:
    """Return True when executing inside a Linux/OCI container or Dev Container."""
    active_env = os.environ if env is None else env
    explicit = active_env.get("MACA_IN_CONTAINER", "").strip().lower()
    if explicit in ("1", "true", "yes", "on"):
        return True
    if explicit in ("0", "false", "no", "off"):
        return False

    for marker in _CONTAINER_ENV_MARKERS:
        val = active_env.get(marker, "").strip().lower()
        if val and val not in ("0", "false", "no"):
            return True

    try:
        if dockerenv_path.exists() or containerenv_path.exists():
            return True
    except OSError:
        pass

    try:
        if cgroup_path.is_file():
            content = cgroup_path.read_text(encoding="utf-8", errors="ignore").lower()
            if any(token in content for token in _CONTAINER_CGROUP_TOKENS):
                return True
    except OSError:
        pass

    return False


def normalize_ollama_url(raw: str) -> str:
    """Normalize an ``OLLAMA_API_URL`` or ``OLLAMA_HOST`` value into an HTTP(S) base URL.

    Handles standard Ollama host forms such as:
    - ``http://host.docker.internal:11434/`` -> ``http://host.docker.internal:11434``
    - ``host.docker.internal:11434`` -> ``http://host.docker.internal:11434``
    - ``host.docker.internal`` -> ``http://host.docker.internal:11434``
    - ``0.0.0.0:11434`` or ``:11434`` -> ``http://127.0.0.1:11434``
    - ``[::]:11434`` -> ``http://127.0.0.1:11434``
    """
    value = (raw or "").strip()
    if not value:
        return DEFAULT_OLLAMA_API_URL

    had_scheme = "://" in value
    candidate = value if had_scheme else f"http://{value}"
    parsed = urllib.parse.urlparse(candidate)
    scheme = (parsed.scheme or "http").lower()
    host = (parsed.hostname or "").strip()

    try:
        port = parsed.port
    except ValueError:
        port = None

    if not host or host in _WILDCARD_BIND_HOSTS:
        host = "127.0.0.1"

    if port is None and not had_scheme:
        port = DEFAULT_OLLAMA_PORT

    host_fmt = f"[{host}]" if ":" in host and not host.startswith("[") else host
    netloc = f"{host_fmt}:{port}" if port is not None else host_fmt
    path = (parsed.path or "").rstrip("/")
    return f"{scheme}://{netloc}{path}"


def is_loopback_ollama_url(url: str) -> bool:
    """Return True when *url* targets a local loopback address."""
    try:
        host = (urllib.parse.urlparse(normalize_ollama_url(url)).hostname or "").strip().lower()
    except Exception:
        return False
    return host in LOOPBACK_HOSTS


def is_remote_ollama_url(url: str) -> bool:
    """Return True when *url* targets a non-loopback host (e.g. host gateway or sidecar)."""
    return not is_loopback_ollama_url(url)


def should_bypass_proxy_for_ollama_url(
    url: str,
    *,
    in_container: Optional[bool] = None,
) -> bool:
    """Return True when requests to *url* should bypass ``HTTP_PROXY`` / ``HTTPS_PROXY``.

    Bypasses proxies for:
    - Loopback addresses (``localhost``, ``127.0.0.1``, ``::1``)
    - Container host gateway aliases (``host.docker.internal``, ``host.containers.internal``,
      ``gateway.docker.internal``)
    - Single-label container sidecar service hostnames (e.g. ``http://ollama:11434``) when
      executing inside a container.

    Multi-label corporate/remote domains (e.g. ``ollama.corp.internal``) continue to
    respect configured HTTP proxy environment variables.
    """
    try:
        host = (urllib.parse.urlparse(url).hostname or "").strip().lower()
    except Exception:
        return False
    if not host:
        return False
    if host in LOOPBACK_HOSTS or host in CONTAINER_HOST_ALIASES:
        return True
    container_active = is_running_in_container() if in_container is None else in_container
    if container_active and "." not in host and ":" not in host:
        return True
    return False


def _probe_ollama_endpoint(url: str, timeout: float = 0.5) -> bool:
    """Return True if *url* responds with HTTP 200/204 on ``/api/tags``."""
    base = normalize_ollama_url(url).rstrip("/")
    parsed = urllib.parse.urlparse(base)
    host = (parsed.hostname or "").strip()
    if not host:
        return False
    port = parsed.port or (443 if parsed.scheme == "https" else 80)

    # Fast DNS/TCP check avoids waiting full HTTP timeouts on unresolvable aliases.
    try:
        socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError:
        return False

    req = urllib.request.Request(f"{base}/api/tags", method="GET")
    try:
        has_proxy_env = any(bool(os.environ.get(var, "").strip()) for var in _PROXY_ENV_VARS)
        is_real_urlopen = getattr(urllib.request.urlopen, "__module__", "") == "urllib.request"
        if has_proxy_env and is_real_urlopen and should_bypass_proxy_for_ollama_url(base):
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=timeout) as resp:
                return getattr(resp, "status", 0) in (200, 204)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return getattr(resp, "status", 0) in (200, 204)
    except Exception:
        return False


def resolve_ollama_api_url(
    *,
    env: Optional[Dict[str, str]] = None,
    persisted: Optional[Dict[str, str]] = None,
    probe_container_hosts: bool = True,
    probe_timeout: float = 0.4,
    in_container: Optional[bool] = None,
    candidates: Iterable[str] = CONTAINER_OLLAMA_CANDIDATES,
) -> str:
    """Resolve the Ollama HTTP API base URL with container-aware fallback.

    Precedence:
    1. ``OLLAMA_API_URL`` environment variable
    2. ``OLLAMA_HOST`` environment variable
    3. Persisted ``OLLAMA_API_URL`` / ``OLLAMA_HOST`` (from ``~/.maca/local_model.env``)
    4. Inside a container (when ``probe_container_hosts=True``): probe ``localhost:11434``,
       then host gateway aliases (``host.docker.internal:11434``,
       ``host.containers.internal:11434``) and return the first reachable endpoint.
    5. Default ``http://localhost:11434``.
    """
    active_env = os.environ if env is None else env
    for key in ("OLLAMA_API_URL", "OLLAMA_HOST"):
        raw = active_env.get(key, "").strip()
        if raw:
            return normalize_ollama_url(raw)

    if persisted:
        for key in ("OLLAMA_API_URL", "OLLAMA_HOST"):
            raw = str(persisted.get(key, "")).strip()
            if raw:
                return normalize_ollama_url(raw)

    container_active = (
        is_running_in_container(env=dict(active_env)) if in_container is None else in_container
    )
    if container_active and probe_container_hosts:
        if _probe_ollama_endpoint(DEFAULT_OLLAMA_API_URL, timeout=probe_timeout):
            return DEFAULT_OLLAMA_API_URL
        for candidate in candidates:
            if _probe_ollama_endpoint(candidate, timeout=probe_timeout):
                return normalize_ollama_url(candidate)

    return DEFAULT_OLLAMA_API_URL


def _parse_cgroup_limit_file(path: Path) -> Optional[int]:
    """Parse a Linux cgroup memory limit file, returning positive bytes or None if unlimited."""
    try:
        if not path.is_file():
            return None
        raw = path.read_text(encoding="utf-8", errors="ignore").strip().lower()
    except OSError:
        return None
    if not raw or raw == "max":
        return None
    try:
        val = int(raw)
    except ValueError:
        return None
    if val <= 0 or val >= _UNLIMITED_MEMORY_SENTINEL_BYTES:
        return None
    return val


def detect_cgroup_memory_limit_bytes(
    *,
    cgroup_v2_path: Path = Path("/sys/fs/cgroup/memory.max"),
    cgroup_v1_path: Path = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
    proc_self_cgroup: Path = Path("/proc/self/cgroup"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> Optional[int]:
    """Return the effective Linux cgroup v2 or v1 memory limit in bytes, or None if unbounded."""
    limits: list[int] = []

    v2_root = _parse_cgroup_limit_file(cgroup_v2_path)
    if v2_root is not None:
        limits.append(v2_root)

    # Check process-specific nested cgroup v2 path (`0::<relpath>`) if present.
    try:
        if proc_self_cgroup.is_file():
            for line in proc_self_cgroup.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.strip().split(":", 2)
                if len(parts) == 3 and parts[0] == "0" and parts[1] == "":
                    rel = parts[2].lstrip("/")
                    if rel:
                        nested = cgroup_root / rel / "memory.max"
                        nested_val = _parse_cgroup_limit_file(nested)
                        if nested_val is not None:
                            limits.append(nested_val)
    except OSError:
        pass

    v1_limit = _parse_cgroup_limit_file(cgroup_v1_path)
    if v1_limit is not None:
        limits.append(v1_limit)

    return min(limits) if limits else None
