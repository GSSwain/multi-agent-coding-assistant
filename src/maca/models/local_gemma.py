import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

from maca import maca_config as config
from maca.model_knowledge import parse_iso_date, resolve_model_knowledge_cutoff
from maca.schemas import to_ollama_format_schema
from maca.thinking_policy import (
    ThinkingLevel,
    format_cli_think_flag,
    parse_thinking_level,
    resolve_thinking_timeout,
)

_CONTEXT_WINDOW_CACHE: Dict[Tuple[str, str], Optional[int]] = {}
_KNOWLEDGE_CUTOFF_CACHE: Dict[Tuple[str, str], Optional[str]] = {}
_NUM_CTX_PATTERN = re.compile(r"\bnum_ctx\s+(\d+)\b")
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_PROXY_ENV_VARS = (
    "HTTP_PROXY",
    "http_proxy",
    "HTTPS_PROXY",
    "https_proxy",
    "ALL_PROXY",
    "all_proxy",
)
_OLLAMA_THINKING_BLOCK_RE = re.compile(
    r"^\s*Thinking\.\.\.\s*\n.*?\n\.\.\.done thinking\.\s*\n?",
    re.DOTALL,
)
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def _is_loopback_url(url: str) -> bool:
    """Return True when *url* targets a local loopback host."""
    try:
        host = (urllib.parse.urlparse(url).hostname or "").strip().lower()
    except Exception:
        return False
    return host in _LOOPBACK_HOSTS


def open_ollama_url(req: urllib.request.Request, timeout: float) -> Any:
    """Open an Ollama HTTP request, skipping proxies for loopback hosts.

    Matches the ``ollama`` CLI (Go ``net/http``) convention so local
    ``http://localhost:11434`` calls work even when ``HTTP_PROXY`` is set,
    while remote ``OLLAMA_HOST`` URLs still respect configured proxies.
    """
    has_proxy_env = any(bool(os.environ.get(var, "").strip()) for var in _PROXY_ENV_VARS)
    is_real_urlopen = getattr(urllib.request.urlopen, "__module__", "") == "urllib.request"
    if has_proxy_env and is_real_urlopen and _is_loopback_url(req.full_url):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


def _read_ollama_generate_response(response: Any, *, deadline: float) -> str:
    """Read Ollama ``/api/generate`` NDJSON stream (or single JSON body) with a wall-clock deadline."""
    if not hasattr(response, "readline"):
        raw = response.read()
        text = (
            raw.decode("utf-8", errors="replace")
            if isinstance(raw, (bytes, bytearray))
            else str(raw)
        )
        parts: List[str] = []
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            chunk = json.loads(stripped)
            if isinstance(chunk, dict):
                if chunk.get("error"):
                    raise RuntimeError(f"Ollama error: {chunk['error']}")
                piece = chunk.get("response", "")
                if piece:
                    parts.append(str(piece))
        return "".join(parts)

    parts = []
    # Bound each streaming socket read by remaining wall-clock time so a slow-drip
    # thinking loop cannot exceed req_timeout, and closing the stream cancels Ollama server-side.
    fp = getattr(response, "fp", None)
    raw_sock = getattr(fp, "raw", None)
    sock = getattr(raw_sock, "_sock", None) if raw_sock is not None else None
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("timed out")
        if sock is not None and hasattr(sock, "settimeout"):
            try:
                sock.settimeout(remaining)
            except OSError:
                pass
        raw_line = response.readline()
        if not raw_line:
            break
        line = (
            raw_line.decode("utf-8", errors="replace")
            if isinstance(raw_line, (bytes, bytearray))
            else str(raw_line)
        ).strip()
        if not line:
            continue
        chunk = json.loads(line)
        if not isinstance(chunk, dict):
            continue
        if chunk.get("error"):
            raise RuntimeError(f"Ollama error: {chunk['error']}")
        piece = chunk.get("response", "")
        if piece:
            parts.append(str(piece))
        if chunk.get("done"):
            break
    return "".join(parts)


def _strip_ollama_cli_thinking(raw_output: str) -> str:
    """Remove ANSI escapes and Ollama CLI `Thinking... ...done thinking.` preamble."""
    cleaned = _ANSI_ESCAPE_RE.sub("", raw_output or "")
    cleaned = _OLLAMA_THINKING_BLOCK_RE.sub("", cleaned)
    return cleaned.strip()


def _get_ollama_num_ctx_env() -> Optional[int]:
    """Return positive OLLAMA_NUM_CTX env override if configured."""
    raw = os.environ.get("OLLAMA_NUM_CTX")
    if raw is None or not raw.strip():
        return None
    try:
        parsed = int(raw.strip())
    except ValueError:
        return None
    return parsed if parsed > 0 else None


def _get_effective_ollama_num_ctx() -> Optional[int]:
    """Return active Ollama num_ctx cap from env override or resolved config."""
    env_ctx = _get_ollama_num_ctx_env()
    if env_ctx is not None:
        return env_ctx
    cfg_ctx = getattr(config, "OLLAMA_NUM_CTX", 0)
    if isinstance(cfg_ctx, int) and not isinstance(cfg_ctx, bool) and cfg_ctx > 0:
        return cfg_ctx
    return None


def _parse_ollama_show_context_window(payload: Any) -> Optional[int]:
    """Extract allowed context length from an Ollama /api/show JSON payload."""
    if not isinstance(payload, dict):
        return None

    candidates: List[int] = []

    model_info = payload.get("model_info")
    if isinstance(model_info, dict):
        for key, value in model_info.items():
            if isinstance(key, str) and key.endswith(".context_length"):
                if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                    candidates.append(value)

    parameters = payload.get("parameters")
    if isinstance(parameters, str):
        for match in _NUM_CTX_PATTERN.finditer(parameters):
            token_str = match.group(1)
            if token_str.isascii() and token_str.isdigit():
                parsed_ctx = int(token_str)
                if parsed_ctx > 0:
                    candidates.append(parsed_ctx)

    if not candidates:
        return None
    return min(candidates)


class LocalGemmaClient:
    def __init__(self):
        self.url = config.OLLAMA_API_URL
        self.model = config.OLLAMA_MODEL

    @classmethod
    def clear_context_window_cache(cls) -> None:
        """Clear cached Ollama context window and metadata lookups."""
        _CONTEXT_WINDOW_CACHE.clear()
        _KNOWLEDGE_CUTOFF_CACHE.clear()

    @staticmethod
    def _parse_ollama_show_release_date(payload: Any) -> Optional[str]:
        """Extract an ISO date string from Ollama /api/show metadata if available."""
        if not isinstance(payload, dict):
            return None
        model_info = payload.get("model_info")
        if isinstance(model_info, dict):
            for key in ("general.knowledge_cutoff", "general.release_date", "general.created_at"):
                val = model_info.get(key)
                if isinstance(val, str) and parse_iso_date(val) is not None:
                    return val.strip()
        modified = payload.get("modified_at")
        if isinstance(modified, str) and parse_iso_date(modified) is not None:
            return modified.strip()
        return None

    def get_knowledge_cutoff(self) -> Optional[date]:
        """Return the training knowledge cutoff date for this local Ollama model."""
        cache_key: Tuple[str, str] = (str(self.url), str(self.model))
        meta_date = _KNOWLEDGE_CUTOFF_CACHE.get(cache_key)
        return resolve_model_knowledge_cutoff(
            self.model,
            metadata_date=meta_date,
            env_override=getattr(config, "MODEL_KNOWLEDGE_CUTOFF", "") or None,
        )

    def get_context_window(self) -> int:
        """Discover the allowed context window for this local Ollama model."""
        env_num_ctx = _get_ollama_num_ctx_env()
        if config.MOCK_GEMMA_FALLBACK:
            if env_num_ctx is not None:
                return env_num_ctx
            return int(config.CONTEXT_TOKEN_BUDGET)

        cache_key: Tuple[str, str] = (str(self.url), str(self.model))
        if cache_key in _CONTEXT_WINDOW_CACHE:
            discovered = _CONTEXT_WINDOW_CACHE[cache_key]
        else:
            try:
                show_url = f"{str(self.url).rstrip('/')}/api/show"
                req = urllib.request.Request(
                    show_url,
                    data=json.dumps({"name": self.model}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with open_ollama_url(req, timeout=3) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                discovered = _parse_ollama_show_context_window(payload)
                _KNOWLEDGE_CUTOFF_CACHE[cache_key] = self._parse_ollama_show_release_date(payload)
            except Exception:
                discovered = None
            _CONTEXT_WINDOW_CACHE[cache_key] = discovered

        effective_num_ctx = _get_effective_ollama_num_ctx()
        if discovered is not None and effective_num_ctx is not None:
            return min(discovered, effective_num_ctx)
        if discovered is not None:
            return discovered
        if env_num_ctx is not None:
            return env_num_ctx
        return int(config.CONTEXT_TOKEN_BUDGET)

    def generate(
        self,
        prompt,
        system_instruction="",
        *,
        think: Optional[ThinkingLevel] = None,
        response_schema: Optional[Any] = None,
        response_format: Optional[Any] = None,
    ):
        if config.MOCK_GEMMA_FALLBACK:
            return self._generate_mock(prompt, system_instruction)

        if not str(self.model or "").strip():
            raise RuntimeError(
                "Insufficient system memory (<6 GB) to run a local Gemma 4 model. "
                "Please use a machine with at least 8 GB RAM (or set OLLAMA_MODEL explicitly)."
            )

        # Combine system instruction and prompt
        full_prompt = prompt
        if system_instruction:
            full_prompt = f"{system_instruction}\n\nTask: {prompt}"

        global_think = parse_thinking_level(getattr(config, "OLLAMA_THINK", None))
        effective_think: Optional[ThinkingLevel] = (
            global_think if global_think is not None else parse_thinking_level(think)
        )
        explicit_timeout = getattr(config, "OLLAMA_TIMEOUT_EXPLICIT", None)
        timeout_seconds = resolve_thinking_timeout(
            effective_think,
            explicit_global_timeout=explicit_timeout,
        )
        active_think: Optional[ThinkingLevel] = effective_think
        active_timeout: float = timeout_seconds

        # 1. Try HTTP API (streaming NDJSON so closing on timeout cancels Ollama immediately)
        try:
            payload: Dict[str, Any] = {
                "model": self.model,
                "prompt": full_prompt,
                "stream": True,
            }
            if effective_think is not None:
                payload["think"] = effective_think
            ollama_format = to_ollama_format_schema(
                response_schema if response_schema is not None else response_format
            )
            if ollama_format is not None:
                payload["format"] = ollama_format
            if config.OLLAMA_NUM_CTX > 0:
                payload["options"] = {"num_ctx": config.OLLAMA_NUM_CTX}

            def _post_generate(body: Dict[str, Any], req_timeout: float = timeout_seconds) -> str:
                deadline = time.monotonic() + req_timeout
                request = urllib.request.Request(
                    f"{self.url}/api/generate",
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with open_ollama_url(request, timeout=req_timeout) as response:
                    return _read_ollama_generate_response(response, deadline=deadline)

            try:
                return _post_generate(payload)
            except urllib.error.HTTPError as http_err:
                if http_err.code == 400 and ("think" in payload or "format" in payload):
                    # Fallback 1: downgrade string levels ("low"/"medium"/"high") to boolean True
                    if isinstance(payload.get("think"), str):
                        payload["think"] = True
                        active_think = True
                        try:
                            return _post_generate(payload)
                        except urllib.error.HTTPError as bool_err:
                            if bool_err.code != 400:
                                raise
                    # Fallback 2: drop `think` if present (preserving `format` first)
                    if "think" in payload:
                        payload.pop("think", None)
                        active_think = None
                        try:
                            return _post_generate(payload)
                        except urllib.error.HTTPError as no_think_err:
                            if no_think_err.code != 400 or "format" not in payload:
                                raise
                    # Fallback 3: drop `format` for older Ollama servers / unsupported schemas
                    if "format" in payload:
                        payload.pop("format", None)
                        return _post_generate(payload)
                raise
            except (TimeoutError, urllib.error.URLError) as err:
                is_timeout_err = isinstance(err, TimeoutError) or (
                    isinstance(err, urllib.error.URLError)
                    and isinstance(getattr(err, "reason", None), TimeoutError)
                )
                # Runaway thinking-token guard: if a thinking-ON call times out on a local
                # model (and user didn't force a global OLLAMA_THINK override), retry once
                # with think=False instead of aborting the whole workflow. Because stream=True
                # closed the HTTP socket on exit, Ollama cancels the timed-out generation first.
                if (
                    is_timeout_err
                    and global_think is None
                    and "think" in payload
                    and payload["think"] is not False
                ):
                    payload["think"] = False
                    active_think = False
                    base_retry_timeout = resolve_thinking_timeout(
                        False, explicit_global_timeout=explicit_timeout
                    )
                    # Large local prompts (>8K tokens) can require 250-350s just for prefill
                    # before emitting token #1; ensure retry headroom scales up cleanly.
                    prefill_floor = (
                        min(600.0, (len(full_prompt) / 4000.0) * 45.0)
                        if len(full_prompt) > 32_000
                        else 0.0
                    )
                    retry_timeout = max(base_retry_timeout, prefill_floor)
                    active_timeout = retry_timeout
                    return _post_generate(payload, req_timeout=retry_timeout)
                raise
        except Exception as e:
            # If the live HTTP call itself timed out, Ollama is reachable — do not
            # spawn a duplicate CLI call (which uses Ollama's smaller default context).
            is_timeout = (
                isinstance(e, TimeoutError)
                or (
                    isinstance(e, urllib.error.URLError)
                    and isinstance(getattr(e, "reason", None), TimeoutError)
                )
                or "timed out" in str(e).lower()
            )
            if is_timeout:
                if config.MOCK_GEMMA_FALLBACK:
                    return self._generate_mock(prompt, system_instruction)
                raise RuntimeError(
                    f"Ollama HTTP request timed out after {active_timeout:.0f}s "
                    f"(model={self.model}, num_ctx={config.OLLAMA_NUM_CTX}, think={active_think}): {e}"
                ) from e

            # 2. Try Subprocess CLI
            cli_err: Optional[str] = None
            try:
                # Run: ollama run [--think=<level>] model
                # We pass prompt through stdin to avoid command line length limits
                ollama_exe = shutil.which("ollama") or "ollama"
                cmd = [ollama_exe, "run"]
                if effective_think is not None:
                    cmd.append(f"--think={format_cli_think_flag(effective_think)}")
                cmd.append(self.model)
                res = subprocess.run(
                    cmd,
                    input=full_prompt,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout_seconds,
                )
                if res.returncode != 0 and effective_think is not None:
                    # Retry without --think if an older ollama CLI rejects the flag/level
                    res = subprocess.run(
                        [ollama_exe, "run", self.model],
                        input=full_prompt,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=timeout_seconds,
                    )
                if res.returncode == 0:
                    return _strip_ollama_cli_thinking(res.stdout)
                cli_err = (res.stderr or res.stdout or f"exit code {res.returncode}").strip()
            except FileNotFoundError:
                cli_err = "ollama CLI not found"
            except Exception as exc:
                cli_err = str(exc)

            # 3. Try Mock Fallback
            if config.MOCK_GEMMA_FALLBACK:
                return self._generate_mock(prompt, system_instruction)

            detail = f"API error: {e}; CLI error: {cli_err}" if cli_err else str(e)
            raise RuntimeError(f"Failed to connect to local Gemma via Ollama API and CLI: {detail}")

    def _generate_mock(self, prompt, system_instruction=""):
        """Delegate test-only offline mock generation to ``_test_mocks``."""
        from maca.models._test_mocks import generate_test_mock_response

        return generate_test_mock_response("gemma", prompt, system_instruction)
