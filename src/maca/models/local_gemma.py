import json
import logging
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

from maca import maca_config as config
from maca.model_knowledge import parse_iso_date, resolve_model_knowledge_cutoff
from maca.schemas import to_ollama_format_schema
from maca.thinking_policy import (
    ThinkingLevel,
    parse_thinking_level,
    resolve_thinking_timeout,
)

logger = logging.getLogger(__name__)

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


@dataclass
class _GenerateRequestState:
    think: Optional[ThinkingLevel]
    timeout: float


def _is_timeout_error(err: Exception, *, check_message: bool = False) -> bool:
    """Return True when ``err`` represents a socket, urllib, or stream read timeout."""
    if isinstance(err, TimeoutError):
        return True
    if isinstance(err, urllib.error.URLError) and isinstance(
        getattr(err, "reason", None), TimeoutError
    ):
        return True
    return check_message and "timed out" in str(err).lower()


def _compute_no_think_retry_timeout(full_prompt: str, explicit_timeout: Optional[float]) -> float:
    """Compute retry timeout when falling back to ``think=False``, scaling prefill headroom."""
    base_retry_timeout = resolve_thinking_timeout(False, explicit_global_timeout=explicit_timeout)
    # Large local prompts (>8K tokens) can require 250-350s just for prefill before token #1.
    prefill_floor = (
        min(600.0, (len(full_prompt) / 4000.0) * 45.0) if len(full_prompt) > 32_000 else 0.0
    )
    return max(base_retry_timeout, prefill_floor)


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

    def _build_generate_payload(
        self,
        full_prompt: str,
        effective_think: Optional[ThinkingLevel],
        response_schema: Optional[Any],
        temperature: Optional[float] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "prompt": full_prompt,
            "stream": True,
        }
        if effective_think is not None:
            payload["think"] = effective_think
        ollama_format = to_ollama_format_schema(response_schema)
        if ollama_format is not None:
            payload["format"] = ollama_format
        options: Dict[str, Any] = {"temperature": config.resolve_llm_temperature(temperature)}
        if config.OLLAMA_NUM_CTX > 0:
            options["num_ctx"] = config.OLLAMA_NUM_CTX
        payload["options"] = options
        return payload

    def _post_generate(self, body: Dict[str, Any], req_timeout: float) -> str:
        deadline = time.monotonic() + req_timeout
        request = urllib.request.Request(
            f"{self.url}/api/generate",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with open_ollama_url(request, timeout=req_timeout) as response:
            return _read_ollama_generate_response(response, deadline=deadline)

    def _post_with_400_fallback(
        self, payload: Dict[str, Any], req_timeout: float, state: _GenerateRequestState
    ) -> str:
        """POST ``payload`` and progressively relax ``think`` / ``format`` on HTTP 400."""
        try:
            return self._post_generate(payload, req_timeout)
        except urllib.error.HTTPError as http_err:
            if http_err.code != 400 or ("think" not in payload and "format" not in payload):
                raise

        # Fallback 1: downgrade string levels ("low"/"medium"/"high") to boolean True
        if isinstance(payload.get("think"), str):
            payload["think"] = True
            state.think = True
            try:
                return self._post_generate(payload, req_timeout)
            except urllib.error.HTTPError as bool_err:
                if bool_err.code != 400:
                    raise

        # Fallback 2: drop `think` if present (preserving `format` first)
        if "think" in payload:
            payload.pop("think", None)
            state.think = None
            try:
                return self._post_generate(payload, req_timeout)
            except urllib.error.HTTPError as no_think_err:
                if no_think_err.code != 400 or "format" not in payload:
                    raise

        # Fallback 3: drop `format` for older Ollama servers / unsupported schemas
        if "format" in payload:
            payload.pop("format", None)
            return self._post_generate(payload, req_timeout)

        raise RuntimeError("Ollama returned HTTP 400 after exhausting compatibility fallbacks")

    def generate(
        self,
        prompt,
        system_instruction="",
        *,
        think: Optional[ThinkingLevel] = None,
        response_schema: Optional[Any] = None,
        response_format: Optional[Any] = None,
        temperature: Optional[float] = None,
    ):
        if config.MOCK_GEMMA_FALLBACK:
            return self._generate_mock(prompt, system_instruction)

        if not str(self.model or "").strip():
            raise RuntimeError(
                "Insufficient system memory (<6 GB) to run a local Gemma 4 model. "
                "Please use a machine with at least 8 GB RAM (or set OLLAMA_MODEL explicitly)."
            )

        full_prompt = f"{system_instruction}\n\nTask: {prompt}" if system_instruction else prompt
        global_think = parse_thinking_level(getattr(config, "OLLAMA_THINK", None))
        effective_think: Optional[ThinkingLevel] = (
            global_think if global_think is not None else parse_thinking_level(think)
        )
        explicit_timeout = getattr(config, "OLLAMA_TIMEOUT_EXPLICIT", None)
        timeout_seconds = resolve_thinking_timeout(
            effective_think,
            explicit_global_timeout=explicit_timeout,
        )
        state = _GenerateRequestState(think=effective_think, timeout=timeout_seconds)
        schema_arg = response_schema if response_schema is not None else response_format
        payload = self._build_generate_payload(
            full_prompt, effective_think, schema_arg, temperature=temperature
        )

        # Streaming NDJSON so closing on timeout cancels Ollama immediately
        try:
            try:
                return self._post_with_400_fallback(payload, timeout_seconds, state)
            except (TimeoutError, urllib.error.URLError) as err:
                # Runaway thinking-token guard: if a thinking-ON call times out (and user didn't
                # force a global OLLAMA_THINK override), retry once with think=False.
                can_retry_no_think = (
                    _is_timeout_error(err)
                    and global_think is None
                    and "think" in payload
                    and payload["think"] is not False
                )
                if not can_retry_no_think:
                    raise
                payload["think"] = False
                state.think = False
                state.timeout = _compute_no_think_retry_timeout(full_prompt, explicit_timeout)
                return self._post_generate(payload, state.timeout)
        except Exception as e:
            if config.MOCK_GEMMA_FALLBACK:
                return self._generate_mock(prompt, system_instruction)

            if _is_timeout_error(e, check_message=True):
                timeout_msg = (
                    f"Ollama HTTP request timed out after {state.timeout:.0f}s "
                    f"(model={self.model}, num_ctx={config.OLLAMA_NUM_CTX}, think={state.think}): {e}"
                )
                logger.error(timeout_msg)
                raise RuntimeError(timeout_msg) from e

            down_msg = (
                f"Ollama is not running or unreachable at {self.url} (model={self.model}). "
                f"Please start the Ollama server (`ollama serve`) and try again. Details: {e}"
            )
            logger.error(down_msg)
            raise RuntimeError(down_msg) from e

    def _generate_mock(self, prompt, system_instruction=""):
        """Delegate test-only offline mock generation to ``_test_mocks``."""
        from maca.models._test_mocks import generate_test_mock_response

        return generate_test_mock_response("gemma", prompt, system_instruction)
