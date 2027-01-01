"""Model-agnostic local LLM client interface (backed by Ollama)."""

import json
import logging
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

from swainiti import swainiti_config as config
from swainiti.local_model_selector import LocalModelProfile, resolve_local_model_profile
from swainiti.model_knowledge import parse_iso_date, resolve_model_knowledge_cutoff
from swainiti.models.usage import ModelUsage, estimate_usage
from swainiti.schemas import to_ollama_format_schema
from swainiti.thinking_policy import (
    ThinkingLevel,
    parse_thinking_level,
    resolve_thinking_timeout,
)
from swainiti.token_budget import estimate_tokens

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
_INLINE_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_TAG_RE = re.compile(r"^\s*<think>(.*)$", re.IGNORECASE | re.DOTALL)
_STRAY_CLOSING_THINK_RE = re.compile(r"^(.*?)</think>\s*", re.IGNORECASE | re.DOTALL)
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def _extract_inline_think_blocks(raw_text: str) -> Tuple[str, List[str]]:
    """Strip inline ``<think>...</think>`` reasoning blocks emitted by Qwen/Phi/DeepSeek models.

    Handles complete ``<think>...</think>`` blocks, unclosed leading ``<think>...`` blocks,
    and stray closing ``...</think>`` preambles emitted when Ollama prefills ``<think>``
    in the prompt template. Returns ``(clean_text, extracted_thoughts)`` so reasoning traces
    never leak into structured JSON control responses or generated code blocks while still
    counting toward ``ModelUsage.thinking_tokens``.
    """
    if not raw_text:
        return raw_text, []
    lower = raw_text.lower()
    if "<think>" not in lower and "</think>" not in lower:
        return raw_text, []

    thoughts: List[str] = []

    def _collect(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if inner:
            thoughts.append(inner)
        return ""

    cleaned = _INLINE_THINK_TAG_RE.sub(_collect, raw_text)
    if "</think>" in cleaned.lower() and "<think>" not in cleaned.lower():
        stray = _STRAY_CLOSING_THINK_RE.match(cleaned)
        if stray:
            inner = stray.group(1).strip()
            if inner:
                thoughts.append(inner)
            cleaned = cleaned[stray.end() :]
    if "<think>" in cleaned.lower():
        unclosed = _UNCLOSED_THINK_TAG_RE.match(cleaned)
        if unclosed:
            inner = unclosed.group(1).strip()
            if inner:
                thoughts.append(inner)
            cleaned = ""
    return cleaned.strip(), thoughts


def _normalize_think_for_profile(
    requested: Optional[ThinkingLevel], profile: LocalModelProfile
) -> Optional[ThinkingLevel]:
    """Normalize a requested ``ThinkingLevel`` to match ``profile.think_mode``.

    - ``think_mode == "levels"`` (e.g. OpenAI ``gpt-oss``): only accepts string effort
      levels (``"low"``/``"medium"``/``"high"``); maps ``False`` -> ``min_think_level``
      (``"low"``) and ``True`` -> ``"medium"`` so Ollama never receives unsupported
      ``think=False``.
    - ``think_mode == "bool"`` (e.g. ``deepseek-r1``, ``magistral``): only accepts boolean
      ``True``/``False``; maps ``"low"``/``"medium"``/``"high"`` -> ``True`` to avoid a
      wasted HTTP 400 round-trip.
    - ``think_mode == "any"``: passes boolean or level strings through unchanged.
    """
    if requested is None:
        return None
    mode = getattr(profile, "think_mode", "any")
    if mode == "levels":
        allowed = tuple(profile.think_levels) or ("low", "medium", "high")
        min_level = profile.min_think_level or allowed[0]
        if requested is False:
            return min_level
        if requested is True:
            return "medium" if "medium" in allowed else allowed[-1]
        text = str(requested).strip().lower()
        if text in allowed:
            return text
        if text in ("false", "0", "no", "off"):
            return min_level
        return "medium" if "medium" in allowed else allowed[0]
    if mode == "bool":
        if isinstance(requested, bool):
            return requested
        text = str(requested).strip().lower()
        if text in ("false", "0", "no", "off"):
            return False
        return True
    return requested


@dataclass
class _GenerateRequestState:
    think: Optional[ThinkingLevel]
    timeout: float
    retries: List[Dict[str, Any]] = field(default_factory=list)


class _OllamaRepetitionLoopError(RuntimeError):
    """Raised when a streaming Ollama response enters a degenerate repetition loop."""

    def __init__(
        self,
        message: str,
        *,
        partial_text: str,
        metrics: Dict[str, Any],
        thinking_parts: List[str],
    ):
        super().__init__(message)
        self.partial_text = partial_text
        self.metrics = metrics
        self.thinking_parts = thinking_parts


def _detect_repetition_loop(text: str) -> bool:
    """Return True when ``text`` ends with a degenerate multi-line or substring loop."""
    if len(text) < 600:
        return False

    tail = text[-900:]

    # 1. Identical non-trivial line repeated consecutively or dominating the tail
    lines = [ln.strip() for ln in tail.splitlines() if len(ln.strip()) >= 12]
    if len(lines) >= 8:
        recent = lines[-14:]
        last = recent[-1]
        if any(ch.isalnum() for ch in last):
            if len(recent) >= 8 and all(ln == last for ln in recent[-8:]):
                return True
            if recent.count(last) >= 10:
                return True

    # 2. Exact substring block (20..120 chars) repeated >= 6 times consecutively at tail
    for period in range(20, 121):
        span = period * 6
        if len(tail) < span:
            break
        unit = tail[-period:]
        if not unit.strip() or not any(ch.isalnum() for ch in unit):
            continue
        if tail.endswith(unit * 6):
            return True

    return False


def _trim_repetition_tail(text: str) -> str:
    """Collapse trailing repeated blocks/lines down to a single clean occurrence."""
    if not text:
        return ""
    for period in range(20, 121):
        unit = text[-period:]
        if len(text) < period * 3 or not unit.strip():
            continue
        if text.endswith(unit * 3):
            trimmed = text
            while trimmed.endswith(unit * 2):
                trimmed = trimmed[:-period]
            return trimmed.rstrip()
    lines = text.splitlines()
    while len(lines) >= 3 and lines[-1].strip() and lines[-1].strip() == lines[-2].strip():
        lines.pop()
    return "\n".join(lines).rstrip()


def _is_timeout_error(err: Exception, *, check_message: bool = False) -> bool:
    """Return True when ``err`` represents a socket, urllib, or stream read timeout."""
    if isinstance(err, TimeoutError):
        return True
    if isinstance(err, urllib.error.URLError) and isinstance(
        getattr(err, "reason", None), TimeoutError
    ):
        return True
    return check_message and "timed out" in str(err).lower()


def _compute_retry_fallback_timeout(
    full_prompt: str,
    explicit_timeout: Optional[float],
    fallback_think: ThinkingLevel = False,
) -> float:
    """Compute retry timeout when downgrading thinking after a timeout, scaling prefill headroom."""
    base_retry_timeout = resolve_thinking_timeout(
        fallback_think, explicit_global_timeout=explicit_timeout
    )
    # Large local prompts (>8K tokens) can require 250-350s just for prefill before token #1.
    prefill_floor = (
        min(600.0, (len(full_prompt) / 4000.0) * 45.0) if len(full_prompt) > 32_000 else 0.0
    )
    return max(base_retry_timeout, prefill_floor)


def _compute_no_think_retry_timeout(full_prompt: str, explicit_timeout: Optional[float]) -> float:
    """Backwards-compatible helper for ``think=False`` retry timeout calculation."""
    return _compute_retry_fallback_timeout(full_prompt, explicit_timeout, fallback_think=False)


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


def _extract_ollama_usage(
    last_metrics: Dict[str, Any],
    thinking_parts: List[str],
    *,
    full_prompt: str,
    response_text: str,
    retries: Optional[List[Dict[str, Any]]] = None,
) -> ModelUsage:
    """Build normalized ``ModelUsage`` from Ollama final chunk metrics (with estimate fallback)."""
    raw_in = last_metrics.get("prompt_eval_count")
    raw_out = last_metrics.get("eval_count")
    has_provider_in = isinstance(raw_in, int) and not isinstance(raw_in, bool) and raw_in >= 0
    has_provider_out = isinstance(raw_out, int) and not isinstance(raw_out, bool) and raw_out >= 0
    thinking_text = "".join(thinking_parts)
    thinking_tok = estimate_tokens(thinking_text) if thinking_text else 0

    if has_provider_in or has_provider_out:
        in_tok = (
            raw_in
            if isinstance(raw_in, int) and not isinstance(raw_in, bool) and raw_in >= 0
            else estimate_tokens(full_prompt)
        )
        out_tok = (
            raw_out
            if isinstance(raw_out, int) and not isinstance(raw_out, bool) and raw_out >= 0
            else estimate_tokens(response_text)
        )
        # Ollama's eval_count covers generated output + thinking tokens when thinking is enabled.
        # Keep thinking_tokens informative without double-counting into total_tokens.
        total_tok = in_tok + out_tok
        return ModelUsage(
            input_tokens=in_tok,
            output_tokens=out_tok,
            thinking_tokens=min(thinking_tok, out_tok)
            if thinking_tok and out_tok
            else thinking_tok,
            total_tokens=total_tok,
            usage_source="provider",
            retries=list(retries or []),
        )
    return estimate_usage(full_prompt, "", response_text, retries=retries)


def _read_ollama_generate_response_with_metrics(
    response: Any, *, deadline: float
) -> Tuple[str, Dict[str, Any], List[str]]:
    """Read Ollama ``/api/generate`` NDJSON stream (or single JSON body) and capture token metrics."""
    last_metrics: Dict[str, Any] = {}
    thinking_parts: List[str] = []

    def _consume_chunk(chunk: Dict[str, Any], parts: List[str]) -> bool:
        if chunk.get("error"):
            raise RuntimeError(f"Ollama error: {chunk['error']}")
        piece = chunk.get("response", "")
        if piece:
            parts.append(str(piece))
        think_piece = chunk.get("thinking", "")
        if think_piece:
            thinking_parts.append(str(think_piece))
        if "prompt_eval_count" in chunk or "eval_count" in chunk:
            last_metrics.update(
                {k: chunk[k] for k in ("prompt_eval_count", "eval_count") if k in chunk}
            )
        return bool(chunk.get("done"))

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
                _consume_chunk(chunk, parts)
        return "".join(parts), last_metrics, thinking_parts

    parts = []
    # Bound each streaming socket read by remaining wall-clock time so a slow-drip
    # thinking loop cannot exceed req_timeout, and closing the stream cancels Ollama server-side.
    fp = getattr(response, "fp", None)
    raw_sock = getattr(fp, "raw", None)
    sock = getattr(raw_sock, "_sock", None) if raw_sock is not None else None
    chunk_count = 0
    total_chars = 0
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
        piece = chunk.get("response", "")
        if piece:
            total_chars += len(str(piece))
        chunk_count += 1
        done = _consume_chunk(chunk, parts)
        if done:
            break
        if total_chars >= 600 and chunk_count % 24 == 0:
            window = "".join(parts[-200:])
            if _detect_repetition_loop(window):
                raise _OllamaRepetitionLoopError(
                    "Detected degenerate repetition loop in Ollama stream",
                    partial_text="".join(parts),
                    metrics=last_metrics,
                    thinking_parts=thinking_parts,
                )
    return "".join(parts), last_metrics, thinking_parts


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


class LocalOllamaClient:
    """Profile-aware local LLM client backed by Ollama across all supported open-weight families."""

    def __init__(self, model: Optional[str] = None):
        self.url = config.OLLAMA_API_URL
        self.model = (model if model is not None else config.OLLAMA_MODEL).strip()
        self.profile: LocalModelProfile = resolve_local_model_profile(self.model)
        self.family: str = self.profile.family
        self.last_usage: Optional[ModelUsage] = None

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
        effective_temp = config.resolve_llm_temperature(temperature)
        if temperature is None and self.profile.min_temperature is not None:
            effective_temp = max(effective_temp, self.profile.min_temperature)
        options: Dict[str, Any] = {"temperature": effective_temp}
        if config.OLLAMA_NUM_CTX > 0:
            options["num_ctx"] = config.OLLAMA_NUM_CTX
        repeat_penalty = float(getattr(config, "OLLAMA_REPEAT_PENALTY", 1.1) or 1.0)
        if self.profile.default_repeat_penalty is not None:
            repeat_penalty = max(repeat_penalty, float(self.profile.default_repeat_penalty))
        if repeat_penalty > 1.0:
            options["repeat_penalty"] = round(repeat_penalty, 3)
        num_predict = int(getattr(config, "OLLAMA_NUM_PREDICT", 0) or 0)
        if num_predict > 0:
            options["num_predict"] = num_predict
        payload["options"] = options
        return payload

    def _post_generate_with_metrics(
        self, body: Dict[str, Any], req_timeout: float
    ) -> Tuple[str, Dict[str, Any], List[str]]:
        deadline = time.monotonic() + req_timeout
        request = urllib.request.Request(
            f"{self.url}/api/generate",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with open_ollama_url(request, timeout=req_timeout) as response:
            return _read_ollama_generate_response_with_metrics(response, deadline=deadline)

    def _post_with_400_fallback(
        self, payload: Dict[str, Any], req_timeout: float, state: _GenerateRequestState
    ) -> Tuple[str, Dict[str, Any], List[str]]:
        """POST ``payload`` and progressively relax ``think`` / ``format`` on HTTP 400."""
        t0 = time.monotonic()
        try:
            return self._post_generate_with_metrics(payload, req_timeout)
        except urllib.error.HTTPError as http_err:
            if http_err.code != 400 or ("think" not in payload and "format" not in payload):
                raise
            first_elapsed = round(time.monotonic() - t0, 3)

        # Fallback 1: downgrade string levels ("low"/"medium"/"high") to boolean True
        if isinstance(payload.get("think"), str):
            prev_think = payload["think"]
            state.retries.append(
                {
                    "reason": "http_400_downgrade_think_bool",
                    "from_think": prev_think,
                    "to_think": True,
                    "duration_seconds": first_elapsed,
                }
            )
            payload["think"] = True
            state.think = True
            t1 = time.monotonic()
            try:
                return self._post_generate_with_metrics(payload, req_timeout)
            except urllib.error.HTTPError as bool_err:
                if bool_err.code != 400:
                    raise
                first_elapsed = round(time.monotonic() - t1, 3)

        # Fallback 2: drop `think` if present (preserving `format` first)
        if "think" in payload:
            prev_think = payload.pop("think", None)
            state.retries.append(
                {
                    "reason": "http_400_drop_think",
                    "from_think": prev_think,
                    "to_think": None,
                    "duration_seconds": first_elapsed,
                }
            )
            state.think = None
            t2 = time.monotonic()
            try:
                return self._post_generate_with_metrics(payload, req_timeout)
            except urllib.error.HTTPError as no_think_err:
                if no_think_err.code != 400 or "format" not in payload:
                    raise
                first_elapsed = round(time.monotonic() - t2, 3)

        # Fallback 3: drop `format` for older Ollama servers / unsupported schemas
        if "format" in payload:
            payload.pop("format", None)
            state.retries.append(
                {
                    "reason": "http_400_drop_format",
                    "from_think": state.think,
                    "to_think": state.think,
                    "duration_seconds": first_elapsed,
                }
            )
            return self._post_generate_with_metrics(payload, req_timeout)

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
        self.last_usage = None
        if not str(self.model or "").strip():
            raise RuntimeError(
                "Insufficient system memory (<6 GB) to run a local LLM. "
                "Please use a machine with at least 8 GB RAM (or set OLLAMA_MODEL explicitly)."
            )

        # Refresh profile in case self.model was mutated after __init__
        profile = resolve_local_model_profile(self.model)
        self.profile = profile
        self.family = profile.family

        full_prompt = f"{system_instruction}\n\nTask: {prompt}" if system_instruction else prompt
        global_think = parse_thinking_level(getattr(config, "OLLAMA_THINK", None))
        if global_think is not None:
            if profile.supports_think:
                effective_think: Optional[ThinkingLevel] = _normalize_think_for_profile(
                    global_think, profile
                )
            elif profile.family == "generic":
                effective_think = global_think
            else:
                effective_think = None
        elif profile.supports_think:
            effective_think = _normalize_think_for_profile(parse_thinking_level(think), profile)
        else:
            effective_think = None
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
        t_attempt = time.monotonic()
        try:
            try:
                text, metrics, thinking_parts = self._post_with_400_fallback(
                    payload, timeout_seconds, state
                )
            except _OllamaRepetitionLoopError as loop_err:
                # Break degenerate greedy repetition loops early and retry once with
                # higher repeat_penalty and slightly warmer sampling temperature.
                prev_opts = dict(payload.get("options") or {})
                prev_rp = float(prev_opts.get("repeat_penalty", 1.1) or 1.1)
                prev_temp = float(prev_opts.get("temperature", 0.1) or 0.1)
                new_rp = round(min(1.5, max(1.18, prev_rp + 0.08)), 3)
                new_temp = round(max(0.25, prev_temp), 3)
                logger.warning(
                    "Repetition loop detected from Ollama (%s); retrying with repeat_penalty=%.2f, temperature=%.2f",
                    self.model,
                    new_rp,
                    new_temp,
                )
                state.retries.append(
                    {
                        "reason": "repetition_loop_retry",
                        "from_repeat_penalty": prev_rp,
                        "to_repeat_penalty": new_rp,
                        "duration_seconds": round(time.monotonic() - t_attempt, 3),
                    }
                )
                prev_opts["repeat_penalty"] = new_rp
                prev_opts["temperature"] = new_temp
                payload["options"] = prev_opts
                try:
                    text, metrics, thinking_parts = self._post_generate_with_metrics(
                        payload, state.timeout
                    )
                except _OllamaRepetitionLoopError as second_loop_err:
                    text = _trim_repetition_tail(
                        second_loop_err.partial_text or loop_err.partial_text
                    )
                    metrics = second_loop_err.metrics or loop_err.metrics
                    thinking_parts = second_loop_err.thinking_parts or loop_err.thinking_parts
            except (TimeoutError, urllib.error.URLError) as err:
                # Runaway thinking-token guard: if a thinking-ON call times out (and user didn't
                # force a global OLLAMA_THINK override), retry once at the lightest supported
                # thinking level (`"low"` for levels-only models like gpt-oss, `False` otherwise).
                fallback_think: ThinkingLevel = (
                    (profile.min_think_level or "low")
                    if getattr(profile, "think_mode", "any") == "levels"
                    else False
                )
                can_retry_downgrade = (
                    _is_timeout_error(err)
                    and global_think is None
                    and "think" in payload
                    and payload["think"] != fallback_think
                )
                if not can_retry_downgrade:
                    raise
                state.retries.append(
                    {
                        "reason": "thinking_timeout_fallback",
                        "from_think": payload.get("think"),
                        "to_think": fallback_think,
                        "duration_seconds": round(time.monotonic() - t_attempt, 3),
                    }
                )
                payload["think"] = fallback_think
                state.think = fallback_think
                state.timeout = _compute_retry_fallback_timeout(
                    full_prompt, explicit_timeout, fallback_think=fallback_think
                )
                text, metrics, thinking_parts = self._post_generate_with_metrics(
                    payload, state.timeout
                )
            text, inline_thoughts = _extract_inline_think_blocks(text)
            if inline_thoughts:
                thinking_parts = [*thinking_parts, *inline_thoughts]
            self.last_usage = _extract_ollama_usage(
                metrics,
                thinking_parts,
                full_prompt=full_prompt,
                response_text=text,
                retries=state.retries,
            )
            return text
        except Exception as e:
            self.last_usage = estimate_usage(prompt, system_instruction, "", retries=state.retries)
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


# Backwards-compatible aliases
LocalLLMClient = LocalOllamaClient
LocalGemmaClient = LocalOllamaClient

__all__ = [
    "LocalOllamaClient",
    "LocalLLMClient",
    "LocalGemmaClient",
    "open_ollama_url",
]
