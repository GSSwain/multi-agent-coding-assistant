import json
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.request
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

from maca import maca_config as config
from maca.model_knowledge import parse_iso_date, resolve_model_knowledge_cutoff

_CONTEXT_WINDOW_CACHE: Dict[Tuple[str, str], Optional[int]] = {}
_KNOWLEDGE_CUTOFF_CACHE: Dict[Tuple[str, str], Optional[str]] = {}
_NUM_CTX_PATTERN = re.compile(r"\bnum_ctx\s+(\d+)\b")
_OLLAMA_THINKING_BLOCK_RE = re.compile(
    r"^\s*Thinking\.\.\.\s*\n.*?\n\.\.\.done thinking\.\s*\n?",
    re.DOTALL,
)
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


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
                with urllib.request.urlopen(req, timeout=3) as response:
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

    def generate(self, prompt, system_instruction=""):
        if config.MOCK_GEMMA_FALLBACK:
            return self._generate_mock(prompt, system_instruction)

        # Combine system instruction and prompt
        full_prompt = prompt
        if system_instruction:
            full_prompt = f"{system_instruction}\n\nTask: {prompt}"

        timeout_seconds = float(getattr(config, "OLLAMA_TIMEOUT_SECONDS", 120.0))

        # 1. Try HTTP API
        try:
            payload: Dict[str, Any] = {
                "model": self.model,
                "prompt": full_prompt,
                "stream": False,
            }
            ollama_think = getattr(config, "OLLAMA_THINK", None)
            if ollama_think is not None:
                payload["think"] = ollama_think
            if config.OLLAMA_NUM_CTX > 0:
                payload["options"] = {"num_ctx": config.OLLAMA_NUM_CTX}
            req = urllib.request.Request(
                f"{self.url}/api/generate",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_seconds) as response:
                    res = json.loads(response.read().decode("utf-8"))
                    return res.get("response", "")
            except urllib.error.HTTPError as http_err:
                if http_err.code == 400 and "think" in payload:
                    payload.pop("think", None)
                    retry_req = urllib.request.Request(
                        f"{self.url}/api/generate",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(retry_req, timeout=timeout_seconds) as response:
                        res = json.loads(response.read().decode("utf-8"))
                        return res.get("response", "")
                raise
        except Exception as e:
            # 2. Try Subprocess CLI
            cli_err: Optional[str] = None
            try:
                # Run: ollama run model "prompt"
                # We pass prompt through stdin to avoid command line length limits
                ollama_exe = shutil.which("ollama") or "ollama"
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
