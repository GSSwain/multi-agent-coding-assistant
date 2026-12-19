import shutil
import subprocess
import sys
import urllib.request
from typing import Any, Callable, Dict, Type

from maca import maca_config as config
from maca.container_env import (
    CONTAINER_OLLAMA_CANDIDATES,
    is_remote_ollama_url,
    is_running_in_container,
    normalize_ollama_url,
)
from maca.models.claude import ClaudeClient
from maca.models.gemini import GeminiClient


class BackendHealthService:
    """Probes and reports connectivity status for local and remote model backends."""

    @staticmethod
    def _probe_cloud_client(
        key_getter: Callable[[], str],
        timeout_attr: str,
        client_cls: Type[Any],
    ) -> bool:
        if not key_getter():
            return False
        old_timeout = getattr(config, timeout_attr)
        setattr(config, timeout_attr, 3)
        try:
            res = client_cls().generate("Reply with only the word OK.")
            return bool(res)
        except Exception:
            return False
        finally:
            setattr(config, timeout_attr, old_timeout)

    @staticmethod
    def _check_cloud_status(
        key_getter: Callable[[], str],
        timeout_attr: str,
        client_cls: Type[Any],
        run_handshakes: bool,
    ) -> str:
        if not key_getter():
            return "UNCONFIGURED (Missing API Key)"
        if not run_handshakes:
            return "CONFIGURED (Key Present)"
        old_timeout = getattr(config, timeout_attr)
        setattr(config, timeout_attr, 3)
        try:
            res = client_cls().generate("Reply with only the word OK.")
            if res:
                return "ONLINE (Connected)"
            return f"ONLINE (Unexpected response: {str(res).strip()})"
        except Exception as e:
            return f"CONNECTION FAILED: {e}"
        finally:
            setattr(config, timeout_attr, old_timeout)

    @classmethod
    def is_gemini_online(cls) -> bool:
        return cls._probe_cloud_client(config.get_gemini_api_key, "GEMINI_TIMEOUT", GeminiClient)

    @classmethod
    def is_claude_online(cls) -> bool:
        return cls._probe_cloud_client(config.get_claude_api_key, "CLAUDE_TIMEOUT", ClaudeClient)

    @staticmethod
    def _detect_ollama(gemma_url: str, gemma_model: str) -> str:
        from maca.models.local_gemma import open_ollama_url

        base_url = normalize_ollama_url(gemma_url).rstrip("/")
        try:
            req = urllib.request.Request(f"{base_url}/api/tags", method="GET")
            with open_ollama_url(req, timeout=2) as res:
                if res.status in (200, 204):
                    return f"ONLINE (Ollama HTTP - {gemma_model})"
        except Exception:
            pass

        # When targeting a non-loopback host/sidecar Ollama server, do not fall back to
        # local process inspection inside the container.
        if is_remote_ollama_url(base_url):
            return f"OFFLINE (Ollama Unreachable at {base_url})"

        # Inside a container, fall back to host gateway aliases if loopback failed.
        if is_running_in_container():
            for candidate in CONTAINER_OLLAMA_CANDIDATES:
                cand_base = normalize_ollama_url(candidate).rstrip("/")
                try:
                    req = urllib.request.Request(f"{cand_base}/api/tags", method="GET")
                    with open_ollama_url(req, timeout=1.5) as res:
                        if res.status in (200, 204):
                            config.OLLAMA_API_URL = cand_base
                            return f"ONLINE (Ollama HTTP - {gemma_model} @ {cand_base})"
                except Exception:
                    pass

        ollama_exe = shutil.which("ollama") or "ollama"
        try:
            res = subprocess.run(
                [ollama_exe, "list"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=2,
            )
            if res.returncode == 0 and res.stdout.strip():
                return f"ONLINE (Ollama CLI - {gemma_model})"
        except Exception:
            pass

        try:
            cmd = (
                ["tasklist", "/FI", "IMAGENAME eq ollama.exe", "/NH"]
                if sys.platform == "win32"
                else ["pgrep", "-af", "ollama"]
            )
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=2,
            )
            found = (
                "ollama.exe" in res.stdout.lower()
                if sys.platform == "win32"
                else bool(res.stdout.strip())
            )
            if res.returncode == 0 and found:
                return f"ONLINE (Ollama Running - {gemma_model})"
        except Exception:
            pass

        return "OFFLINE (Ollama Not Running)"

    @classmethod
    def check_backends_status(cls, run_handshakes: bool = False) -> Dict[str, str]:
        """Checks status of Gemma (Ollama), Gemini, and Claude backends."""
        return {
            "Gemma": cls._detect_ollama(config.OLLAMA_API_URL, config.OLLAMA_MODEL),
            "Gemini": cls._check_cloud_status(
                config.get_gemini_api_key, "GEMINI_TIMEOUT", GeminiClient, run_handshakes
            ),
            "Claude": cls._check_cloud_status(
                config.get_claude_api_key, "CLAUDE_TIMEOUT", ClaudeClient, run_handshakes
            ),
        }
