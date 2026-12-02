import json
import urllib.error
import urllib.request
from datetime import date
from typing import Any, Optional

from maca import maca_config as config
from maca.model_knowledge import resolve_model_knowledge_cutoff


class GeminiClient:
    def __init__(self, model: Optional[str] = None):
        self.api_key = config.get_gemini_api_key()
        self.model = model or config.GEMINI_MODEL
        self.timeout = config.GEMINI_TIMEOUT_SECONDS

    def get_context_window(self) -> int:
        """Return the configured context window for Gemini models."""
        return int(config.GEMINI_CONTEXT_WINDOW)

    def get_knowledge_cutoff(self) -> Optional[date]:
        """Return the training knowledge cutoff date for this Gemini model."""
        return resolve_model_knowledge_cutoff(
            self.model,
            env_override=getattr(config, "MODEL_KNOWLEDGE_CUTOFF", "") or None,
        )

    def generate(self, prompt, system_instruction=""):
        if not self.api_key:
            if config.MOCK_GEMMA_FALLBACK:
                return self._generate_mock(prompt, system_instruction)
            raise ValueError("GEMINI_API_KEY is not set.")

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"

        payload: dict[str, Any] = {"contents": [{"parts": [{"text": prompt}]}]}

        if system_instruction:
            payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

        # Setup secure SSL context using certifi if available
        import ssl

        try:
            import certifi

            ssl_context = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            ssl_context = ssl.create_default_context()

        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout, context=ssl_context) as response:
                res = json.loads(response.read().decode("utf-8"))
                # Extract response text
                candidates = res.get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    if parts:
                        return parts[0].get("text", "")
                return "Error: Empty response from Gemini."
        except urllib.error.HTTPError as e:
            error_body = e.read().decode("utf-8")
            if config.MOCK_GEMMA_FALLBACK:
                return self._generate_mock(prompt, system_instruction)
            raise RuntimeError(f"Gemini API request failed (HTTP {e.code}): {error_body}")
        except Exception as e:
            if config.MOCK_GEMMA_FALLBACK:
                return self._generate_mock(prompt, system_instruction)
            raise RuntimeError(f"Gemini API request failed: {e}")

    def _generate_mock(self, prompt, system_instruction=""):
        """Delegate test-only offline mock generation to ``_test_mocks``."""
        from maca.models._test_mocks import generate_test_mock_response

        return generate_test_mock_response("gemini", prompt, system_instruction)
