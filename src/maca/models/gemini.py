import json
import urllib.error
import urllib.request
from datetime import date
from typing import Any, Optional

from maca import maca_config as config
from maca.model_knowledge import resolve_model_knowledge_cutoff
from maca.models.usage import ModelUsage, estimate_usage
from maca.schemas import to_gemini_response_schema


class GeminiClient:
    def __init__(self, model: Optional[str] = None):
        self.api_key = config.get_gemini_api_key()
        self.model = model or config.GEMINI_MODEL
        self.timeout = config.GEMINI_TIMEOUT_SECONDS
        self.last_usage: Optional[ModelUsage] = None

    def get_context_window(self) -> int:
        """Return the configured context window for Gemini models."""
        return int(config.GEMINI_CONTEXT_WINDOW)

    def get_knowledge_cutoff(self) -> Optional[date]:
        """Return the training knowledge cutoff date for this Gemini model."""
        return resolve_model_knowledge_cutoff(
            self.model,
            env_override=getattr(config, "MODEL_KNOWLEDGE_CUTOFF", "") or None,
        )

    def generate(
        self,
        prompt,
        system_instruction="",
        *,
        response_schema: Optional[Any] = None,
        temperature: Optional[float] = None,
    ):
        self.last_usage = None
        if not self.api_key:
            if config.MOCK_GEMMA_FALLBACK:
                mock_text = self._generate_mock(prompt, system_instruction)
                self.last_usage = estimate_usage(prompt, system_instruction, mock_text)
                return mock_text
            raise ValueError("GEMINI_API_KEY is not set.")

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"

        payload: dict[str, Any] = {"contents": [{"parts": [{"text": prompt}]}]}

        if system_instruction:
            payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

        generation_config: dict[str, Any] = {
            "temperature": config.resolve_llm_temperature(temperature, max_value=2.0),
        }
        gemini_schema = to_gemini_response_schema(response_schema)
        if gemini_schema is not None:
            generation_config["responseMimeType"] = "application/json"
            generation_config["responseSchema"] = gemini_schema
        payload["generationConfig"] = generation_config

        # Setup secure SSL context using certifi if available
        import ssl

        try:
            import certifi

            ssl_context = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            ssl_context = ssl.create_default_context()

        def _post_gemini(body: dict[str, Any]) -> str:
            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout, context=ssl_context) as response:
                res = json.loads(response.read().decode("utf-8"))
                text = "Error: Empty response from Gemini."
                candidates = res.get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    if parts:
                        text = str(parts[0].get("text", ""))
                usage_meta = res.get("usageMetadata")
                if isinstance(usage_meta, dict) and any(
                    isinstance(usage_meta.get(k), int)
                    for k in ("promptTokenCount", "candidatesTokenCount", "totalTokenCount")
                ):
                    self.last_usage = ModelUsage(
                        input_tokens=int(usage_meta.get("promptTokenCount") or 0),
                        output_tokens=int(usage_meta.get("candidatesTokenCount") or 0),
                        thinking_tokens=int(usage_meta.get("thoughtsTokenCount") or 0),
                        total_tokens=int(usage_meta.get("totalTokenCount") or 0),
                        usage_source="provider",
                    )
                else:
                    self.last_usage = estimate_usage(prompt, system_instruction, text)
                return text

        try:
            try:
                return _post_gemini(payload)
            except urllib.error.HTTPError as e:
                if e.code != 400 or "generationConfig" not in payload:
                    raise
                gen_cfg = payload["generationConfig"]
                if "responseSchema" in gen_cfg or "responseMimeType" in gen_cfg:
                    gen_cfg.pop("responseMimeType", None)
                    gen_cfg.pop("responseSchema", None)
                    try:
                        return _post_gemini(payload)
                    except urllib.error.HTTPError as retry_err:
                        if retry_err.code != 400:
                            raise
                payload.pop("generationConfig", None)
                return _post_gemini(payload)
        except urllib.error.HTTPError as e:
            error_body = e.read().decode("utf-8")
            if config.MOCK_GEMMA_FALLBACK:
                mock_text = self._generate_mock(prompt, system_instruction)
                self.last_usage = estimate_usage(prompt, system_instruction, mock_text)
                return mock_text
            self.last_usage = estimate_usage(prompt, system_instruction, "")
            raise RuntimeError(f"Gemini API request failed (HTTP {e.code}): {error_body}")
        except Exception as e:
            if config.MOCK_GEMMA_FALLBACK:
                mock_text = self._generate_mock(prompt, system_instruction)
                self.last_usage = estimate_usage(prompt, system_instruction, mock_text)
                return mock_text
            self.last_usage = estimate_usage(prompt, system_instruction, "")
            raise RuntimeError(f"Gemini API request failed: {e}")

    def _generate_mock(self, prompt, system_instruction=""):
        """Delegate test-only offline mock generation to ``_test_mocks``."""
        from maca.models._test_mocks import generate_test_mock_response

        return generate_test_mock_response("gemini", prompt, system_instruction)
