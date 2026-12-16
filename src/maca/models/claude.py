import json
import urllib.error
import urllib.request
from datetime import date
from typing import Any, Optional

from maca import maca_config as config
from maca.model_knowledge import resolve_model_knowledge_cutoff
from maca.schemas import to_claude_json_schema


class ClaudeClient:
    def __init__(self):
        self.api_key = config.get_claude_api_key()
        self.model = config.CLAUDE_MODEL
        self.timeout = config.CLAUDE_TIMEOUT_SECONDS

    def get_context_window(self) -> int:
        """Return the configured context window for Claude models."""
        return int(config.CLAUDE_CONTEXT_WINDOW)

    def get_knowledge_cutoff(self) -> Optional[date]:
        """Return the training knowledge cutoff date for this Claude model."""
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
        if not self.api_key:
            if config.MOCK_GEMMA_FALLBACK:
                return self._generate_mock(prompt, system_instruction)
            raise ValueError("CLAUDE_API_KEY is not set.")

        url = "https://api.anthropic.com/v1/messages"

        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 4096,
            "temperature": config.resolve_llm_temperature(temperature, max_value=1.0),
            "messages": [{"role": "user", "content": prompt}],
        }

        if system_instruction:
            payload["system"] = system_instruction

        claude_schema = to_claude_json_schema(response_schema)
        if claude_schema is not None:
            payload["output_config"] = {
                "format": {
                    "type": "json_schema",
                    "schema": claude_schema,
                }
            }

        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }

        # Setup secure SSL context using certifi if available
        import ssl

        try:
            import certifi

            ssl_context = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            ssl_context = ssl.create_default_context()

        def _post_claude(body: dict[str, Any]) -> str:
            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout, context=ssl_context) as response:
                res = json.loads(response.read().decode("utf-8"))
                content_blocks = res.get("content", [])
                if content_blocks:
                    texts = [
                        block.get("text", "")
                        for block in content_blocks
                        if block.get("type") == "text"
                    ]
                    if texts:
                        return "\n".join(texts)
                return "Error: Empty response from Claude."

        try:
            try:
                return _post_claude(payload)
            except urllib.error.HTTPError as e:
                if e.code != 400:
                    raise
                if "output_config" in payload:
                    payload.pop("output_config", None)
                    try:
                        return _post_claude(payload)
                    except urllib.error.HTTPError as retry_err:
                        if retry_err.code != 400 or "temperature" not in payload:
                            raise
                if "temperature" in payload:
                    payload.pop("temperature", None)
                    return _post_claude(payload)
                raise
        except urllib.error.HTTPError as e:
            error_body = e.read().decode("utf-8")
            try:
                err_json = json.loads(error_body)
                msg = err_json.get("error", {}).get("message", error_body)
                err_type = err_json.get("error", {}).get("type", "")
                err_msg = f"{err_type}: {msg}"
            except Exception:
                err_msg = error_body
            if config.MOCK_GEMMA_FALLBACK:
                return self._generate_mock(prompt, system_instruction)
            raise RuntimeError(f"Claude API request failed (HTTP {e.code}): {err_msg}")
        except Exception as e:
            if config.MOCK_GEMMA_FALLBACK:
                return self._generate_mock(prompt, system_instruction)
            raise RuntimeError(f"Claude API request failed: {e}")

    def _generate_mock(self, prompt, system_instruction=""):
        """Delegate test-only offline mock generation to ``_test_mocks``."""
        from maca.models._test_mocks import generate_test_mock_response

        return generate_test_mock_response("claude", prompt, system_instruction)
