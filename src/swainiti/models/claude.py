import json
import urllib.error
import urllib.request
from datetime import date
from typing import Any, Optional, Tuple

from swainiti import swainiti_config as config
from swainiti.model_knowledge import resolve_model_knowledge_cutoff
from swainiti.models.http_utils import create_ssl_context
from swainiti.models.usage import ModelUsage, estimate_usage
from swainiti.schemas import to_claude_json_schema


def _parse_claude_response(
    res: dict[str, Any], prompt: str, system_instruction: str
) -> Tuple[str, ModelUsage]:
    texts = [
        block.get("text", "")
        for block in res.get("content", [])
        if isinstance(block, dict) and block.get("type") == "text"
    ]
    text = "\n".join(texts) if texts else "Error: Empty response from Claude."
    usage_obj = res.get("usage")
    if isinstance(usage_obj, dict) and any(
        isinstance(usage_obj.get(k), int) for k in ("input_tokens", "output_tokens")
    ):
        in_tok = int(usage_obj.get("input_tokens") or 0)
        out_tok = int(usage_obj.get("output_tokens") or 0)
        usage = ModelUsage(
            input_tokens=in_tok,
            output_tokens=out_tok,
            thinking_tokens=0,
            total_tokens=in_tok + out_tok,
            usage_source="provider",
        )
    else:
        usage = estimate_usage(prompt, system_instruction, text)
    return text, usage


def _format_claude_http_error(error_body: str) -> str:
    try:
        err_json = json.loads(error_body)
        msg = err_json.get("error", {}).get("message", error_body)
        err_type = err_json.get("error", {}).get("type", "")
        return f"{err_type}: {msg}"
    except Exception:
        return error_body


class ClaudeClient:
    def __init__(self):
        self.api_key = config.get_claude_api_key()
        self.model = config.CLAUDE_MODEL
        self.timeout = config.CLAUDE_TIMEOUT_SECONDS
        self.last_usage: Optional[ModelUsage] = None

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
        self.last_usage = None
        if not self.api_key:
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
            payload["output_config"] = {"format": {"type": "json_schema", "schema": claude_schema}}

        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        ssl_context = create_ssl_context()

        def _post_claude(body: dict[str, Any]) -> str:
            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout, context=ssl_context) as response:
                res = json.loads(response.read().decode("utf-8"))
            text, self.last_usage = _parse_claude_response(res, prompt, system_instruction)
            return text

        try:
            return self._post_with_400_fallback(_post_claude, payload)
        except urllib.error.HTTPError as e:
            err_msg = _format_claude_http_error(e.read().decode("utf-8"))
            self.last_usage = estimate_usage(prompt, system_instruction, "")
            raise RuntimeError(f"Claude API request failed (HTTP {e.code}): {err_msg}")
        except Exception as e:
            self.last_usage = estimate_usage(prompt, system_instruction, "")
            raise RuntimeError(f"Claude API request failed: {e}")

    @staticmethod
    def _post_with_400_fallback(post_fn: Any, payload: dict[str, Any]) -> str:
        try:
            return str(post_fn(payload))
        except urllib.error.HTTPError as e:
            if e.code != 400:
                raise
            first_err = e
        if "output_config" in payload:
            payload.pop("output_config", None)
            try:
                return str(post_fn(payload))
            except urllib.error.HTTPError as retry_err:
                if retry_err.code != 400 or "temperature" not in payload:
                    raise
        if "temperature" in payload:
            payload.pop("temperature", None)
            return str(post_fn(payload))
        raise first_err
