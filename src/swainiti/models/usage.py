"""Normalized token usage & internal retry metadata across Swainiti model clients."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from swainiti.token_budget import estimate_tokens


@dataclass
class ModelUsage:
    """Normalized token usage and internal retry metadata for a single model invocation."""

    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    total_tokens: int = 0
    usage_source: str = "provider"  # "provider" | "estimated"
    retries: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.input_tokens = max(0, int(self.input_tokens or 0))
        self.output_tokens = max(0, int(self.output_tokens or 0))
        self.thinking_tokens = max(0, int(self.thinking_tokens or 0))
        raw_total = int(self.total_tokens or 0)
        computed = self.input_tokens + self.output_tokens + self.thinking_tokens
        self.total_tokens = raw_total if raw_total > 0 else computed
        if self.usage_source not in ("provider", "estimated"):
            self.usage_source = "estimated"


def estimate_usage(
    prompt: str = "",
    system_instruction: str = "",
    response_text: str = "",
    *,
    retries: Optional[List[Dict[str, Any]]] = None,
) -> ModelUsage:
    """Build deterministic character-based token usage estimates when provider counts are absent."""
    in_text = f"{system_instruction}\n\n{prompt}" if system_instruction else (prompt or "")
    in_tokens = estimate_tokens(in_text) if in_text else 0
    out_tokens = estimate_tokens(response_text) if response_text else 0
    return ModelUsage(
        input_tokens=in_tokens,
        output_tokens=out_tokens,
        thinking_tokens=0,
        total_tokens=in_tokens + out_tokens,
        usage_source="estimated",
        retries=list(retries or []),
    )


def extract_client_usage(
    client: Any,
    *,
    prompt: str = "",
    system_instruction: str = "",
    response_text: str = "",
    consume: bool = True,
) -> ModelUsage:
    """Read ``client.last_usage`` when populated by a provider, else fall back to estimation."""
    raw_usage = getattr(client, "last_usage", None)
    if consume and hasattr(client, "last_usage"):
        try:
            client.last_usage = None
        except Exception:
            pass
    if isinstance(raw_usage, ModelUsage):
        # If an error/retry recorded retries with 0 input tokens, backfill input estimate cleanly.
        if raw_usage.usage_source == "estimated" and raw_usage.input_tokens == 0 and prompt:
            est = estimate_usage(
                prompt, system_instruction, response_text, retries=raw_usage.retries
            )
            return est
        return raw_usage
    return estimate_usage(prompt, system_instruction, response_text)
