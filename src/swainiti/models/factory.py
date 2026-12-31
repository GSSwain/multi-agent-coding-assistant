import re
from typing import Any, Optional

from swainiti import swainiti_config as config
from swainiti.models.claude import ClaudeClient
from swainiti.models.gemini import GeminiClient
from swainiti.models.local_llm import LocalOllamaClient

_LOCAL_PAREN_TAG_RE = re.compile(r"^LOCAL\s*\(([^)]+)\)$", re.IGNORECASE)


def get_model_client(model_name: Optional[str] = None, complexity: Optional[str] = None) -> Any:
    """Instantiate and return the appropriate model client based on model name and complexity."""
    if not model_name:
        return LocalOllamaClient()

    raw = model_name.strip()
    name = raw.upper()
    if "GEMINI" in name:
        return GeminiClient(model=config.resolve_gemini_model(complexity))
    if "CLAUDE" in name:
        return ClaudeClient()
    m = _LOCAL_PAREN_TAG_RE.match(raw)
    if m:
        tag = m.group(1).strip()
        if tag and tag.upper() != "LOCAL":
            return LocalOllamaClient(model=tag)
    return LocalOllamaClient()
