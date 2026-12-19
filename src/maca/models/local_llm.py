"""Model-agnostic local LLM client interface (backed by Ollama)."""

from maca.models.local_gemma import (
    LocalGemmaClient,
    LocalLLMClient,
    LocalOllamaClient,
    open_ollama_url,
)

__all__ = [
    "LocalOllamaClient",
    "LocalLLMClient",
    "LocalGemmaClient",
    "open_ollama_url",
]
