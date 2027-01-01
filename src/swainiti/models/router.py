from typing import Any, Callable, Optional, Tuple

from swainiti import swainiti_config as config
from swainiti.health import BackendHealthService
from swainiti.local_model_selector import (
    SUPPORTED_LOCAL_FAMILIES,
    resolve_local_model_profile,
    select_local_model,
)
from swainiti.models.claude import ClaudeClient
from swainiti.models.gemini import GeminiClient
from swainiti.models.local_llm import LocalOllamaClient

_LOCAL_FAMILY_OVERRIDES = frozenset(
    fam.upper() for fam in SUPPORTED_LOCAL_FAMILIES if fam != "auto"
)


def format_local_model_label(model_tag: Optional[str] = None) -> str:
    """Format the standardized ``LOCAL`` label including the resolved Ollama model tag."""
    tag = (model_tag or "").strip()
    return f"LOCAL ({tag})" if tag else "LOCAL"


def _instantiate_local_client(family_override: Optional[str] = None) -> LocalOllamaClient:
    """Instantiate a local Ollama client, optionally targeting a specific open-model family."""
    fam = (family_override or "").strip().lower()
    if fam and fam != "auto":
        current_model = str(getattr(config, "OLLAMA_MODEL", "") or "").strip()
        if current_model and resolve_local_model_profile(current_model).family == fam:
            return LocalOllamaClient(model=current_model)
        selection = select_local_model(family=fam)
        if not selection.supported:
            raise RuntimeError(selection.reason)
        if selection.model:
            return LocalOllamaClient(model=selection.model)
    return LocalOllamaClient()


class ModelRouter:
    """Selects the optimal model client based on complexity, backend availability,
    and user-specified overrides.
    """

    @staticmethod
    def select_model(
        complexity: str,
        model_override: Optional[str] = None,
        is_gemini_online_fn: Optional[Callable[[], bool]] = None,
        is_claude_online_fn: Optional[Callable[[], bool]] = None,
    ) -> Tuple[str, Any]:
        """Returns (model_name, client_instance)."""
        if model_override:
            model_name = model_override.strip().upper()
            if model_name.startswith("GEMINI"):
                config.validate_config(complexity, selected_agent="GEMINI")
                return model_name, GeminiClient(model=config.resolve_gemini_model(complexity))
            if model_name.startswith("CLAUDE"):
                config.validate_config(complexity, selected_agent="CLAUDE")
                return model_name, ClaudeClient()
            if model_name == "LOCAL" or model_name.startswith("LOCAL "):
                config.validate_config(complexity, selected_agent="LOCAL")
                client = _instantiate_local_client()
                return format_local_model_label(client.model), client
            if model_name in _LOCAL_FAMILY_OVERRIDES:
                config.validate_config(complexity, selected_agent="LOCAL")
                client = _instantiate_local_client(family_override=model_name.lower())
                return format_local_model_label(client.model), client
            # Treat explicit Ollama tags (e.g. "qwen3-coder:30b") or unknown names as local override
            config.validate_config(complexity, selected_agent="LOCAL")
            explicit_tag = model_override.strip() if ":" in model_override else None
            client = LocalOllamaClient(model=explicit_tag)
            return format_local_model_label(client.model), client

        if complexity == "SIMPLE":
            client = _instantiate_local_client()
            return format_local_model_label(client.model), client

        check_gemini = is_gemini_online_fn or BackendHealthService.is_gemini_online
        check_claude = is_claude_online_fn or BackendHealthService.is_claude_online

        gemini_online = check_gemini()
        claude_online = check_claude()

        if complexity == "MEDIUM":
            if gemini_online:
                config.validate_config(complexity, selected_agent="GEMINI")
                return "GEMINI (REMOTE)", GeminiClient(
                    model=config.resolve_gemini_model(complexity)
                )
            if claude_online:
                config.validate_config(complexity, selected_agent="CLAUDE")
                return "CLAUDE (REMOTE)", ClaudeClient()
            config.validate_config(complexity, selected_agent="LOCAL")
            client = _instantiate_local_client()
            return format_local_model_label(client.model), client

        # COMPLEX and VERY_COMPLEX
        if claude_online:
            config.validate_config(complexity, selected_agent="CLAUDE")
            return "CLAUDE (REMOTE)", ClaudeClient()
        if gemini_online:
            config.validate_config(complexity, selected_agent="GEMINI")
            return "GEMINI (REMOTE)", GeminiClient(model=config.resolve_gemini_model(complexity))
        config.validate_config(complexity, selected_agent="LOCAL")
        client = _instantiate_local_client()
        return format_local_model_label(client.model), client
