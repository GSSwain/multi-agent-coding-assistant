import math
import os
from typing import Any, Optional, Tuple

from swainiti.local_model_selector import (
    OS_HEADROOM_GB,
    LocalModelSelection,
    load_local_model_config,
    select_local_model,
)
from swainiti.thinking_policy import ThinkingLevel, parse_thinking_level

_gemini_key = None


def get_gemini_api_key():
    global _gemini_key
    if _gemini_key is not None:
        return _gemini_key
    _gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    return _gemini_key


_claude_key = None


def get_claude_api_key():
    global _claude_key
    if _claude_key is not None:
        return _claude_key
    _claude_key = os.environ.get("CLAUDE_API_KEY", "").strip()
    return _claude_key


def get_google_search_api_key() -> str:
    """Return optional Google Programmable Search (Custom Search JSON API) key."""
    return os.environ.get("GOOGLE_SEARCH_API_KEY", "").strip()


def get_google_search_cx() -> str:
    """Return optional Google Programmable Search Engine ID (cx)."""
    return os.environ.get("GOOGLE_SEARCH_CX", "").strip()


def _resolve_ollama_settings() -> Tuple[str, int, str, bool]:
    """Resolve local Ollama model and runtime settings.

    Precedence:
    1. Explicit environment variables (`OLLAMA_MODEL`, `OLLAMA_NUM_CTX`, etc.)
    2. Persisted local model config (`~/.swainiti/local_model.env` or `SWAINITI_LOCAL_MODEL_CONFIG`)
    3. Automatic memory-aware multi-family local model selection (`select_local_model()`)
    """
    persisted = load_local_model_config()
    try:
        headroom_gb = float(os.environ.get("SWAINITI_OS_HEADROOM_GB", str(OS_HEADROOM_GB)))
    except ValueError:
        headroom_gb = OS_HEADROOM_GB

    preferred_family = (
        os.environ.get("SWAINITI_LOCAL_MODEL_FAMILY", "").strip().lower()
        or persisted.get("SWAINITI_LOCAL_MODEL_FAMILY", "").strip().lower()
        or "auto"
    )

    selection: Optional[LocalModelSelection] = None

    def _get_selection() -> LocalModelSelection:
        nonlocal selection
        if selection is None:
            selection = select_local_model(headroom_gb=headroom_gb, family=preferred_family)
        return selection

    model = (
        os.environ.get("OLLAMA_MODEL", "").strip()
        or persisted.get("OLLAMA_MODEL", "").strip()
        or _get_selection().model
    )

    num_ctx: Optional[int] = None
    for raw_ctx in (
        os.environ.get("OLLAMA_NUM_CTX", "").strip(),
        persisted.get("OLLAMA_NUM_CTX", "").strip(),
    ):
        if raw_ctx:
            try:
                parsed = int(raw_ctx)
                if parsed > 0:
                    num_ctx = parsed
                    break
            except ValueError:
                pass
    if num_ctx is None:
        num_ctx = _get_selection().num_ctx

    kv_cache_type = (
        os.environ.get("OLLAMA_KV_CACHE_TYPE", "").strip()
        or persisted.get("OLLAMA_KV_CACHE_TYPE", "").strip()
        or "q8_0"
    )
    flash_raw = (
        os.environ.get("OLLAMA_FLASH_ATTENTION", "").strip()
        or persisted.get("OLLAMA_FLASH_ATTENTION", "").strip()
        or "1"
    )
    flash_attention = flash_raw.lower() in ("1", "true", "yes", "on")

    return model, num_ctx, kv_cache_type, flash_attention


OLLAMA_API_URL = os.environ.get("OLLAMA_API_URL", "http://localhost:11434")
LOCAL_MODEL_FAMILY = (
    os.environ.get("SWAINITI_LOCAL_MODEL_FAMILY", "").strip().lower()
    or load_local_model_config().get("SWAINITI_LOCAL_MODEL_FAMILY", "").strip().lower()
    or "auto"
)
OLLAMA_MODEL, OLLAMA_NUM_CTX, OLLAMA_KV_CACHE_TYPE, OLLAMA_FLASH_ATTENTION = (
    _resolve_ollama_settings()
)

OLLAMA_THINK: Optional[ThinkingLevel] = parse_thinking_level(os.environ.get("OLLAMA_THINK"))
OLLAMA_ADAPTIVE_THINKING: bool = os.environ.get(
    "SWAINITI_ADAPTIVE_THINKING", "true"
).strip().lower() not in ("0", "false", "no", "off")

# Anti-repetition & max output token guardrails for local Ollama models
try:
    _raw_rp = float(os.environ.get("OLLAMA_REPEAT_PENALTY", "1.1").strip() or "1.1")
    OLLAMA_REPEAT_PENALTY: float = (
        1.1 if math.isnan(_raw_rp) or math.isinf(_raw_rp) else max(1.0, min(2.0, _raw_rp))
    )
except ValueError:
    OLLAMA_REPEAT_PENALTY = 1.1

try:
    _raw_np = int(os.environ.get("OLLAMA_NUM_PREDICT", "0").strip() or "0")
    OLLAMA_NUM_PREDICT: int = max(0, _raw_np)
except ValueError:
    OLLAMA_NUM_PREDICT = 0

# Configurable timeouts (seconds) for local and cloud model API calls
_raw_ollama_timeout = os.environ.get("OLLAMA_TIMEOUT_SECONDS", "").strip()
OLLAMA_TIMEOUT_EXPLICIT: Optional[float] = None
if _raw_ollama_timeout:
    try:
        _parsed_ot = float(_raw_ollama_timeout)
        if _parsed_ot > 0:
            OLLAMA_TIMEOUT_EXPLICIT = _parsed_ot
    except ValueError:
        pass
OLLAMA_TIMEOUT_SECONDS: float = (
    OLLAMA_TIMEOUT_EXPLICIT if OLLAMA_TIMEOUT_EXPLICIT is not None else 120.0
)

try:
    GEMINI_TIMEOUT_SECONDS = float(os.environ.get("GEMINI_TIMEOUT_SECONDS", "90"))
except ValueError:
    GEMINI_TIMEOUT_SECONDS = 90.0

try:
    CLAUDE_TIMEOUT_SECONDS = float(os.environ.get("CLAUDE_TIMEOUT_SECONDS", "90"))
except ValueError:
    CLAUDE_TIMEOUT_SECONDS = 90.0

OLLAMA_TIMEOUT = OLLAMA_TIMEOUT_SECONDS
GEMINI_TIMEOUT = GEMINI_TIMEOUT_SECONDS
CLAUDE_TIMEOUT = CLAUDE_TIMEOUT_SECONDS

# Claude model to use for API calls
CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL", "claude-opus-5-5")

# Gemini models to use for API calls:
# - GEMINI_MODEL: default for MEDIUM complexity (and standard Gemini calls)
# - GEMINI_COMPLEX_MODEL: used for COMPLEX / VERY_COMPLEX tasks in Gemini-configured mode
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen")
GEMINI_COMPLEX_MODEL = os.environ.get("GEMINI_COMPLEX_MODEL", "gemini-4-neon")


def resolve_gemini_model(complexity: Optional[str] = None) -> str:
    """Resolve the Gemini model ID appropriate for the given task complexity.

    - COMPLEX / VERY_COMPLEX -> GEMINI_COMPLEX_MODEL (default: gemini-4-neon)
    - MEDIUM / SIMPLE / unspecified -> GEMINI_MODEL (default: gemini-4-hydrogen)
    """
    if complexity and complexity.strip().upper() in ("COMPLEX", "VERY_COMPLEX"):
        return GEMINI_COMPLEX_MODEL
    return GEMINI_MODEL


# Recency window (in minutes) used to disambiguate multiple recent tasks on 'continue'
try:
    CONTINUE_RECENT_WINDOW_MINUTES = float(os.environ.get("SWAINITI_CONTINUE_WINDOW_MINUTES", "5"))
except ValueError:
    CONTINUE_RECENT_WINDOW_MINUTES = 5.0


def _parse_int_env(value: Optional[str], default: int) -> int:
    if value is None or not value.strip():
        return default
    try:
        return int(value.strip())
    except ValueError:
        return default


def _parse_float_env(value: Optional[str], default: float) -> float:
    if value is None or not value.strip():
        return default
    try:
        parsed = float(value.strip())
    except ValueError:
        return default
    if math.isnan(parsed) or math.isinf(parsed):
        return default
    return parsed


def _parse_optional_nonneg_int_env(value: Optional[str]) -> Optional[int]:
    if value is None or not value.strip():
        return None
    try:
        parsed = int(value.strip())
    except ValueError:
        return None
    return parsed if parsed >= 0 else None


DEFAULT_LLM_TEMPERATURE: float = 0.1


def parse_llm_temperature(value: Optional[Any], default: float = DEFAULT_LLM_TEMPERATURE) -> float:
    """Parse a non-negative LLM sampling temperature, falling back to ``default`` on invalid values."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return default
        raw: Any = stripped
    else:
        raw = value
    try:
        parsed = float(raw)
    except (TypeError, ValueError):
        return default
    if math.isnan(parsed) or math.isinf(parsed) or parsed < 0.0:
        return default
    return parsed


LLM_TEMPERATURE: float = parse_llm_temperature(
    os.environ.get("SWAINITI_LLM_TEMPERATURE"), DEFAULT_LLM_TEMPERATURE
)


def resolve_llm_temperature(
    override: Optional[Any] = None,
    *,
    max_value: Optional[float] = None,
) -> float:
    """Resolve the effective LLM temperature with optional per-call override and provider ceiling."""
    base_temp = parse_llm_temperature(LLM_TEMPERATURE, DEFAULT_LLM_TEMPERATURE)
    effective = parse_llm_temperature(override, base_temp) if override is not None else base_temp
    if max_value is not None:
        effective = min(effective, float(max_value))
    return effective


# Pre-flight context token budget settings to prevent silent local truncation
_raw_explicit_budget = os.environ.get("SWAINITI_CONTEXT_TOKEN_BUDGET")
CONTEXT_TOKEN_BUDGET_OVERRIDE: Optional[int] = _parse_optional_nonneg_int_env(_raw_explicit_budget)

_raw_context_budget = _raw_explicit_budget
if _raw_context_budget is None or not _raw_context_budget.strip():
    _raw_context_budget = os.environ.get("OLLAMA_NUM_CTX")

_default_local_budget = OLLAMA_NUM_CTX if OLLAMA_NUM_CTX > 0 else 16384
CONTEXT_TOKEN_BUDGET: int = _parse_int_env(_raw_context_budget, _default_local_budget)
if CONTEXT_TOKEN_BUDGET < 0:
    CONTEXT_TOKEN_BUDGET = _default_local_budget

_raw_gemini_ctx = os.environ.get("SWAINITI_GEMINI_CONTEXT_WINDOW")
GEMINI_CONTEXT_WINDOW: int = _parse_int_env(_raw_gemini_ctx, 50000)
if GEMINI_CONTEXT_WINDOW <= 0:
    GEMINI_CONTEXT_WINDOW = 50000

_raw_claude_ctx = os.environ.get("SWAINITI_CLAUDE_CONTEXT_WINDOW")
CLAUDE_CONTEXT_WINDOW: int = _parse_int_env(_raw_claude_ctx, 50000)
if CLAUDE_CONTEXT_WINDOW <= 0:
    CLAUDE_CONTEXT_WINDOW = 50000

_raw_reserve_ratio = os.environ.get("SWAINITI_CONTEXT_OUTPUT_RESERVE_RATIO")
CONTEXT_OUTPUT_RESERVE_RATIO: float = _parse_float_env(_raw_reserve_ratio, 0.30)

_raw_budget_enabled = os.environ.get("SWAINITI_CONTEXT_BUDGET_ENABLED", "true").strip().lower()
CONTEXT_BUDGET_ENABLED: bool = _raw_budget_enabled not in {"false", "0", "no", "off"}

# Researcher Agent point-to-point A2A consultation settings:
# - "auto" (default): mandatory on local LLM (Ollama/Gemma), optional on cloud LLMs
# - "always": consult ResearcherAgent for both local and cloud LLMs
# - "off": disable automatic consultation (explicit direct calls still work)
_raw_researcher_mode = os.environ.get("SWAINITI_RESEARCHER_MODE", "auto").strip().lower()
RESEARCHER_MODE: str = (
    _raw_researcher_mode if _raw_researcher_mode in {"auto", "always", "off"} else "auto"
)

_raw_researcher_web = os.environ.get("SWAINITI_RESEARCHER_WEB_ENABLED", "true").strip().lower()
RESEARCHER_WEB_ENABLED: bool = _raw_researcher_web not in {"false", "0", "no", "off"}

_raw_researcher_google_search = (
    os.environ.get("SWAINITI_RESEARCHER_GOOGLE_SEARCH_ENABLED", "true").strip().lower()
)
RESEARCHER_GOOGLE_SEARCH_ENABLED: bool = _raw_researcher_google_search not in {
    "false",
    "0",
    "no",
    "off",
}
RESEARCHER_GOOGLE_SEARCH_MAX_RESULTS: int = max(
    1, _parse_int_env(os.environ.get("SWAINITI_RESEARCHER_GOOGLE_SEARCH_MAX_RESULTS"), 5)
)
RESEARCHER_GOOGLE_SEARCH_MAX_FOLLOW: int = max(
    1, _parse_int_env(os.environ.get("SWAINITI_RESEARCHER_GOOGLE_SEARCH_MAX_FOLLOW"), 2)
)

RESEARCHER_HTTP_TIMEOUT_SECONDS: float = _parse_float_env(
    os.environ.get("SWAINITI_RESEARCHER_HTTP_TIMEOUT_SECONDS"), 5.0
)
if RESEARCHER_HTTP_TIMEOUT_SECONDS <= 0:
    RESEARCHER_HTTP_TIMEOUT_SECONDS = 5.0

# Global researched knowledge cache (~/.swainiti/knowledge) and 24-hour refresh TTL
KNOWLEDGE_DIR: str = os.environ.get("SWAINITI_KNOWLEDGE_DIR", "").strip()
KNOWLEDGE_TTL_HOURS: float = _parse_float_env(os.environ.get("SWAINITI_KNOWLEDGE_TTL_HOURS"), 24.0)
if KNOWLEDGE_TTL_HOURS < 0:
    KNOWLEDGE_TTL_HOURS = 24.0

# Optional explicit model training knowledge cutoff override (YYYY-MM-DD or YYYY-MM)
MODEL_KNOWLEDGE_CUTOFF: str = os.environ.get("SWAINITI_MODEL_KNOWLEDGE_CUTOFF", "").strip()

# Isolated QA build & automated test execution settings
QA_TEST_TIMEOUT_SECONDS: float = _parse_float_env(
    os.environ.get("SWAINITI_QA_TEST_TIMEOUT_SECONDS"), 60.0
)
if QA_TEST_TIMEOUT_SECONDS <= 0:
    QA_TEST_TIMEOUT_SECONDS = 60.0

QA_MAX_ATTEMPTS: int = _parse_int_env(os.environ.get("SWAINITI_QA_MAX_ATTEMPTS"), 5)
if QA_MAX_ATTEMPTS <= 0:
    QA_MAX_ATTEMPTS = 5

QA_COMPLEX_MAX_ATTEMPTS: int = _parse_int_env(os.environ.get("SWAINITI_QA_COMPLEX_MAX_ATTEMPTS"), 7)
if QA_COMPLEX_MAX_ATTEMPTS <= 0:
    QA_COMPLEX_MAX_ATTEMPTS = 7

# Automatic bounded recovery on transient LLM timeouts / transport failures
AUTO_RESUME_MAX_RETRIES: int = max(
    0, _parse_int_env(os.environ.get("SWAINITI_AUTO_RESUME_MAX_RETRIES"), 2)
)
AUTO_RESUME_BACKOFF_SECONDS: float = max(
    0.0, _parse_float_env(os.environ.get("SWAINITI_AUTO_RESUME_BACKOFF_SECONDS"), 3.0)
)
AUTO_RESUME_TIMEOUT_STEP_SECONDS: float = max(
    0.0, _parse_float_env(os.environ.get("SWAINITI_AUTO_RESUME_TIMEOUT_STEP_SECONDS"), 60.0)
)

# Collaborative Coder <-> Reviewer rebuttal settings (max rounds per disputed finding)
REVIEW_REBUTTAL_MAX_ROUNDS: int = max(
    1, min(10, _parse_int_env(os.environ.get("SWAINITI_REVIEW_REBUTTAL_MAX_ROUNDS"), 5))
)


def validate_config(complexity, selected_agent=None):
    """Validate that the selected agent has the required configuration.

    Args:
        complexity: The evaluated task complexity level.
        selected_agent: The agent name that was selected for this task
                        (e.g. "GEMINI", "CLAUDE"). If None, falls back to
                        legacy behaviour of requiring Gemini for non-SIMPLE tasks.
    """
    local_agents = {"LOCAL", "GEMMA", "QWEN", "PHI"}
    if complexity == "SIMPLE" or (
        isinstance(selected_agent, str)
        and (selected_agent.upper() in local_agents or selected_agent.upper().startswith("LOCAL"))
    ):
        return  # Local Ollama model, no cloud API key needed

    if selected_agent == "CLAUDE":
        if not get_claude_api_key():
            raise ValueError(
                "CLAUDE_API_KEY is not set in environment variables. "
                "Claude is required for this task's complexity level."
            )
    elif selected_agent == "GEMINI":
        if not get_gemini_api_key():
            raise ValueError(
                "GEMINI_API_KEY is not set in environment variables. "
                "Gemini is required for this task's complexity level."
            )
    else:
        # Legacy fallback: require Gemini for any non-SIMPLE task
        if not get_gemini_api_key():
            raise ValueError(
                "GEMINI_API_KEY is not set in environment variables. "
                "Gemini is required for Medium, Complex, and Very Complex tasks."
            )


SANDBOX_READ_ONLY = False

from swainiti.progress import DEFAULT_PROGRESS_MODE, parse_progress_mode  # noqa: E402

PROGRESS_MODE: str = parse_progress_mode(
    os.environ.get("SWAINITI_PROGRESS_MODE"),
    default=DEFAULT_PROGRESS_MODE,
)
