"""Adaptive per-call Ollama thinking policy based on agent role, phase, and complexity."""

from __future__ import annotations

import os
from typing import Any, Optional, Union

ThinkingLevel = Union[bool, str]

DEFAULT_TIMEOUT_NO_THINK: float = 180.0
DEFAULT_TIMEOUT_THINK_LOW: float = 300.0
DEFAULT_TIMEOUT_THINK_MEDIUM: float = 600.0
DEFAULT_TIMEOUT_THINK_HIGH: float = 1200.0

_LEVEL_TIMEOUT_ENV = {
    "false": ("OLLAMA_TIMEOUT_NO_THINK", DEFAULT_TIMEOUT_NO_THINK),
    "low": ("OLLAMA_TIMEOUT_THINK_LOW", DEFAULT_TIMEOUT_THINK_LOW),
    "medium": ("OLLAMA_TIMEOUT_THINK_MEDIUM", DEFAULT_TIMEOUT_THINK_MEDIUM),
    "true": ("OLLAMA_TIMEOUT_THINK_MEDIUM", DEFAULT_TIMEOUT_THINK_MEDIUM),
    "high": ("OLLAMA_TIMEOUT_THINK_HIGH", DEFAULT_TIMEOUT_THINK_HIGH),
}

_TRUE_TOKENS = frozenset({"1", "true", "yes", "on"})
_FALSE_TOKENS = frozenset({"0", "false", "no", "off"})
_LEVEL_TOKENS = frozenset({"low", "medium", "high"})
_THINKING_LADDER: tuple[ThinkingLevel, ...] = (False, "low", "medium", "high")


def escalate_thinking_level(level: ThinkingLevel, *, attempt: int = 1) -> ThinkingLevel:
    """Adapt ``level`` across retry attempts by exploring both up (+1) and down (-1).

    On retries (``attempt >= 2``), expands outward from the starting rung in
    ``(0, +1, -1, +2, -2, +3, -3)`` order so failures caused by under-thinking
    try deeper reasoning first while failures caused by over-thinking/ramblings
    automatically try a lighter level on the next attempt.
    """
    if attempt <= 1:
        return level
    normalized: ThinkingLevel = "medium" if level is True else level
    try:
        idx = _THINKING_LADDER.index(normalized)
    except ValueError:
        return "high"

    ladder_len = len(_THINKING_LADDER)
    order: list[int] = [idx]
    for delta in range(1, ladder_len):
        if idx + delta < ladder_len:
            order.append(idx + delta)
        if idx - delta >= 0:
            order.append(idx - delta)

    pick = min(attempt - 1, len(order) - 1)
    return _THINKING_LADDER[order[pick]]


_NO_THINK_AGENTS = frozenset(
    {
        "complexityevaluator",
        "taskclassifier",
        "intentclassifier",
        "clarifier",
        "researcher",
        "codecompletionverifier",
    }
)
_MEDIUM_THINK_AGENTS = frozenset(
    {
        "planner",
        "spec",
        "specwriter",
        "specagent",
        "reviewer",
    }
)
_CODER_AGENTS = frozenset(
    {
        "coder",
        "simplecoder",
        "speccoder",
    }
)


def parse_thinking_level(raw: Any) -> Optional[ThinkingLevel]:
    """Parse an explicit thinking value (bool or ``low``/``medium``/``high``/``true``/``false``)."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower()
    if not text:
        return None
    if text in _FALSE_TOKENS:
        return False
    if text in _TRUE_TOKENS:
        return True
    if text in _LEVEL_TOKENS:
        return text
    return None


def format_cli_think_flag(level: ThinkingLevel) -> str:
    """Format a resolved ThinkingLevel for Ollama CLI ``--think=<value>``."""
    if isinstance(level, bool):
        return "true" if level else "false"
    return str(level).strip().lower()


def _parse_positive_float(raw: Optional[str]) -> Optional[float]:
    if raw is None or not str(raw).strip():
        return None
    try:
        val = float(str(raw).strip())
        return val if val > 0 else None
    except ValueError:
        return None


def resolve_thinking_timeout(
    think_level: Optional[ThinkingLevel],
    *,
    explicit_global_timeout: Optional[float] = None,
) -> float:
    """Resolve the per-call Ollama HTTP/CLI timeout (seconds) for ``think_level``.

    Defaults scale with reasoning depth (tuned for local 12B–31B models):
    - ``False`` (no thinking): ``180s`` (3 min, ``OLLAMA_TIMEOUT_NO_THINK``)
    - ``"low"``: ``300s`` (5 min, ``OLLAMA_TIMEOUT_THINK_LOW``)
    - ``"medium"`` / ``True`` / ``None``: ``600s`` (10 min, ``OLLAMA_TIMEOUT_THINK_MEDIUM``)
    - ``"high"``: ``1200s`` (20 min, ``OLLAMA_TIMEOUT_THINK_HIGH``)

    When ``explicit_global_timeout`` (from ``OLLAMA_TIMEOUT_SECONDS``) is set, it
    acts as an upper bound unless a more specific per-level env override is provided.
    """
    key = "medium" if think_level is None else format_cli_think_flag(think_level)
    env_var, default_timeout = _LEVEL_TIMEOUT_ENV.get(
        key, ("OLLAMA_TIMEOUT_THINK_MEDIUM", DEFAULT_TIMEOUT_THINK_MEDIUM)
    )
    level_override = _parse_positive_float(os.environ.get(env_var))
    if level_override is not None:
        return level_override

    if explicit_global_timeout is not None and explicit_global_timeout > 0:
        if key in ("false", "low"):
            return min(float(explicit_global_timeout), default_timeout)
        return float(explicit_global_timeout)

    return default_timeout


_PHASE_THINK_OVERRIDES: dict[str, ThinkingLevel] = {
    "classify": False,
    "intent": False,
    "clarify": False,
    "qa_test_plan": False,
    "qa_test_gen": False,
    "qa_test_fix": "medium",
    "qa_diagnose": "high",
    "fix": "high",
    "qa_fix": "high",
    "review_revision": "high",
}


def _select_base_thinking_level(role: str, phase_norm: str, comp_norm: str) -> ThinkingLevel:
    """Resolve the attempt-1 baseline thinking level from normalized role, phase, and complexity."""
    if phase_norm in _PHASE_THINK_OVERRIDES:
        return _PHASE_THINK_OVERRIDES[phase_norm]
    if role in _NO_THINK_AGENTS:
        return False
    if role in _MEDIUM_THINK_AGENTS:
        return "medium"
    if role in _CODER_AGENTS or "coder" in role:
        if comp_norm in {"COMPLEX", "VERY_COMPLEX"}:
            return "high"
        # SIMPLE and MEDIUM spec sub-tasks follow explicit interface contracts
        # already reasoned through by Planner & SpecWriter (think="medium").
        if comp_norm in {"SIMPLE", "MEDIUM"}:
            return False
        return False if role == "simplecoder" else "medium"
    return False


def resolve_thinking_level(
    agent_name: str,
    *,
    complexity: Optional[str] = None,
    phase: Optional[str] = None,
    attempt: int = 1,
    explicit_override: Optional[ThinkingLevel] = None,
    global_override: Optional[ThinkingLevel] = None,
    adaptive_enabled: bool = True,
) -> Optional[ThinkingLevel]:
    """Resolve the per-call Ollama ``think`` value for an agent invocation.

    Precedence:
    1. ``global_override`` (``OLLAMA_THINK`` env var when explicitly configured)
    2. ``explicit_override`` (caller-supplied ``think=...``)
    3. Adaptive role x phase x complexity policy (when ``adaptive_enabled`` is True),
       escalating up the thinking ladder (``False -> low -> medium -> high``) on
       retry attempts (``attempt >= 2``) when earlier attempts failed.

    Note: Gemma 4 maps ``low``/``medium``/``high`` identically to thinking ON in
    Ollama, while ``False`` cleanly disables thinking. Mechanical/single-file
    roles therefore use ``False`` for fast execution, reserving thinking ON
    (``medium`` / ``high``) for architecture, stateful coding, failure diagnosis,
    fixes, retries, and code review.
    """
    parsed_global = parse_thinking_level(global_override)
    if parsed_global is not None:
        return parsed_global

    parsed_explicit = parse_thinking_level(explicit_override)
    if parsed_explicit is not None:
        return parsed_explicit

    if not adaptive_enabled:
        return None

    role = (agent_name or "").strip().lower()
    phase_norm = (phase or "").strip().lower()
    comp_norm = (complexity or "").strip().upper().replace("-", "_").replace(" ", "_")
    base_level = _select_base_thinking_level(role, phase_norm, comp_norm)
    return escalate_thinking_level(base_level, attempt=max(1, int(attempt)))
