"""OWASP Top 10 for LLM Applications (2026) security guardrails for Swainiti.

Covers:
- LLM01:2026 Prompt Injection (data boundaries, invisible-Unicode & indirect injection sanitizer)
- LLM02:2026 Sensitive Information Disclosure (secret-file deny list, outbound/log redaction)
- LLM03:2026 Excessive Agency (path/action containment helpers)
- LLM05:2026 Data & Model Poisoning (knowledge cache & workspace artifact integrity validation)
- LLM06:2026 Unbounded Consumption (configurable token & wall-clock task budgets)
- LLM07:2026 Misinformation (tautological/fake test detection)
- LLM08:2026 Hidden Context Exposure (system-prompt/guardrail leakage checks)
- LLM09:2026 Vector & Embedding Weaknesses (global public knowledge vs workspace isolation checks)
- LLM10:2026 Improper Output Handling (output path validation, OSC/ANSI terminal sanitization)
"""

from swainiti.security.guardrails import (
    ConsumptionBudget,
    TaskBudgetExceededError,
    detect_trivial_tests,
    detect_untrusted_workspace_swainiti_artifacts,
    load_consumption_budget_from_env,
    validate_knowledge_entry_data,
    validate_safe_output_path,
)
from swainiti.security.injection import (
    UNTRUSTED_DATA_POLICY,
    detect_hidden_context_leakage,
    sanitize_terminal_output,
    sanitize_untrusted_text,
    wrap_untrusted_data,
)
from swainiti.security.redaction import (
    is_sensitive_secret_path,
    redact_secrets,
    redact_structure,
)

__all__ = [
    "ConsumptionBudget",
    "TaskBudgetExceededError",
    "UNTRUSTED_DATA_POLICY",
    "detect_hidden_context_leakage",
    "detect_trivial_tests",
    "detect_untrusted_workspace_swainiti_artifacts",
    "is_sensitive_secret_path",
    "load_consumption_budget_from_env",
    "redact_secrets",
    "redact_structure",
    "sanitize_terminal_output",
    "sanitize_untrusted_text",
    "validate_knowledge_entry_data",
    "validate_safe_output_path",
    "wrap_untrusted_data",
]
