"""Pydantic input/output schemas and resilient JSON/JSONL parsers for Swainiti agents.

Control, classification, planning, verification, QA triage, and review agents use
these Pydantic models with Google ADK's ``input_schema`` / ``output_schema`` and
provider-native structured-output constraints (Ollama ``format``, Gemini
``generationConfig.responseSchema``, and Claude ``output_config.format.json_schema``),
while full-file code/test generation stays in raw unescaped ``[FILE: path]`` blocks.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any, Dict, List, Literal, Optional, Type, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator

TModel = TypeVar("TModel", bound=BaseModel)

ComplexityLevel = Literal["SIMPLE", "MEDIUM", "COMPLEX", "VERY_COMPLEX"]
IntentType = Literal["CONTINUE", "NEW_TASK"]
QAFixTarget = Literal["CODER", "QA", "BOTH"]
CodeReviewFindingSeverity = Literal["CRITICAL", "MAJOR", "MINOR", "SUGGESTION"]
RefinementChangeScope = Literal["MINOR_ADJUSTMENT", "SPEC_UPDATE", "PLAN_PIVOT", "MAJOR_REWRITE"]
RefinementRestartStage = Literal["plan", "spec", "coder", "qa", "review"]
RefinementConfidence = Literal["HIGH", "MEDIUM", "LOW"]

_JSON_FENCE_RE = re.compile(r"```(?:json|jsonl)?\s*\n(.*?)\n```", re.IGNORECASE | re.DOTALL)


def _normalize_complexity_value(value: Any) -> str:
    raw = str(value or "").strip().upper().replace("-", "_").replace(" ", "_")
    if "VERY" in raw and "COMPLEX" in raw:
        return "VERY_COMPLEX"
    if "COMPLEX" in raw:
        return "COMPLEX"
    if "MEDIUM" in raw:
        return "MEDIUM"
    if "SIMPLE" in raw:
        return "SIMPLE"
    return raw


# ---------------------------------------------------------------------------
# 1. Task Complexity Classification
# ---------------------------------------------------------------------------


class TaskClassificationInput(BaseModel):
    """Structured input for task complexity classification."""

    model_config = ConfigDict(extra="ignore")

    task_description: str = Field(..., description="User's coding task prompt.")
    is_framework_hint: bool = Field(
        default=False,
        description="True if framework or build-tool keywords were detected.",
    )


class TaskClassificationOutput(BaseModel):
    """Structured output returned by TaskClassifier / ComplexityEvaluator."""

    model_config = ConfigDict(extra="ignore")

    complexity: ComplexityLevel = Field(
        ..., description="One of SIMPLE, MEDIUM, COMPLEX, VERY_COMPLEX."
    )
    reason: str = Field(default="", description="Concise one-sentence justification.")

    @field_validator("complexity", mode="before")
    @classmethod
    def _coerce_complexity(cls, value: Any) -> Any:
        return _normalize_complexity_value(value)


# ---------------------------------------------------------------------------
# 2. User Intent Classification
# ---------------------------------------------------------------------------


class IntentClassificationInput(BaseModel):
    """Structured input for high-level user intent detection."""

    model_config = ConfigDict(extra="ignore")

    prompt: str = Field(default="", description="Raw user prompt.")


class IntentClassificationOutput(BaseModel):
    """Structured output for high-level user intent detection."""

    model_config = ConfigDict(extra="ignore")

    intent: IntentType = Field(..., description="CONTINUE or NEW_TASK.")
    target: str = Field(default="", description="Optional target task identifier or phrase.")

    @field_validator("intent", mode="before")
    @classmethod
    def _coerce_intent(cls, value: Any) -> Any:
        raw = str(value or "").strip().upper()
        if raw in {"CONTINUE", "RESUME"}:
            return "CONTINUE"
        return "NEW_TASK"


# ---------------------------------------------------------------------------
# 3. Code Completion Verifier
# ---------------------------------------------------------------------------


class VerificationInput(BaseModel):
    """Structured input validated before running CodeCompletionVerifier."""

    model_config = ConfigDict(extra="ignore")

    task_description: str
    spec: str
    generated_files: Dict[str, str] = Field(default_factory=dict)
    build_summary: str = ""


class VerificationOutput(BaseModel):
    """Structured completion verdict from CodeCompletionVerifierAgent."""

    model_config = ConfigDict(extra="ignore")

    done: bool = Field(
        ..., description="True when all planned specification steps are implemented."
    )
    missing: List[str] = Field(
        default_factory=list,
        description="Concise list of missing or incomplete requirements when done is false.",
    )

    @field_validator("missing", mode="before")
    @classmethod
    def _coerce_missing(cls, value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [line.strip("- *").strip() for line in value.splitlines() if line.strip()]
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        return [str(value).strip()]


# ---------------------------------------------------------------------------
# 4. QA Failure Diagnosis
# ---------------------------------------------------------------------------


class QADiagnosisInput(BaseModel):
    """Structured input validated before QA failure triage."""

    model_config = ConfigDict(extra="ignore")

    task_description: str
    spec_excerpt: str = ""
    summary: str = ""
    command: str = ""
    exit_code: int = 1
    failure_output: str = ""
    relevant_files: Dict[str, str] = Field(default_factory=dict)
    research_context: str = ""
    prior_attempts: str = ""


class QADiagnosisOutput(BaseModel):
    """Structured failure diagnosis routing fixes to CODER, QA, or BOTH."""

    model_config = ConfigDict(extra="ignore")

    target: QAFixTarget = Field(..., description="Responsible owner: CODER, QA, or BOTH.")
    root_cause: str = Field(default="", description="Concise root cause of the failure.")
    fix_instructions: str = Field(default="", description="Specific actionable fix instructions.")

    @field_validator("target", mode="before")
    @classmethod
    def _coerce_target(cls, value: Any) -> Any:
        return str(value or "").strip().upper()

    @field_validator("fix_instructions", mode="before")
    @classmethod
    def _coerce_fix_instructions(cls, value: Any) -> str:
        if isinstance(value, list):
            return "\n".join(f"- {item}" for item in value if str(item).strip())
        return str(value or "").strip()


# ---------------------------------------------------------------------------
# 5. Spec Sub-Task DAG (JSON / JSONL)
# ---------------------------------------------------------------------------


class SubTaskSchema(BaseModel):
    """Single discrete sub-task node in a Spec DAG."""

    model_config = ConfigDict(extra="ignore")

    id: str = Field(..., description="Task identifier such as T1, T2, ...")
    title: str = Field(..., description="Short imperative title.")
    complexity: ComplexityLevel = Field(default="SIMPLE")
    depends_on: List[str] = Field(default_factory=list)
    files: List[str] = Field(default_factory=list)
    description: str = Field(default="")

    @field_validator("id", mode="before")
    @classmethod
    def _coerce_id(cls, value: Any) -> str:
        raw = str(value or "").strip().upper()
        if raw.isdigit():
            return f"T{raw}"
        return raw

    @field_validator("complexity", mode="before")
    @classmethod
    def _coerce_complexity(cls, value: Any) -> Any:
        norm = _normalize_complexity_value(value)
        return norm if norm in {"SIMPLE", "MEDIUM", "COMPLEX", "VERY_COMPLEX"} else "SIMPLE"

    @field_validator("depends_on", mode="before")
    @classmethod
    def _coerce_depends(cls, value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, str):
            raw = value.strip()
            if not raw or raw.lower() in {"none", "n/a", "-", "null", "[]"}:
                return []
            items = [p.strip() for p in re.split(r"[,;\s]+", raw) if p.strip()]
        elif isinstance(value, list):
            items = [str(x).strip() for x in value if str(x).strip()]
        else:
            return []
        cleaned: List[str] = []
        for item in items:
            low = item.lower()
            if low in {"none", "n/a", "-", "null"}:
                continue
            norm = f"T{item}" if item.isdigit() else item.upper()
            if norm not in cleaned:
                cleaned.append(norm)
        return cleaned

    @field_validator("files", mode="before")
    @classmethod
    def _coerce_files(cls, value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, str):
            items = [p.strip().strip("`'\"") for p in re.split(r"[,;]", value) if p.strip()]
        elif isinstance(value, list):
            items = [str(x).strip().strip("`'\"") for x in value if str(x).strip()]
        else:
            return []
        out: List[str] = []
        for item in items:
            norm = item.replace("\\", "/")
            if norm and norm.lower() not in {"none", "n/a", "-"} and norm not in out:
                out.append(norm)
        return out


class SpecDAGInput(BaseModel):
    """Structured input for sub-task DAG extraction or simplification."""

    model_config = ConfigDict(extra="ignore")

    task_description: str
    spec: str
    candidate_ids: List[str] = Field(default_factory=list)


class SpecDAGOutput(BaseModel):
    """Structured sub-task dependency DAG output."""

    model_config = ConfigDict(extra="ignore")

    tasks: List[SubTaskSchema] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 6. Reviewer Verdict & Findings
# ---------------------------------------------------------------------------


class ReviewFinding(BaseModel):
    """Single actionable finding reported by ReviewerAgent."""

    model_config = ConfigDict(extra="ignore")

    severity: CodeReviewFindingSeverity = Field(default="MAJOR")
    file: str = Field(default="")
    summary: str = Field(default="")
    suggestion: str = Field(default="")

    @field_validator("severity", mode="before")
    @classmethod
    def _coerce_severity(cls, value: Any) -> str:
        raw = str(value or "MAJOR").strip().upper()
        if raw in {"CRITICAL", "MAJOR", "MINOR", "SUGGESTION"}:
            return raw
        if raw in {"HIGH", "ERROR", "BLOCKER"}:
            return "CRITICAL"
        if raw in {"MEDIUM", "WARN", "WARNING"}:
            return "MAJOR"
        if raw in {"LOW", "INFO", "NIT"}:
            return "MINOR"
        return "MAJOR"


class ReviewInput(BaseModel):
    """Structured input validated before running ReviewerAgent."""

    model_config = ConfigDict(extra="ignore")

    task_description: str
    generated_files: Dict[str, str] = Field(default_factory=dict)
    plan_or_spec: str = ""
    history: List[str] = Field(default_factory=list)
    file_blocks: Dict[str, Any] = Field(default_factory=dict)
    qa_report: Optional[Dict[str, Any]] = None
    research_context: str = ""
    resolved_disputes: str = ""


class ReviewOutput(BaseModel):
    """Structured code-review verdict and findings."""

    model_config = ConfigDict(extra="ignore")

    approved: bool = Field(..., description="True if implementation is approved without revisions.")
    summary: str = Field(default="", description="Concise overall audit summary.")
    findings: List[ReviewFinding] = Field(
        default_factory=list,
        description="Structured list of issues to fix when approved is false.",
    )


RebuttalStance = Literal["CONCEDE", "MAINTAIN"]
ArbiterRuling = Literal["WITHDRAW_FINDING", "UPHOLD_FINDING", "INCONCLUSIVE"]


class ReviewRebuttal(BaseModel):
    """A Reviewer finding disputed by Coder with official docs and/or QA proof."""

    model_config = ConfigDict(extra="ignore")

    topic: str = Field(..., description="Short identifier or file path for the disputed finding.")
    file: str = Field(default="", description="Target file path referenced by the finding.")
    finding: str = Field(..., description="Summary of the Reviewer finding being disputed.")
    reason: str = Field(..., description="Technical explanation of why the finding is inaccurate.")
    evidence_urls: List[str] = Field(
        default_factory=list,
        description="Official documentation URLs supporting the rebuttal.",
    )
    qa_evidence: str = Field(
        default="",
        description="Passing compiler/build/QA test proof contradicting the finding.",
    )


class RebuttalRoundInput(BaseModel):
    """Structured input for a single collaborative Coder <-> Reviewer rebuttal turn."""

    model_config = ConfigDict(extra="ignore")

    topic: str
    finding: str
    round_number: int = 1
    max_rounds: int = 5
    transcript: List[Dict[str, Any]] = Field(default_factory=list)
    official_evidence: str = ""
    qa_evidence: str = ""


class RebuttalRoundResponse(BaseModel):
    """Structured response for a single Coder or Reviewer collaborative discussion turn."""

    model_config = ConfigDict(extra="ignore")

    stance: RebuttalStance = Field(
        ...,
        description="CONCEDE to accept the other agent's position, or MAINTAIN to continue.",
    )
    reasoning: str = Field(default="", description="Concise technical argument backed by evidence.")
    evidence_urls: List[str] = Field(
        default_factory=list,
        description="Authoritative URLs cited in this round.",
    )
    requires_code_change: bool = Field(
        default=False,
        description="True if the agent believes code changes are still needed.",
    )

    @field_validator("stance", mode="before")
    @classmethod
    def _coerce_stance(cls, value: Any) -> str:
        raw = str(value or "").strip().upper()
        if raw in ("CONCEDE", "WITHDRAW", "ACCEPT", "AGREE", "DROP"):
            return "CONCEDE"
        return "MAINTAIN"


class ResearcherArbiterInput(BaseModel):
    """Structured input for ResearcherAgent acting as tie-breaker on a review dispute."""

    model_config = ConfigDict(extra="ignore")

    topic: str
    finding: str
    coder_reason: str
    transcript: List[Dict[str, Any]] = Field(default_factory=list)
    official_evidence: str = ""
    qa_evidence: str = ""


class ResearcherArbiterVerdict(BaseModel):
    """Binding Researcher ruling after max collaborative rounds (or INCONCLUSIVE for HITL)."""

    model_config = ConfigDict(extra="ignore")

    conclusive: bool = Field(
        default=False,
        description="True only when official docs/registries conclusively settle the dispute.",
    )
    ruling: ArbiterRuling = Field(
        default="INCONCLUSIVE",
        description="WITHDRAW_FINDING, UPHOLD_FINDING, or INCONCLUSIVE.",
    )
    summary: str = Field(default="", description="Concise justification grounded in official docs.")
    evidence_urls: List[str] = Field(
        default_factory=list,
        description="Official documentation URLs supporting the ruling.",
    )
    recommended_action: str = Field(
        default="",
        description="Concrete instruction for Coder/Reviewer when conclusive.",
    )

    @field_validator("ruling", mode="before")
    @classmethod
    def _coerce_ruling(cls, value: Any) -> str:
        raw = str(value or "").strip().upper().replace(" ", "_")
        if "WITHDRAW" in raw or "CODER" in raw or "DISMISS" in raw:
            return "WITHDRAW_FINDING"
        if "UPHOLD" in raw or "REVIEWER" in raw or "FIX" in raw:
            return "UPHOLD_FINDING"
        return "INCONCLUSIVE"


# ---------------------------------------------------------------------------
# 7. Task Interrupt & Refinement Delta/Intent Analysis
# ---------------------------------------------------------------------------


class TaskRefinementInput(BaseModel):
    """Structured input for analyzing user edits or instructions on an interrupted task."""

    model_config = ConfigDict(extra="ignore")

    original_task: str
    current_stage: str = "started"
    plan_diff: str = ""
    spec_diff: str = ""
    user_instructions: str = ""
    staged_files: List[str] = Field(default_factory=list)
    completed_subtasks: List[str] = Field(default_factory=list)


class TaskRefinementOutput(BaseModel):
    """Structured delta & intent analysis guiding how to apply a user's task refinement."""

    model_config = ConfigDict(extra="ignore")

    change_summary: str = Field(
        default="",
        description="Concise summary of what changed between the prior plan/spec and user updates.",
    )
    inferred_intent: str = Field(
        default="",
        description="What the user is trying to achieve with these changes (the underlying intent).",
    )
    change_scope: RefinementChangeScope = Field(
        default="SPEC_UPDATE",
        description="Scope of impact: MINOR_ADJUSTMENT, SPEC_UPDATE, PLAN_PIVOT, or MAJOR_REWRITE.",
    )
    restart_from: RefinementRestartStage = Field(
        default="coder",
        description="Workflow stage to resume from: plan, spec, coder, qa, or review.",
    )
    affected_files: List[str] = Field(
        default_factory=list,
        description="Relative file paths impacted by the refinement.",
    )
    obsolete_files: List[str] = Field(
        default_factory=list,
        description="Previously staged relative file paths made obsolete by the updated plan/spec.",
    )
    updated_task_description: str = Field(
        default="",
        description="Updated task description incorporating the user's refined intent.",
    )
    plan_update_guidance: str = Field(
        default="",
        description="Specific guidance for updating plan.md if needed to stay consistent.",
    )
    spec_update_guidance: str = Field(
        default="",
        description="Specific guidance for updating spec.md if needed to stay consistent.",
    )
    coder_delta_instructions: str = Field(
        default="",
        description="Concrete delta instructions for the Coder to apply on top of existing WIP.",
    )
    needs_confirmation: bool = Field(
        default=False,
        description="True when intent is ambiguous, conflicting, or discards existing work.",
    )
    clarifying_questions: List[str] = Field(
        default_factory=list,
        description="Targeted questions to double-check with the user before applying changes.",
    )
    confidence: RefinementConfidence = Field(
        default="MEDIUM",
        description="Confidence in inferred intent: HIGH, MEDIUM, or LOW.",
    )

    @field_validator("change_scope", mode="before")
    @classmethod
    def _coerce_scope(cls, value: Any) -> str:
        raw = str(value or "SPEC_UPDATE").strip().upper().replace("-", "_").replace(" ", "_")
        if raw in {"MINOR_ADJUSTMENT", "SPEC_UPDATE", "PLAN_PIVOT", "MAJOR_REWRITE"}:
            return raw
        if "MINOR" in raw or "SMALL" in raw or "TWEAK" in raw:
            return "MINOR_ADJUSTMENT"
        if "REWRITE" in raw or "MAJOR" in raw or "RESET" in raw:
            return "MAJOR_REWRITE"
        if "PLAN" in raw or "PIVOT" in raw:
            return "PLAN_PIVOT"
        return "SPEC_UPDATE"

    @field_validator("restart_from", mode="before")
    @classmethod
    def _coerce_restart(cls, value: Any) -> str:
        raw = str(value or "coder").strip().lower()
        if raw in {"plan", "spec", "coder", "qa", "review"}:
            return raw
        if "plan" in raw:
            return "plan"
        if "spec" in raw:
            return "spec"
        if "qa" in raw or "test" in raw:
            return "qa"
        if "review" in raw:
            return "review"
        return "coder"

    @field_validator("confidence", mode="before")
    @classmethod
    def _coerce_confidence(cls, value: Any) -> str:
        raw = str(value or "MEDIUM").strip().upper()
        if raw in {"HIGH", "MEDIUM", "LOW"}:
            return raw
        return "MEDIUM"

    @field_validator("affected_files", "obsolete_files", "clarifying_questions", mode="before")
    @classmethod
    def _coerce_str_list(cls, value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [line.strip("- *").strip() for line in value.splitlines() if line.strip()]
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        return [str(value).strip()]


# ---------------------------------------------------------------------------
# 8. Brownfield Codebase Exploration & Change Localization (#104)
# ---------------------------------------------------------------------------


class CodebaseExploreTurnInput(BaseModel):
    """Structured input for a bounded read-only codebase exploration turn."""

    model_config = ConfigDict(extra="ignore")

    task_description: str
    directory_tree: str = ""
    tech_context_summary: str = ""
    search_hits: str = ""
    inspected_files: List[str] = Field(default_factory=list)
    turn: int = 1


class CodebaseExploreTurnOutput(BaseModel):
    """Structured exploration actions requested by CodebaseExplorerAgent."""

    model_config = ConfigDict(extra="ignore")

    search_terms: List[str] = Field(
        default_factory=list,
        description="Up to 6 symbol, class, route, or keyword queries to search across the repo.",
    )
    read_files: List[str] = Field(
        default_factory=list,
        description="Up to 6 relative repository file paths to read for deeper inspection.",
    )
    done: bool = Field(
        default=False,
        description="True when enough evidence has been gathered to localize the change.",
    )
    rationale: str = Field(default="", description="Brief reasoning for next inspection step.")

    @field_validator("search_terms", "read_files", mode="before")
    @classmethod
    def _coerce_explore_lists(cls, value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [line.strip("- *`'\" ").strip() for line in value.splitlines() if line.strip()]
        if isinstance(value, list):
            return [str(item).strip().strip("`'\"") for item in value if str(item).strip()]
        return [str(value).strip()]


class BrownfieldLocalizationOutput(BaseModel):
    """Structured brownfield change-localization result produced before planning."""

    model_config = ConfigDict(extra="ignore")

    understood_intent: str = Field(
        default="",
        description="Concise summary of what the user wants to change in this codebase.",
    )
    target_modules: List[str] = Field(
        default_factory=list,
        description="Module, package, or subproject directories where the change belongs.",
    )
    target_files: List[str] = Field(
        default_factory=list,
        description="Existing repository relative file paths to modify.",
    )
    new_files: List[str] = Field(
        default_factory=list,
        description="Proposed new relative file paths following existing repository conventions.",
    )
    reference_files: List[str] = Field(
        default_factory=list,
        description="Read-only existing caller, interface, or config files providing context.",
    )
    related_test_files: List[str] = Field(
        default_factory=list,
        description="Existing test files covering the target area that must be run or extended.",
    )
    conventions_observed: List[str] = Field(
        default_factory=list,
        description="Concrete code, architecture, DI, error-handling, or test conventions observed.",
    )
    ambiguous: bool = Field(
        default=False,
        description="True when requirements or target placement have genuine ambiguity needing user input.",
    )
    clarifying_questions: List[str] = Field(
        default_factory=list,
        description="Up to 3 concise, specific clarifying questions for the user when ambiguous is true.",
    )
    confidence: RefinementConfidence = Field(
        default="MEDIUM",
        description="Confidence in the localization: HIGH, MEDIUM, or LOW.",
    )

    @field_validator("confidence", mode="before")
    @classmethod
    def _coerce_loc_confidence(cls, value: Any) -> str:
        raw = str(value or "MEDIUM").strip().upper()
        return raw if raw in {"HIGH", "MEDIUM", "LOW"} else "MEDIUM"

    @field_validator(
        "target_modules",
        "target_files",
        "new_files",
        "reference_files",
        "related_test_files",
        "conventions_observed",
        "clarifying_questions",
        mode="before",
    )
    @classmethod
    def _coerce_loc_lists(cls, value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [line.strip("- *`'\" ").strip() for line in value.splitlines() if line.strip()]
        if isinstance(value, list):
            return [str(item).strip().strip("`'\"") for item in value if str(item).strip()]
        return [str(value).strip()]


# ---------------------------------------------------------------------------
# JSON Schema Normalization Helpers (Ollama / Gemini / Claude)
# ---------------------------------------------------------------------------


def _inline_json_schema_refs(node: Any, defs: Dict[str, Any]) -> Any:
    """Recursively inline local ``$ref`` entries from ``$defs`` / ``definitions``."""
    if isinstance(node, list):
        return [_inline_json_schema_refs(item, defs) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node and isinstance(node["$ref"], str):
        ref = node["$ref"]
        key = ref.rsplit("/", 1)[-1]
        if key in defs:
            resolved = copy.deepcopy(defs[key])
            # Preserve sibling description if any
            if "description" in node and "description" not in resolved:
                resolved["description"] = node["description"]
            return _inline_json_schema_refs(resolved, defs)
    cleaned: Dict[str, Any] = {}
    for k, v in node.items():
        if k in {"$defs", "definitions", "$schema"}:
            continue
        cleaned[k] = _inline_json_schema_refs(v, defs)
    return cleaned


def pydantic_to_json_schema(schema: Any) -> Optional[Dict[str, Any]]:
    """Convert a Pydantic ``BaseModel`` class or raw schema dict into a self-contained JSON Schema."""
    if schema is None:
        return None
    if isinstance(schema, dict):
        defs: Dict[str, Any] = {}
        if isinstance(schema.get("$defs"), dict):
            defs.update(schema["$defs"])
        if isinstance(schema.get("definitions"), dict):
            defs.update(schema["definitions"])
        inlined = _inline_json_schema_refs(copy.deepcopy(schema), defs)
        return inlined if isinstance(inlined, dict) else None
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        raw = schema.model_json_schema()
        defs = raw.get("$defs") or raw.get("definitions") or {}
        inlined = _inline_json_schema_refs(raw, defs)
        return inlined if isinstance(inlined, dict) else None
    return None


def to_ollama_format_schema(schema: Any) -> Any:
    """Return Ollama ``format`` payload (JSON Schema dict or literal ``'json'``)."""
    if schema == "json":
        return "json"
    return pydantic_to_json_schema(schema)


def _clean_gemini_schema(node: Any) -> Any:
    if isinstance(node, list):
        return [_clean_gemini_schema(item) for item in node]
    if not isinstance(node, dict):
        return node
    out: Dict[str, Any] = {}
    # Collapse simple anyOf [T, null] into nullable T
    if "anyOf" in node and isinstance(node["anyOf"], list):
        non_null = [
            x for x in node["anyOf"] if not (isinstance(x, dict) and x.get("type") == "null")
        ]
        if len(non_null) == 1:
            merged = dict(non_null[0])
            if "description" in node and "description" not in merged:
                merged["description"] = node["description"]
            return _clean_gemini_schema(merged)
    for k, v in node.items():
        if k in {"additionalProperties", "title", "default", "$schema", "$defs", "definitions"}:
            continue
        out[k] = _clean_gemini_schema(v)
    return out


def to_gemini_response_schema(schema: Any) -> Optional[Dict[str, Any]]:
    """Convert a Pydantic model or JSON Schema dict to Gemini ``generationConfig.responseSchema``."""
    base = pydantic_to_json_schema(schema)
    if not base:
        return None
    cleaned = _clean_gemini_schema(base)
    return cleaned if isinstance(cleaned, dict) else None


def _clean_claude_schema(node: Any) -> Any:
    if isinstance(node, list):
        return [_clean_claude_schema(item) for item in node]
    if not isinstance(node, dict):
        return node
    out: Dict[str, Any] = {}
    for k, v in node.items():
        if k in {"default", "$schema", "$defs", "definitions"}:
            continue
        out[k] = _clean_claude_schema(v)
    if out.get("type") == "object":
        out["additionalProperties"] = False
        props = out.get("properties")
        if isinstance(props, dict):
            out["required"] = list(props.keys())
    return out


def to_claude_json_schema(schema: Any) -> Optional[Dict[str, Any]]:
    """Convert a Pydantic model or JSON Schema dict to Claude ``output_config.format.json_schema``."""
    base = pydantic_to_json_schema(schema)
    if not base:
        return None
    cleaned = _clean_claude_schema(base)
    return cleaned if isinstance(cleaned, dict) else None


# ---------------------------------------------------------------------------
# Resilient JSON / JSONL Parsing Helpers
# ---------------------------------------------------------------------------


def _loads_relaxed(candidate: str) -> Any:
    try:
        return json.loads(candidate)
    except (json.JSONDecodeError, ValueError, TypeError):
        return json.loads(candidate, strict=False)


def _try_validate_model(data: Any, model_cls: Type[TModel]) -> Optional[TModel]:
    if not isinstance(data, dict):
        return None
    try:
        return model_cls.model_validate(data)
    except (ValueError, TypeError):
        return None


def parse_json_model(raw_text: str, model_cls: Type[TModel]) -> Optional[TModel]:
    """Parse a JSON object from raw/fenced model output and validate it with ``model_cls``."""
    if not raw_text or not str(raw_text).strip():
        return None
    text = str(raw_text).strip()
    candidates: List[str] = [text]
    for match in _JSON_FENCE_RE.finditer(text):
        fenced = match.group(1).strip()
        if fenced:
            candidates.append(fenced)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])

    for cand in candidates:
        try:
            data = _loads_relaxed(cand)
        except (json.JSONDecodeError, ValueError, TypeError):
            data = None
        validated = _try_validate_model(data, model_cls)
        if validated is not None:
            return validated
    return None


_JSON_LIST_KEYS = ("tasks", "items", "findings", "records")


def _try_loads_relaxed(candidate: str) -> Any:
    try:
        return _loads_relaxed(candidate)
    except (json.JSONDecodeError, ValueError, TypeError):
        return None


def _validate_model_items(items: List[Any], model_cls: Type[TModel]) -> List[TModel]:
    validated_items: List[TModel] = []
    for item in items:
        validated = _try_validate_model(item, model_cls)
        if validated is not None:
            validated_items.append(validated)
    return validated_items


def _parse_whole_json_records(block: str, model_cls: Type[TModel]) -> List[TModel]:
    """Parse a JSON array, container object (e.g. ``{"tasks": [...]}``), or single object."""
    whole = _try_loads_relaxed(block)
    if isinstance(whole, list):
        return _validate_model_items(whole, model_cls)
    if not isinstance(whole, dict):
        return []

    for list_key in _JSON_LIST_KEYS:
        val = whole.get(list_key)
        if isinstance(val, list):
            parsed = _validate_model_items(val, model_cls)
            if parsed:
                return parsed

    single = _try_validate_model(whole, model_cls)
    return [single] if single is not None else []


def _extract_json_object_line(line: str) -> Optional[str]:
    stripped = line.strip().rstrip(",")
    if not stripped:
        return None
    if stripped.startswith("{"):
        return stripped
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        return stripped[start : end + 1]
    return None


def _parse_jsonl_lines(block: str, model_cls: Type[TModel]) -> List[TModel]:
    """Recover valid JSON objects line-by-line, skipping prose, blanks, and malformed lines."""
    results: List[TModel] = []
    for line in block.splitlines():
        candidate = _extract_json_object_line(line)
        if candidate is None:
            continue
        validated = _try_validate_model(_try_loads_relaxed(candidate), model_cls)
        if validated is not None:
            results.append(validated)
    return results


def parse_jsonl_models(raw_text: str, model_cls: Type[TModel]) -> List[TModel]:
    """Parse newline-delimited JSON objects (JSONL) or JSON arrays with resilient line recovery."""
    if not raw_text or not str(raw_text).strip():
        return []
    text = str(raw_text).strip()

    blocks = [m.group(1).strip() for m in _JSON_FENCE_RE.finditer(text) if m.group(1).strip()]
    if not blocks:
        blocks = [text]

    for block in blocks:
        parsed = _parse_whole_json_records(block, model_cls) or _parse_jsonl_lines(block, model_cls)
        if parsed:
            return parsed
    return []
