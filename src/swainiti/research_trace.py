"""Point-to-point Agent-to-Agent (A2A) research traceability and context formatting.

Captures structured records of direct consultations between pipeline agents
(SpecWriter, Planner, Coder, Reviewer, etc.) and ``ResearcherAgent``, persists
them under ``.swainiti/<task>/research_trace.json``, and formats concise context
blocks for injection into the caller's prompt.
"""

import json
import os
import re
import tempfile
import uuid
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_STOP_WORDS = frozenset(
    {
        "about",
        "after",
        "against",
        "always",
        "based",
        "before",
        "clean",
        "code",
        "current",
        "detected",
        "docs",
        "documentation",
        "ensure",
        "error",
        "errors",
        "follow",
        "from",
        "handling",
        "have",
        "idiomatic",
        "into",
        "latest",
        "layout",
        "local",
        "make",
        "official",
        "only",
        "other",
        "project",
        "recommend",
        "recommended",
        "repo",
        "repository",
        "should",
        "stable",
        "stack",
        "standard",
        "strict",
        "sure",
        "tech",
        "that",
        "their",
        "these",
        "this",
        "using",
        "verified",
        "version",
        "versions",
        "when",
        "with",
        "your",
    }
)


@dataclass(frozen=True)
class A2AResearchTrace:
    """Immutable traceability record for one point-to-point agent -> Researcher call."""

    trace_id: str
    timestamp: str
    caller_agent: str
    callee_agent: str
    stage: str
    model_backend: str
    query: str
    model: str = ""
    tech_stack: Dict[str, str] = field(default_factory=dict)
    sources: List[Dict[str, str]] = field(default_factory=list)
    feedback: str = ""
    duration_ms: int = 0
    fruitful: Optional[bool] = None
    impact_score: float = 0.0
    applied_recommendations: List[str] = field(default_factory=list)
    caller_output_artifacts: List[str] = field(default_factory=list)
    outcome_summary: str = ""

    @classmethod
    def create(
        cls,
        *,
        caller_agent: str,
        stage: str,
        model_backend: str,
        query: str,
        model: str = "",
        tech_stack: Optional[Dict[str, str]] = None,
        sources: Optional[List[Dict[str, str]]] = None,
        feedback: str = "",
        duration_ms: int = 0,
        callee_agent: str = "Researcher",
    ) -> "A2AResearchTrace":
        """Build a new trace entry with a generated UUID and UTC ISO-8601 timestamp."""
        return cls(
            trace_id=f"a2a-{uuid.uuid4().hex[:12]}",
            timestamp=datetime.now(timezone.utc).isoformat(),
            caller_agent=caller_agent,
            callee_agent=callee_agent,
            stage=stage,
            model_backend=model_backend,
            model=model,
            query=query,
            tech_stack=dict(tech_stack or {}),
            sources=list(sources or []),
            feedback=feedback,
            duration_ms=max(0, int(duration_ms)),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize trace to a JSON-compatible dictionary."""
        return asdict(self)


def _trace_file_path(repo_path: str, task_name: str) -> Optional[Path]:
    """Return the safe path to ``.swainiti/<task_name>/research_trace.json`` inside ``repo_path``."""
    clean_task = (task_name or "").strip()
    if not clean_task or "/" in clean_task or "\\" in clean_task or ".." in clean_task:
        return None
    repo_root = Path(os.path.realpath(os.path.abspath(repo_path)))
    target = (repo_root / ".swainiti" / clean_task / "research_trace.json").resolve()
    try:
        if os.path.commonpath([str(repo_root), str(target)]) != str(repo_root):
            return None
    except ValueError:
        return None
    return target


def load_research_traces(repo_path: str, task_name: str) -> List[Dict[str, Any]]:
    """Load persisted A2A research trace entries for a task."""
    target = _trace_file_path(repo_path, task_name)
    if target is None or not target.is_file():
        return []
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(raw, list):
        return []
    return [entry for entry in raw if isinstance(entry, dict)]


def _write_traces(target: Path, entries: List[Dict[str, Any]]) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(entries, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=".research-trace-",
        suffix=".tmp",
        dir=str(target.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


def record_research_trace(
    repo_path: str,
    task_name: Optional[str],
    trace: A2AResearchTrace,
) -> Optional[Path]:
    """Append an A2A research trace entry atomically under ``.swainiti/<task>/research_trace.json``."""
    if not task_name:
        return None
    target = _trace_file_path(repo_path, task_name)
    if target is None:
        return None

    existing = load_research_traces(repo_path, task_name)
    existing.append(trace.to_dict())
    return _write_traces(target, existing)


def _extract_research_signals(trace: A2AResearchTrace) -> List[str]:
    """Extract concrete version numbers, backticked APIs, and technical terms from a trace."""
    candidates: List[str] = []
    seen: set = set()

    def _add(token: str) -> None:
        cleaned = token.strip().strip(".,:;()[]\"'")
        if len(cleaned) < 2:
            return
        key = cleaned.lower()
        if key in _STOP_WORDS or key in seen:
            return
        seen.add(key)
        candidates.append(cleaned)

    # 1. Explicit latest versions returned from official registries
    for src in trace.sources:
        ver = str(src.get("version", "")).strip()
        if ver:
            _add(ver)

    # 2. Backticked identifiers / APIs / packages in researcher feedback
    for match in re.findall(r"`([^`\r\n]{2,60})`", trace.feedback or ""):
        _add(match)

    # 3. Concrete technical tokens (e.g. FastAPI, pathlib, pytest, Java 21, 3.4.2)
    for token in re.findall(
        r"\b[A-Za-z][A-Za-z0-9_.\-]{2,}\b|\b\d+\.\d+(?:\.\d+)?\b", trace.feedback or ""
    ):
        if len(token) >= 4 or any(ch.isdigit() for ch in token) or "_" in token or "." in token:
            _add(token)

    return candidates[:20]


def evaluate_research_fruitfulness(
    trace: A2AResearchTrace,
    caller_output: str,
    *,
    output_artifacts: Optional[List[str]] = None,
) -> A2AResearchTrace:
    """Evaluate whether ResearcherAgent's feedback meaningfully influenced the caller's output."""
    output_text = (caller_output or "").lower()
    artifacts = list(output_artifacts or [])
    signals = _extract_research_signals(trace)

    matched: List[str] = []
    for sig in signals:
        sig_l = sig.lower()
        if sig_l in output_text:
            matched.append(sig)

    total = len(signals)
    score = round(len(matched) / total, 2) if total > 0 else 0.0
    fruitful = len(matched) > 0
    artifact_label = ", ".join(artifacts) if artifacts else trace.stage

    if fruitful:
        preview = ", ".join(matched[:5])
        summary = (
            f"Fruitful: reflected {len(matched)}/{total} researcher signals "
            f"({preview}) in {artifact_label}."
        )
    else:
        summary = f"Not fruitful: 0/{total} researcher signals reflected in {artifact_label}."

    return replace(
        trace,
        fruitful=fruitful,
        impact_score=score,
        applied_recommendations=matched[:10],
        caller_output_artifacts=artifacts,
        outcome_summary=summary,
    )


def update_research_trace_outcome(
    repo_path: str,
    task_name: Optional[str],
    updated_trace: A2AResearchTrace,
) -> Optional[Path]:
    """Update the persisted trace matching ``updated_trace.trace_id`` with outcome metrics."""
    if not task_name:
        return None
    target = _trace_file_path(repo_path, task_name)
    if target is None:
        return None

    existing = load_research_traces(repo_path, task_name)
    replaced = False
    for idx, entry in enumerate(existing):
        if entry.get("trace_id") == updated_trace.trace_id:
            existing[idx] = updated_trace.to_dict()
            replaced = True
            break
    if not replaced:
        existing.append(updated_trace.to_dict())
    return _write_traces(target, existing)


def format_research_context(trace: A2AResearchTrace) -> str:
    """Format a compact, traceable researcher feedback block for prompt/context injection."""
    lines: List[str] = [
        f"## Researcher Agent Feedback [Trace: {trace.trace_id} | {trace.caller_agent} -> {trace.callee_agent} | stage={trace.stage}]",
    ]
    if trace.tech_stack:
        stack_items = ", ".join(f"{k}={v}" for k, v in trace.tech_stack.items())
        lines.append(f"Detected Tech Stack: {stack_items}")
    if trace.sources:
        lines.append("Authoritative Sources Consulted:")
        for src in trace.sources[:6]:
            title = src.get("title") or src.get("domain") or "Official Docs"
            url = src.get("url", "")
            version = src.get("version", "")
            ver_suffix = f" (latest: {version})" if version else ""
            lines.append(f"- {title}{ver_suffix}: {url}")
    if trace.feedback.strip():
        compact_feedback = trace.feedback.strip()
        if len(compact_feedback) > 600:
            compact_feedback = compact_feedback[:600].rstrip() + "..."
        lines.append("")
        lines.append(compact_feedback)
    return "\n".join(lines)
