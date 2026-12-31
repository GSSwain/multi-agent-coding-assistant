"""User-facing task progress tracking, mode parsing, and completion summary builder (#153)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

PROGRESS_MODE_SUMMARIZED = "summarized"
PROGRESS_MODE_VERBOSE = "verbose"
VALID_PROGRESS_MODES: Tuple[str, ...] = (PROGRESS_MODE_SUMMARIZED, PROGRESS_MODE_VERBOSE)
DEFAULT_PROGRESS_MODE = PROGRESS_MODE_VERBOSE

_SUMMARIZED_ALIASES = frozenset({"summarized", "summary", "brief", "concise", "compact"})
_VERBOSE_ALIASES = frozenset({"verbose", "full", "detailed", "debug"})

WORKFLOW_PROGRESS_STAGES: Tuple[Tuple[str, str], ...] = (
    ("intake", "Intake & Routing"),
    ("clarify", "Clarification & Discovery"),
    ("plan", "Planning & Specification"),
    ("code", "Coding & Verification"),
    ("qa", "QA Build & Test Gate"),
    ("review", "Code Review & Promotion"),
)

_STAGE_LABELS: Dict[str, str] = dict(WORKFLOW_PROGRESS_STAGES)
_STAGE_INDEX: Dict[str, int] = {key: idx for idx, (key, _) in enumerate(WORKFLOW_PROGRESS_STAGES)}

VALID_STAGE_STATUSES = frozenset(
    {"pending", "in_progress", "completed", "skipped", "blocked", "failed"}
)


def parse_progress_mode(
    raw: Optional[str],
    *,
    default: str = DEFAULT_PROGRESS_MODE,
    strict: bool = False,
) -> str:
    """Normalize a progress reporting mode string to ``'summarized'`` or ``'verbose'``."""
    if raw is None or not str(raw).strip():
        return default
    cleaned = str(raw).strip().lower()
    if cleaned in _SUMMARIZED_ALIASES:
        return PROGRESS_MODE_SUMMARIZED
    if cleaned in _VERBOSE_ALIASES:
        return PROGRESS_MODE_VERBOSE
    if strict:
        raise ValueError(f"Invalid progress mode {raw!r}. Choose 'summarized' or 'verbose'.")
    return default


@dataclass
class TaskProgressTracker:
    """Tracks workflow stage progress, observable decision rationale, and key events."""

    stage_status: Dict[str, str] = field(
        default_factory=lambda: {key: "pending" for key, _ in WORKFLOW_PROGRESS_STAGES}
    )
    stage_summaries: Dict[str, str] = field(default_factory=dict)
    decisions: List[Dict[str, Any]] = field(default_factory=list)
    events: List[Dict[str, Any]] = field(default_factory=list)
    _last_emitted: Optional[Tuple[str, str, str]] = field(default=None, init=False, repr=False)

    def stage_label(self, stage_key: str) -> str:
        return _STAGE_LABELS.get(stage_key, stage_key.replace("_", " ").title())

    def stage_step(self, stage_key: str) -> Tuple[Optional[int], int]:
        total = len(WORKFLOW_PROGRESS_STAGES)
        idx = _STAGE_INDEX.get(stage_key)
        return (idx + 1 if idx is not None else None), total

    def mark_stage(self, stage_key: str, status: str, summary: str = "") -> bool:
        """Update a stage status and summary.

        Returns ``False`` when the exact same ``(stage_key, status, summary)`` was
        already emitted consecutively (avoiding duplicative progress noise).
        Refuses to overwrite a ``failed`` or ``blocked`` stage with ``completed``
        unless explicitly restarted via ``in_progress``.
        """
        norm_status = str(status or "pending").strip().lower()
        if norm_status not in VALID_STAGE_STATUSES:
            norm_status = "pending"
        clean_summary = " ".join(str(summary or "").split())

        if stage_key not in self.stage_status:
            self.stage_status[stage_key] = "pending"

        prev_status = self.stage_status[stage_key]
        if prev_status in ("failed", "blocked") and norm_status == "completed":
            return False

        signature = (stage_key, norm_status, clean_summary)
        if signature == self._last_emitted:
            return False

        self.stage_status[stage_key] = norm_status
        if clean_summary:
            self.stage_summaries[stage_key] = clean_summary
        self._last_emitted = signature
        return True

    def record_decision(
        self,
        title: str,
        decision: str,
        rationale: str,
        *,
        constraints: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Record a concise observable decision rationale (never private chain-of-thought)."""
        entry: Dict[str, Any] = {
            "title": str(title).strip(),
            "decision": str(decision).strip(),
            "rationale": " ".join(str(rationale).split()),
            "constraints": [str(c).strip() for c in (constraints or []) if str(c).strip()],
        }
        self.decisions.append(entry)
        return entry

    def record_event(
        self,
        kind: str,
        title: str,
        detail: str,
        *,
        impact: Optional[str] = None,
        attempt: Optional[int] = None,
        max_attempts: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Record a blocker, retry, or material plan-change event."""
        norm_kind = str(kind or "info").strip().lower()
        entry: Dict[str, Any] = {
            "kind": norm_kind,
            "title": str(title).strip(),
            "detail": " ".join(str(detail).split()),
            "impact": " ".join(str(impact).split()) if impact else "",
            "attempt": attempt,
            "max_attempts": max_attempts,
        }
        self.events.append(entry)
        return entry

    def completed_stage_labels(self) -> List[str]:
        return [
            label
            for key, label in WORKFLOW_PROGRESS_STAGES
            if self.stage_status.get(key) == "completed"
        ]

    def skipped_stage_labels(self) -> List[str]:
        return [
            label
            for key, label in WORKFLOW_PROGRESS_STAGES
            if self.stage_status.get(key) == "skipped"
        ]

    def next_stage_labels(self, current_stage_key: str) -> List[str]:
        curr_idx = _STAGE_INDEX.get(current_stage_key, -1)
        result: List[str] = []
        for idx, (key, label) in enumerate(WORKFLOW_PROGRESS_STAGES):
            if idx <= curr_idx:
                continue
            if self.stage_status.get(key) in ("pending", "in_progress"):
                result.append(label)
        return result

    def blocked_or_failed_items(self) -> List[str]:
        items: List[str] = []
        for key, label in WORKFLOW_PROGRESS_STAGES:
            st = self.stage_status.get(key)
            if st in ("blocked", "failed"):
                detail = self.stage_summaries.get(key) or st
                items.append(f"{label} ({st}: {detail})")
        return items

    def build_completion_summary(
        self,
        *,
        final_status: str,
        artifacts: Optional[Dict[str, str]] = None,
        files: Optional[List[str]] = None,
        execution_stats: Optional[Dict[str, Any]] = None,
        is_dry_run: bool = False,
        failure_reason: str = "",
    ) -> Dict[str, Any]:
        """Build a structured completion summary separating completed, skipped, and blocked work."""
        completed: List[str] = []
        skipped: List[str] = []
        blocked_or_failed: List[str] = []

        for key, label in WORKFLOW_PROGRESS_STAGES:
            st = self.stage_status.get(key, "pending")
            summary_txt = self.stage_summaries.get(key, "")
            entry = f"{label}: {summary_txt}" if summary_txt else label
            if st == "completed":
                completed.append(entry)
            elif st == "skipped":
                skipped.append(entry)
            elif st in ("blocked", "failed"):
                blocked_or_failed.append(entry)

        if failure_reason and not blocked_or_failed:
            blocked_or_failed.append(failure_reason)

        totals: Dict[str, Any] = {}
        if isinstance(execution_stats, dict) and execution_stats:
            totals = {
                "wall_duration_seconds": float(
                    execution_stats.get("total_wall_duration_seconds")
                    or execution_stats.get("total_model_duration_seconds")
                    or 0.0
                ),
                "total_model_calls": int(execution_stats.get("total_model_calls") or 0),
                "total_tokens": int(execution_stats.get("total_tokens") or 0),
            }

        return {
            "final_status": final_status,
            "is_dry_run": is_dry_run,
            "failure_reason": failure_reason,
            "completed": completed,
            "skipped": skipped,
            "blocked_or_failed": blocked_or_failed,
            "files": list(files or []),
            "artifacts": {k: v for k, v in (artifacts or {}).items() if v},
            "decisions": list(self.decisions),
            "events": list(self.events),
            "totals": totals,
        }
