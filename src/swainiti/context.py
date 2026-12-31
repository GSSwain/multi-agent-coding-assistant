import contextlib
import contextvars
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Tuple

from swainiti.todo import get_all_todo_statuses

_ACTIVE_TASK_CONTEXT: contextvars.ContextVar[Optional["TaskContext"]] = contextvars.ContextVar(
    "swainiti_active_task_context", default=None
)
_ACTIVE_WORKFLOW_STAGE: contextvars.ContextVar[str] = contextvars.ContextVar(
    "swainiti_active_workflow_stage", default=""
)

WORKFLOW_STAGE_ORDER: tuple[str, ...] = (
    "stage_0_intake",
    "stage_1_planning",
    "stage_2_coding_qa",
    "stage_3_review",
)

WORKFLOW_STAGE_LABELS: Dict[str, str] = {
    "stage_0_intake": "Stage 0: Intake & Routing",
    "stage_1_planning": "Stage 1: Planning & Specification",
    "stage_2_coding_qa": "Stage 2: Coding, Verification & QA",
    "stage_3_review": "Stage 3: Review & Promotion",
}


def get_active_task_context() -> Optional["TaskContext"]:
    """Return the currently bound ``TaskContext`` for automatic call traceability."""
    return _ACTIVE_TASK_CONTEXT.get()


def get_active_workflow_stage() -> str:
    """Return the currently bound canonical workflow stage key, if any."""
    return _ACTIVE_WORKFLOW_STAGE.get()


@contextlib.contextmanager
def bind_task_context(task_context: Optional["TaskContext"]) -> Iterator[Optional["TaskContext"]]:
    """Bind ``task_context`` into the active contextvar scope for model call recording."""
    token = _ACTIVE_TASK_CONTEXT.set(task_context)
    try:
        yield task_context
    finally:
        _ACTIVE_TASK_CONTEXT.reset(token)


@contextlib.contextmanager
def bind_workflow_stage(stage_key: str) -> Iterator[str]:
    """Bind a canonical workflow stage key (e.g., ``stage_1_planning``) for automatic call attribution."""
    token = _ACTIVE_WORKFLOW_STAGE.set(stage_key)
    try:
        yield stage_key
    finally:
        _ACTIVE_WORKFLOW_STAGE.reset(token)


def infer_workflow_stage(agent: str, phase: str = "") -> str:
    """Infer canonical workflow stage key when not explicitly bound."""
    ag = (agent or "").strip().lower()
    ph = (phase or "").strip().lower()
    if ag in ("complexityevaluator", "taskclassifier", "intentclassifier") or ph == "classify":
        return "stage_0_intake"
    if ag in ("clarifier", "techdiscovery", "planner", "specwriter", "spec") or ph in (
        "bootstrap",
        "plan",
        "spec",
        "qa_test_plan",
    ):
        return "stage_1_planning"
    if ag in ("reviewer",) or ph == "review":
        return "stage_3_review"
    if ag in (
        "speccoder",
        "simplecoder",
        "coder",
        "codecompletionverifier",
        "qaengineer",
    ) or ph in (
        "code",
        "coding",
        "fix",
        "qa_test_gen",
        "qa_test_fix",
        "qa_diagnose",
    ):
        return "stage_2_coding_qa"
    return "stage_1_planning"


@dataclass
class AttemptTracker:
    """Mutable handle yielded by ``TaskContext.track_attempt`` to record outcome & tool timing."""

    stage_key: str
    attempt: int
    status: str = "completed"
    tool_duration_seconds: Optional[float] = None
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskContext:
    """Structured context object encapsulating task state, repository boundaries,
    technology/framework selections, model training-cutoff coverage, version
    examples, planning metadata, per-agent todo status, and completion updates.
    """

    task: str
    task_name: str
    repo_path: str
    allowed_directory: str = "."
    complexity: str = "SIMPLE"
    plan: Optional[str] = None
    spec: Optional[str] = None
    todo_status: Dict[str, Any] = field(default_factory=dict)
    agent_updates: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    bootstrap_config: Dict[str, str] = field(default_factory=dict)
    tech_context: Dict[str, Any] = field(default_factory=dict)
    brownfield_localization: Dict[str, Any] = field(default_factory=dict)
    clarified_requirements: Dict[str, Any] = field(default_factory=dict)
    model_coverage: Dict[str, Any] = field(default_factory=dict)
    version_examples: Dict[str, str] = field(default_factory=dict)
    subtask_executions: List[Dict[str, Any]] = field(default_factory=list)
    qa_report: Dict[str, Any] = field(default_factory=dict)
    model_calls: List[Dict[str, Any]] = field(default_factory=list)
    agent_runs: Dict[str, int] = field(default_factory=dict)
    attempt_history: List[Dict[str, Any]] = field(default_factory=list)
    stage_timings: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    execution_stats: Dict[str, Any] = field(default_factory=dict)
    auto_recoveries: List[Dict[str, Any]] = field(default_factory=list)
    review_disputes: List[Dict[str, Any]] = field(default_factory=list)
    history_summary: str = ""
    updated_at: str = field(
        default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    )
    _active_attempt_stack: List[Dict[str, Any]] = field(
        default_factory=list, init=False, repr=False
    )

    @property
    def abs_allowed_directory(self) -> str:
        """Returns the absolute path of the allowed directory."""
        if os.path.isabs(self.allowed_directory):
            return os.path.abspath(self.allowed_directory)
        return os.path.abspath(os.path.join(self.repo_path, self.allowed_directory))

    @staticmethod
    def _prepare_path(file_path: str) -> Optional[str]:
        stripped = file_path.strip()
        if stripped.startswith(("\\\\", "//")):
            return None
        if len(stripped) >= 2 and stripped[0].isalpha() and stripped[1] == ":":
            if os.name != "nt":
                return None
            return stripped
        return stripped.replace("\\", "/")

    def is_path_under_allowed_directory(self, file_path: str) -> bool:
        """Validates that a resolved path resides strictly inside the allowed directory for reading."""
        prepared = self._prepare_path(file_path)
        if prepared is None:
            return False
        abs_path = os.path.abspath(os.path.join(self.repo_path, prepared))
        try:
            allowed_dir = self.abs_allowed_directory
            common = os.path.commonpath([allowed_dir, abs_path])
            return common == allowed_dir
        except Exception:
            return False

    def is_path_in_workspace(self, file_path: str) -> bool:
        """Validates that a resolved path resides strictly inside the workspace repository root."""
        prepared = self._prepare_path(file_path)
        if prepared is None:
            return False
        abs_path = os.path.abspath(os.path.join(self.repo_path, prepared))
        try:
            repo_root = os.path.abspath(self.repo_path)
            common = os.path.commonpath([repo_root, abs_path])
            return common == repo_root
        except Exception:
            return False

    def update_agent(
        self,
        agent: str,
        completed: bool,
        summary: str = "",
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record an update from an agent indicating completion and execution details."""
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.agent_updates[agent] = {
            "agent": agent,
            "completed": completed,
            "summary": summary,
            "timestamp": now,
            "details": details or {},
        }
        self.updated_at = now

    def record_agent_run(self, agent: str, count: int = 1) -> None:
        """Increment how many times ``agent`` was invoked (even if it made 0 LLM calls)."""
        agent_name = str(agent or "").strip()
        if not agent_name or count <= 0:
            return
        self.agent_runs[agent_name] = int(self.agent_runs.get(agent_name) or 0) + int(count)
        self.updated_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self._refresh_execution_stats()

    def record_model_call(
        self,
        *,
        agent: str,
        model: str,
        provider: str,
        duration_seconds: float,
        model_backend: Optional[str] = None,
        thinking_level: Any = None,
        temperature: Optional[float] = None,
        complexity: Optional[str] = None,
        phase: Optional[str] = None,
        input_tokens_est: Optional[int] = None,
        input_tokens: Optional[int] = None,
        output_tokens: Optional[int] = None,
        thinking_tokens: Optional[int] = None,
        total_tokens: Optional[int] = None,
        usage_source: str = "estimated",
        internal_retries: Optional[List[Dict[str, Any]]] = None,
        stage: Optional[str] = None,
        context_budget_tokens: Optional[int] = None,
        trimmed: bool = False,
        status: str = "ok",
        error: str = "",
    ) -> Dict[str, Any]:
        """Record a model invocation for task.json traceability and update summary stats."""
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        prior_same_agent = sum(
            1
            for entry in self.model_calls
            if isinstance(entry, dict) and entry.get("agent") == agent
        )
        eff_in = (
            max(0, int(input_tokens))
            if input_tokens is not None
            else (max(0, int(input_tokens_est)) if input_tokens_est is not None else 0)
        )
        eff_out = max(0, int(output_tokens)) if output_tokens is not None else 0
        eff_think = max(0, int(thinking_tokens)) if thinking_tokens is not None else 0
        eff_total = (
            max(0, int(total_tokens))
            if total_tokens is not None and int(total_tokens) > 0
            else eff_in + eff_out + eff_think
        )
        eff_source = usage_source if usage_source in ("provider", "estimated") else "estimated"
        eff_stage = stage or get_active_workflow_stage() or infer_workflow_stage(agent, phase or "")
        eff_backend = (model_backend or "").strip()
        if not eff_backend:
            prov_l = (provider or "").lower()
            is_local_prov = "localgemma" in prov_l or "localllm" in prov_l or "ollama" in prov_l
            eff_backend = "local" if is_local_prov else "cloud"
        record: Dict[str, Any] = {
            "call_index": len(self.model_calls) + 1,
            "agent": agent,
            "agent_attempt": prior_same_agent + 1,
            "stage": eff_stage,
            "phase": phase or "",
            "complexity": complexity or "",
            "provider": provider,
            "model_backend": eff_backend,
            "model": model,
            "thinking_level": thinking_level,
            "temperature": temperature,
            "duration_seconds": round(float(duration_seconds), 3),
            "input_tokens_est": input_tokens_est if input_tokens_est is not None else eff_in,
            "input_tokens": eff_in,
            "output_tokens": eff_out,
            "thinking_tokens": eff_think,
            "total_tokens": eff_total,
            "usage_source": eff_source,
            "context_budget_tokens": context_budget_tokens,
            "trimmed": bool(trimmed),
            "status": status,
            "error": error[:300] if error else "",
            "timestamp": now,
        }
        if internal_retries:
            record["internal_retries"] = list(internal_retries)
        self.model_calls.append(record)
        self._refresh_execution_stats()
        self.updated_at = now
        return record

    def record_attempt(self, stage_key: str, attempt: int) -> None:
        """Record the attempt count for a looping workflow stage (e.g., qa_gate, review)."""
        attempts = dict(self.execution_stats.get("attempts") or {})
        attempts[stage_key] = max(int(attempts.get(stage_key, 0)), int(attempt))
        self.execution_stats["attempts"] = attempts
        self.updated_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    def record_attempt_timing(
        self,
        *,
        stage_key: str,
        attempt: int,
        started_at: str,
        ended_at: str,
        duration_seconds: float,
        model_duration_seconds: float = 0.0,
        tool_duration_seconds: Optional[float] = None,
        model_calls: int = 0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        thinking_tokens: int = 0,
        total_tokens: int = 0,
        status: str = "completed",
        workflow_stage: Optional[str] = None,
        agents: Optional[List[str]] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Record structured per-attempt duration, token spend, and outcome."""
        wf_stage = (
            workflow_stage
            or get_active_workflow_stage()
            or (
                "stage_3_review"
                if stage_key in ("review", "coder_revision")
                else "stage_2_coding_qa"
            )
        )
        eff_tool_dur = (
            max(0.0, float(tool_duration_seconds))
            if tool_duration_seconds is not None
            else max(0.0, float(duration_seconds) - float(model_duration_seconds))
        )
        entry: Dict[str, Any] = {
            "stage": stage_key,
            "workflow_stage": wf_stage,
            "attempt": int(attempt),
            "agents": list(agents or []),
            "started_at": started_at,
            "ended_at": ended_at,
            "duration_seconds": round(float(duration_seconds), 3),
            "model_duration_seconds": round(float(model_duration_seconds), 3),
            "tool_duration_seconds": round(eff_tool_dur, 3),
            "model_calls": int(model_calls),
            "input_tokens": int(input_tokens),
            "output_tokens": int(output_tokens),
            "thinking_tokens": int(thinking_tokens),
            "total_tokens": int(total_tokens or (input_tokens + output_tokens + thinking_tokens)),
            "status": status,
        }
        if details:
            entry["details"] = dict(details)
        self.attempt_history.append(entry)
        self.record_attempt(stage_key, attempt)
        self._refresh_execution_stats()
        return entry

    @contextlib.contextmanager
    def track_attempt(
        self,
        stage_key: str,
        attempt: Optional[int] = None,
        *,
        workflow_stage: Optional[str] = None,
        agent: Optional[str] = None,
    ) -> Iterator[AttemptTracker]:
        """Context manager capturing wall/model/tool duration and tokens for a single attempt.

        Nested ``track_attempt`` calls (for example, a ``Researcher`` consultation inside
        ``coding`` or ``review``) are automatically subtracted from their enclosing parent
        attempt so call counts, tokens, and durations remain 100% additive with zero
        double-counting.
        """
        eff_attempt = (
            int(attempt)
            if attempt is not None
            else (
                sum(
                    1
                    for a in self.attempt_history
                    if isinstance(a, dict) and a.get("stage") == stage_key
                )
                + 1
            )
        )
        tracker = AttemptTracker(stage_key=stage_key, attempt=eff_attempt)
        frame: Dict[str, Any] = {
            "start_idx": len(self.model_calls),
            "child_call_indices": set(),
            "child_duration": 0.0,
        }
        self._active_attempt_stack.append(frame)
        started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        t0 = time.monotonic()
        self.record_attempt(stage_key, eff_attempt)
        try:
            yield tracker
        except Exception as exc:
            tracker.status = "error"
            tracker.details.setdefault("error", str(exc)[:200])
            raise
        finally:
            elapsed = time.monotonic() - t0
            ended_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            if self._active_attempt_stack and self._active_attempt_stack[-1] is frame:
                self._active_attempt_stack.pop()
            elif frame in self._active_attempt_stack:
                self._active_attempt_stack.remove(frame)

            child_indices: set[int] = frame["child_call_indices"]
            own_indices = [
                idx
                for idx in range(int(frame["start_idx"]), len(self.model_calls))
                if idx not in child_indices
            ]
            slice_calls = [
                self.model_calls[idx]
                for idx in own_indices
                if isinstance(self.model_calls[idx], dict)
            ]
            own_duration = max(0.0, elapsed - float(frame["child_duration"]))

            if self._active_attempt_stack:
                parent_frame = self._active_attempt_stack[-1]
                parent_frame["child_call_indices"].update(own_indices)
                parent_frame["child_call_indices"].update(child_indices)
                parent_frame["child_duration"] = float(parent_frame["child_duration"]) + elapsed

            model_dur = sum(float(c.get("duration_seconds") or 0.0) for c in slice_calls)
            in_tok = sum(int(c.get("input_tokens") or 0) for c in slice_calls)
            out_tok = sum(int(c.get("output_tokens") or 0) for c in slice_calls)
            think_tok = sum(int(c.get("thinking_tokens") or 0) for c in slice_calls)
            tot_tok = sum(int(c.get("total_tokens") or 0) for c in slice_calls)
            agents_seen: List[str] = []
            for c in slice_calls:
                ag_name = str(c.get("agent") or "").strip()
                if ag_name and ag_name not in agents_seen:
                    agents_seen.append(ag_name)
            if not agents_seen and agent:
                agents_seen.append(str(agent))

            self.record_attempt_timing(
                stage_key=stage_key,
                attempt=eff_attempt,
                started_at=started_at,
                ended_at=ended_at,
                duration_seconds=own_duration,
                model_duration_seconds=model_dur,
                tool_duration_seconds=tracker.tool_duration_seconds,
                model_calls=len(slice_calls),
                input_tokens=in_tok,
                output_tokens=out_tok,
                thinking_tokens=think_tok,
                total_tokens=tot_tok,
                status=tracker.status,
                workflow_stage=workflow_stage,
                agents=agents_seen,
                details=tracker.details,
            )

    @contextlib.contextmanager
    def track_stage(self, stage_key: str) -> Iterator[str]:
        """Bind ``stage_key`` and accumulate wall-clock duration for stage-level rollups."""
        started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        t0 = time.monotonic()
        with bind_workflow_stage(stage_key):
            try:
                yield stage_key
            finally:
                elapsed = time.monotonic() - t0
                ended_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                existing = dict(self.stage_timings.get(stage_key) or {})
                existing.setdefault("started_at", started_at)
                existing["ended_at"] = ended_at
                existing["wall_duration_seconds"] = round(
                    float(existing.get("wall_duration_seconds") or 0.0) + elapsed, 3
                )
                self.stage_timings[stage_key] = existing
                self._refresh_execution_stats()

    @staticmethod
    def _empty_agent_stats() -> Dict[str, Any]:
        return {
            "runs": 0,
            "llm_calls": 0,
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "thinking_tokens": 0,
            "total_tokens": 0,
            "duration_seconds": 0.0,
            "models": [],
            "usage_sources": [],
        }

    def _ensure_stage_bucket(
        self, stage_buckets: Dict[str, Dict[str, Any]], stage_key: str
    ) -> Dict[str, Any]:
        if stage_key not in stage_buckets:
            timing = self.stage_timings.get(stage_key) or {}
            stage_buckets[stage_key] = {
                "stage": stage_key,
                "label": WORKFLOW_STAGE_LABELS.get(stage_key, stage_key),
                "started_at": timing.get("started_at", ""),
                "ended_at": timing.get("ended_at", ""),
                "wall_duration_seconds": round(
                    float(timing.get("wall_duration_seconds") or 0.0), 3
                ),
                "model_duration_seconds": 0.0,
                "tool_duration_seconds": 0.0,
                "model_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "thinking_tokens": 0,
                "total_tokens": 0,
                "agents": {},
                "attempts": [],
            }
        return stage_buckets[stage_key]

    def _merge_agent_runs(
        self, agent_summary: Dict[str, Dict[str, Any]]
    ) -> Tuple[Dict[str, int], int]:
        for run_agent, run_count in self.agent_runs.items():
            rc = int(run_count or 0)
            if rc <= 0:
                continue
            ag = agent_summary.setdefault(str(run_agent), self._empty_agent_stats())
            ag["runs"] = rc
        for ag_info in agent_summary.values():
            if int(ag_info.get("runs") or 0) <= 0:
                ag_info["runs"] = int(ag_info.get("llm_calls") or ag_info.get("calls") or 0)
        runs_by_agent = {k: int(v.get("runs") or 0) for k, v in agent_summary.items()}
        return runs_by_agent, sum(runs_by_agent.values())

    def _attach_attempts_to_stages(self, stage_buckets: Dict[str, Dict[str, Any]]) -> None:
        for att in self.attempt_history:
            if not isinstance(att, dict):
                continue
            sk = str(att.get("workflow_stage") or "stage_2_coding_qa")
            sb = self._ensure_stage_bucket(stage_buckets, sk)
            sb["attempts"].append(
                {
                    "stage": att.get("stage", ""),
                    "attempt": att.get("attempt", 1),
                    "duration_seconds": att.get("duration_seconds", 0.0),
                    "model_duration_seconds": att.get("model_duration_seconds", 0.0),
                    "tool_duration_seconds": att.get("tool_duration_seconds", 0.0),
                    "total_tokens": att.get("total_tokens", 0),
                    "status": att.get("status", ""),
                }
            )
            sb["tool_duration_seconds"] = round(
                float(sb["tool_duration_seconds"]) + float(att.get("tool_duration_seconds") or 0.0),
                3,
            )

    @staticmethod
    def _finalize_stage_summary(
        stage_buckets: Dict[str, Dict[str, Any]],
    ) -> Tuple[Dict[str, Dict[str, Any]], float]:
        ordered: Dict[str, Dict[str, Any]] = {}
        stage_keys = list(WORKFLOW_STAGE_ORDER) + [
            k for k in stage_buckets if k not in WORKFLOW_STAGE_ORDER
        ]
        for sk in stage_keys:
            if sk not in stage_buckets:
                continue
            sb = stage_buckets[sk]
            if sb["wall_duration_seconds"] <= 0.0 and sb["model_duration_seconds"] > 0.0:
                sb["wall_duration_seconds"] = round(
                    float(sb["model_duration_seconds"]) + float(sb["tool_duration_seconds"]), 3
                )
            ordered[sk] = sb
        total_wall = round(
            sum(float(v.get("wall_duration_seconds") or 0.0) for v in ordered.values()), 3
        )
        return ordered, total_wall

    def _refresh_execution_stats(self) -> None:
        """Recompute summary execution stats (per-agent, per-attempt, and stage-level rollups)."""
        existing_attempts = dict(self.execution_stats.get("attempts") or {})
        total_duration = 0.0
        total_in = total_out = total_think = total_tok = 0
        models_used: List[str] = []
        calls_by_agent: Dict[str, int] = {}
        calls_by_thinking: Dict[str, int] = {}
        agent_summary: Dict[str, Dict[str, Any]] = {}
        stage_buckets: Dict[str, Dict[str, Any]] = {}

        for sk in self.stage_timings:
            self._ensure_stage_bucket(stage_buckets, sk)

        for entry in self.model_calls:
            if not isinstance(entry, dict):
                continue
            dur = float(entry.get("duration_seconds") or 0.0)
            in_t = int(entry.get("input_tokens") or entry.get("input_tokens_est") or 0)
            out_t = int(entry.get("output_tokens") or 0)
            think_t = int(entry.get("thinking_tokens") or 0)
            tot_t = int(entry.get("total_tokens") or (in_t + out_t + think_t))
            src = str(entry.get("usage_source") or "estimated")
            total_duration += dur
            total_in += in_t
            total_out += out_t
            total_think += think_t
            total_tok += tot_t

            model_name = str(entry.get("model") or "").strip()
            if model_name and model_name not in models_used:
                models_used.append(model_name)
            agent_name = str(entry.get("agent") or "unknown")
            calls_by_agent[agent_name] = calls_by_agent.get(agent_name, 0) + 1
            think_val = entry.get("thinking_level")
            think_key = "default" if think_val is None else str(think_val).lower()
            calls_by_thinking[think_key] = calls_by_thinking.get(think_key, 0) + 1

            ag = agent_summary.setdefault(agent_name, self._empty_agent_stats())
            ag["llm_calls"] += 1
            ag["calls"] += 1
            ag["input_tokens"] += in_t
            ag["output_tokens"] += out_t
            ag["thinking_tokens"] += think_t
            ag["total_tokens"] += tot_t
            ag["duration_seconds"] = round(float(ag["duration_seconds"]) + dur, 3)
            if model_name and model_name not in ag["models"]:
                ag["models"].append(model_name)
            if src and src not in ag["usage_sources"]:
                ag["usage_sources"].append(src)

            sk = str(
                entry.get("stage")
                or infer_workflow_stage(agent_name, str(entry.get("phase") or ""))
            )
            sb = self._ensure_stage_bucket(stage_buckets, sk)
            sb["model_calls"] += 1
            sb["model_duration_seconds"] = round(float(sb["model_duration_seconds"]) + dur, 3)
            sb["input_tokens"] += in_t
            sb["output_tokens"] += out_t
            sb["thinking_tokens"] += think_t
            sb["total_tokens"] += tot_t
            s_ag = sb["agents"].setdefault(
                agent_name,
                {
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "thinking_tokens": 0,
                    "total_tokens": 0,
                    "duration_seconds": 0.0,
                },
            )
            s_ag["calls"] += 1
            s_ag["input_tokens"] += in_t
            s_ag["output_tokens"] += out_t
            s_ag["thinking_tokens"] += think_t
            s_ag["total_tokens"] += tot_t
            s_ag["duration_seconds"] = round(float(s_ag["duration_seconds"]) + dur, 3)

        runs_by_agent, total_agent_runs = self._merge_agent_runs(agent_summary)
        self._attach_attempts_to_stages(stage_buckets)
        ordered_stage_summary, total_wall = self._finalize_stage_summary(stage_buckets)

        self.execution_stats = {
            "total_model_calls": len(self.model_calls),
            "total_agent_runs": total_agent_runs,
            "total_model_duration_seconds": round(total_duration, 3),
            "total_wall_duration_seconds": total_wall or round(total_duration, 3),
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_thinking_tokens": total_think,
            "total_tokens": total_tok,
            "models_used": models_used,
            "calls_by_agent": calls_by_agent,
            "runs_by_agent": runs_by_agent,
            "calls_by_thinking": calls_by_thinking,
            "tokens_by_agent": agent_summary,
            "agent_summary": agent_summary,
            "attempts": existing_attempts,
            "attempt_history": list(self.attempt_history),
            "stage_summary": ordered_stage_summary,
        }

    def refresh_todo_status(self) -> Dict[str, Any]:
        """Refresh the per-agent todo status from disk."""
        self.todo_status = get_all_todo_statuses(self.repo_path, self.task_name)
        self.updated_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return self.todo_status

    def to_dict(self) -> Dict[str, Any]:
        """Serialize context to a structured dictionary."""
        return {
            "task": self.task,
            "task_name": self.task_name,
            "complexity": self.complexity,
            "repo_path": self.repo_path,
            "allowed_directory": self.allowed_directory,
            "plan": self.plan,
            "spec": self.spec,
            "todo_status": self.todo_status,
            "agent_updates": self.agent_updates,
            "bootstrap_config": self.bootstrap_config,
            "tech_context": self.tech_context,
            "brownfield_localization": self.brownfield_localization,
            "clarified_requirements": self.clarified_requirements,
            "model_coverage": self.model_coverage,
            "version_examples": self.version_examples,
            "subtask_executions": self.subtask_executions,
            "qa_report": self.qa_report,
            "model_calls": self.model_calls,
            "agent_runs": self.agent_runs,
            "attempt_history": self.attempt_history,
            "stage_timings": self.stage_timings,
            "execution_stats": self.execution_stats,
            "auto_recoveries": self.auto_recoveries,
            "review_disputes": self.review_disputes,
            "history_summary": self.history_summary,
            "updated_at": self.updated_at,
        }

    def to_compact_dict(self, omit_plan: bool = False, omit_spec: bool = False) -> Dict[str, Any]:
        """Serialize context to a compact dictionary for IPC payloads.

        When ``omit_plan`` or ``omit_spec`` is True (for example, when the full
        plan or spec is already passed as a top-level payload key), the
        corresponding body is omitted and replaced with lightweight metadata
        (``plan_omitted``/``plan_chars`` and ``spec_omitted``/``spec_chars``).
        """
        data = self.to_dict()
        if omit_plan:
            plan_text = data.pop("plan", None)
            if isinstance(plan_text, str) and plan_text:
                data["plan_omitted"] = True
                data["plan_chars"] = len(plan_text)
        if omit_spec:
            spec_text = data.pop("spec", None)
            if isinstance(spec_text, str) and spec_text:
                data["spec_omitted"] = True
                data["spec_chars"] = len(spec_text)
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TaskContext":
        """Deserialize context from a dictionary."""
        return cls(
            task=data.get("task", ""),
            task_name=data.get("task_name", ""),
            repo_path=data.get("repo_path", "."),
            allowed_directory=data.get("allowed_directory", data.get("allowed_dir", ".")),
            complexity=data.get("complexity", "SIMPLE"),
            plan=data.get("plan"),
            spec=data.get("spec"),
            todo_status=data.get("todo_status", {}),
            agent_updates=data.get("agent_updates", {}),
            bootstrap_config=data.get("bootstrap_config", {}),
            tech_context=dict(data.get("tech_context") or {}),
            brownfield_localization=dict(data.get("brownfield_localization") or {}),
            clarified_requirements=dict(data.get("clarified_requirements") or {}),
            model_coverage=dict(data.get("model_coverage") or {}),
            version_examples=dict(data.get("version_examples") or {}),
            subtask_executions=list(data.get("subtask_executions") or []),
            qa_report=dict(data.get("qa_report") or {}),
            model_calls=list(data.get("model_calls") or []),
            agent_runs=dict(data.get("agent_runs") or {}),
            attempt_history=list(data.get("attempt_history") or []),
            stage_timings=dict(data.get("stage_timings") or {}),
            execution_stats=dict(data.get("execution_stats") or {}),
            auto_recoveries=list(data.get("auto_recoveries") or []),
            review_disputes=list(data.get("review_disputes") or []),
            history_summary=str(data.get("history_summary") or ""),
            updated_at=data.get("updated_at", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
        )

    def format_summary(self) -> str:
        """Format a human-readable multi-line summary of current context."""
        lines = [
            f"=== Task Context: {self.task_name} ===",
            f"Task: {self.task}",
            f"Complexity: {self.complexity}",
            f"Workspace (Modifiable): {self.repo_path}",
            f"Allowed Directory (Read-Only): {self.allowed_directory}",
            f"Plan Available: {'Yes' if self.plan else 'No'}",
            f"Spec Available: {'Yes' if self.spec else 'No'}",
        ]
        if self.tech_context:
            tech_parts = [
                f"{k}={v}"
                for k, v in self.tech_context.items()
                if isinstance(v, (str, bool)) and v != ""
            ]
            if tech_parts:
                lines.append("Technology Context: " + ", ".join(tech_parts[:8]))
        elif self.bootstrap_config:
            cfg_parts = [f"{k}={v}" for k, v in self.bootstrap_config.items() if v]
            if cfg_parts:
                lines.append("Bootstrap Config: " + ", ".join(cfg_parts))
        if self.clarified_requirements:
            req_count = len(self.clarified_requirements.get("resolved_requirements") or [])
            assump_count = len(self.clarified_requirements.get("assumptions") or [])
            contract_count = len(self.clarified_requirements.get("preserved_contracts") or [])
            if req_count or assump_count or contract_count:
                lines.append(
                    f"Clarified Requirements: {req_count} decision(s), "
                    f"{assump_count} assumption(s), {contract_count} preserved contract(s)"
                )
        if self.model_coverage:
            lines.append(
                f"Model Coverage: {self.model_coverage.get('model_id', 'unknown')} "
                f"(cutoff={self.model_coverage.get('model_knowledge_cutoff') or 'unknown'}, "
                f"examples_needed={'Yes' if self.model_coverage.get('needs_examples') else 'No'})"
            )
        lines.append("")
        lines.append("Agent Completion Status:")
        for ag, up in self.agent_updates.items():
            comp_flag = "COMPLETED" if up.get("completed") else "IN_PROGRESS"
            lines.append(f" - [{ag}]: {comp_flag} - {up.get('summary', '')}")

        lines.append("")
        lines.append("Todo Status Across Agents:")
        for ag, st in self.todo_status.items():
            lines.append(
                f" - [{ag}]: {st.get('status', 'NOT_STARTED')} "
                f"({st.get('completed_count', 0)} completed, {st.get('pending_count', 0)} pending)"
            )

        return "\n".join(lines)
