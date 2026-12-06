import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from maca.todo import get_all_todo_statuses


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
    model_coverage: Dict[str, Any] = field(default_factory=dict)
    version_examples: Dict[str, str] = field(default_factory=dict)
    subtask_executions: List[Dict[str, Any]] = field(default_factory=list)
    history_summary: str = ""
    updated_at: str = field(
        default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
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
            "model_coverage": self.model_coverage,
            "version_examples": self.version_examples,
            "subtask_executions": self.subtask_executions,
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
            model_coverage=dict(data.get("model_coverage") or {}),
            version_examples=dict(data.get("version_examples") or {}),
            subtask_executions=list(data.get("subtask_executions") or []),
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
