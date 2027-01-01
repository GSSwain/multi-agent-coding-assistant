"""Spec sub-task parser and dependency DAG scheduler for per-subtask model routing.

Parses human-editable sub-task breakdowns from ``.swainiti/<task>/spec.md``
(including per-subtask ``[COMPLEXITY: ...]``, ``[DEPENDS: ...]``, and
``[FILES: ...]`` tags), builds a validated Directed Acyclic Graph (DAG) of task
dependencies, and schedules sub-tasks sequentially in topological order so each
sub-task executes only after its required upstream dependencies complete.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from swainiti.schemas import SubTaskSchema, parse_jsonl_models

logger = logging.getLogger(__name__)

VALID_COMPLEXITIES: Tuple[str, ...] = ("SIMPLE", "MEDIUM", "COMPLEX", "VERY_COMPLEX")

_COMPLEXITY_TAG_RE = re.compile(
    r"\[COMPLEXITY\s*:\s*(SIMPLE|MEDIUM|VERY[_\s-]?COMPLEX|COMPLEX)\]",
    re.IGNORECASE,
)
_DEPENDS_TAG_RE = re.compile(
    r"\[(?:DEPENDS|DEPENDS[_\s-]?ON|DEPS)\s*:\s*([^\]]+)\]",
    re.IGNORECASE,
)
_FILES_TAG_RE = re.compile(
    r"\[(?:FILES?|TARGETS?)\s*:\s*([^\]]+)\]",
    re.IGNORECASE,
)
_TASK_ID_TOKEN_RE = re.compile(r"\b([A-Za-z]+\d+(?:[A-Za-z]|\.\d+)?|\d+)\b")
_PRIMARY_TASK_ID_RE = re.compile(r"^(?:T|TASK|STEP|S)\d+(?:[A-Za-z]|\.\d+)?$", re.IGNORECASE)
_FILE_PATH_RE = re.compile(
    r"`([A-Za-z0-9_./\-]+\.[A-Za-z0-9]+)`",
)

# Header/bullet/bare line starting a sub-task, e.g.:
# - **T1**: Create DTOs [COMPLEXITY: SIMPLE] [DEPENDS: none] [FILES: src/dto.py]
# **T1**: Create DTOs [COMPLEXITY: SIMPLE] [DEPENDS: none] [FILES: src/dto.py]
# T1: Create DTOs [COMPLEXITY: SIMPLE]
# 1. T1 - Create DTOs [COMPLEXITY: SIMPLE]
# ### T1: Create DTOs [COMPLEXITY: MEDIUM]
_SUBTASK_LINE_RE = re.compile(
    r"^\s*(?:(?:#{2,6}\s+)|(?:[-*]\s+(?:\[[ xX]\]\s+)?)|(?:\d+[.)]\s+))?"
    r"(?:\*{0,2}`?\[?([A-Za-z]+\d+(?:[A-Za-z]|\.\d+)?)\]?`?\*{0,2}\s*[:\-–—]\s*)(.*)$"
)
_UNTAGGED_BULLET_WITH_COMPLEXITY_RE = re.compile(
    r"^\s*(?:(?:#{2,6}\s+)|(?:[-*]\s+(?:\[[ xX]\]\s+)?)|(?:\d+[.)]\s+))(.*)$"
)
_THINKING_BLOCK_RE = re.compile(
    r"^\s*Thinking\.\.\.\s*\n.*?\n\.\.\.done thinking\.\s*\n?",
    re.DOTALL,
)
_INLINE_DEPENDS_LINE_RE = re.compile(
    r"^\s*(?:[-*]\s+)?(?:\*{0,2})(?:depends(?:\s+on)?|dependencies)(?:\*{0,2})\s*:\s*(.+)$",
    re.IGNORECASE,
)
_INLINE_FILES_LINE_RE = re.compile(
    r"^\s*(?:[-*]\s+)?(?:\*{0,2})(?:target\s+files?|files?)(?:\*{0,2})\s*:\s*(.+)$",
    re.IGNORECASE,
)
_INLINE_COMPLEXITY_LINE_RE = re.compile(
    r"^\s*(?:[-*]\s+)?(?:\*{0,2})complexity(?:\*{0,2})\s*:\s*(SIMPLE|MEDIUM|VERY[_\s-]?COMPLEX|COMPLEX)\b",
    re.IGNORECASE,
)


class TaskDAGCycleError(ValueError):
    """Raised when sub-task dependencies contain a cycle."""


def normalize_complexity(raw: Optional[str], default: str = "SIMPLE") -> str:
    """Normalize a complexity token into one of ``VALID_COMPLEXITIES``."""
    text = (raw or "").strip().upper().replace("-", "_").replace(" ", "_")
    if text in VALID_COMPLEXITIES:
        return text
    if "VERY" in text and "COMPLEX" in text:
        return "VERY_COMPLEX"
    if "COMPLEX" in text:
        return "COMPLEX"
    if "MEDIUM" in text:
        return "MEDIUM"
    if "SIMPLE" in text:
        return "SIMPLE"
    return default if default in VALID_COMPLEXITIES else "SIMPLE"


def _parse_depends_tokens(raw_text: str) -> Tuple[str, ...]:
    cleaned = (raw_text or "").strip()
    if not cleaned or cleaned.lower() in ("none", "n/a", "-", "null", "[]"):
        return ()
    deps: List[str] = []
    for token in _TASK_ID_TOKEN_RE.findall(cleaned):
        norm = token.upper()
        if norm.isdigit():
            norm = f"T{norm}"
        if norm not in deps:
            deps.append(norm)
    return tuple(deps)


def _parse_file_tokens(raw_text: str) -> Tuple[str, ...]:
    cleaned = (raw_text or "").strip()
    if not cleaned or cleaned.lower() in ("none", "n/a", "-"):
        return ()
    files: List[str] = []
    for part in re.split(r"[,;]", cleaned):
        item = part.strip().strip("`'\"").replace("\\", "/")
        if item and item not in files and ("." in item or "/" in item):
            files.append(item)
    return tuple(files)


def _strip_tags(text: str) -> str:
    out = _COMPLEXITY_TAG_RE.sub("", text)
    out = _DEPENDS_TAG_RE.sub("", out)
    out = _FILES_TAG_RE.sub("", out)
    return re.sub(r"\s{2,}", " ", out).strip(" -–—:*")


@dataclass(frozen=True)
class SubTask:
    """Single discrete implementation sub-task extracted from ``spec.md``."""

    id: str
    title: str
    description: str
    complexity: str
    depends_on: Tuple[str, ...] = ()
    target_files: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "complexity": self.complexity,
            "depends_on": list(self.depends_on),
            "target_files": list(self.target_files),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SubTask":
        return cls(
            id=str(data.get("id") or "T1").strip().upper(),
            title=str(data.get("title") or "").strip(),
            description=str(data.get("description") or "").strip(),
            complexity=normalize_complexity(str(data.get("complexity") or "SIMPLE")),
            depends_on=tuple(str(d).strip().upper() for d in (data.get("depends_on") or []) if d),
            target_files=tuple(str(f).strip() for f in (data.get("target_files") or []) if f),
        )


def render_subtasks_markdown(tasks: Sequence[SubTaskSchema]) -> str:
    """Render structured ``SubTaskSchema`` records into human-editable ``spec.md`` bullets."""
    lines: List[str] = []
    for idx, task in enumerate(tasks, start=1):
        tid = task.id or f"T{idx}"
        deps = ", ".join(task.depends_on) if task.depends_on else "none"
        files_part = f" [FILES: {', '.join(task.files)}]" if task.files else ""
        lines.append(
            f"- **{tid}**: {task.title} [COMPLEXITY: {task.complexity}] [DEPENDS: {deps}]{files_part}"
        )
        if task.description:
            lines.append(f"  {task.description.strip()}")
    return "\n".join(lines)


def replace_implementation_tasks_section(spec_text: str, new_tasks_md: str) -> str:
    """Replace the ``Implementation Tasks`` section in ``spec_text`` while preserving surrounding markdown."""
    if not new_tasks_md.strip():
        return spec_text
    header_match = re.search(
        r"^(#{1,6})\s+Implementation Tasks[^\n]*\n",
        spec_text,
        re.MULTILINE | re.IGNORECASE,
    )
    if header_match:
        level = len(header_match.group(1))
        rest = spec_text[header_match.end() :]
        next_hdr = re.search(rf"^#{{1,{level}}}\s+", rest, re.MULTILINE)
        end_pos = header_match.end() + next_hdr.start() if next_hdr else len(spec_text)
        replacement = f"{header_match.group(0)}{new_tasks_md.strip()}\n\n"
        return spec_text[: header_match.start()] + replacement + spec_text[end_pos:]
    return f"{spec_text.rstrip()}\n\n## Implementation Tasks\n{new_tasks_md.strip()}\n"


def _parse_structured_subtasks(spec_text: str) -> List[SubTask]:
    """Extract ``SubTask`` entries when ``spec_text`` contains JSON / JSONL task records."""
    # Only scan structured JSON/JSONL blocks or pure JSONL payloads (avoid matching arbitrary prose).
    has_json_hint = (
        '"complexity"' in spec_text
        or '"depends_on"' in spec_text
        or "```jsonl" in spec_text.lower()
        or spec_text.lstrip().startswith(("{", "["))
    )
    if not has_json_hint:
        return []
    records = parse_jsonl_models(spec_text, SubTaskSchema)
    if not records:
        return []
    subtasks: List[SubTask] = []
    seen_ids: Set[str] = set()
    for idx, rec in enumerate(records, start=1):
        tid = rec.id or f"T{idx}"
        if tid in seen_ids:
            tid = f"T{len(seen_ids) + 1}"
        seen_ids.add(tid)
        subtasks.append(
            SubTask(
                id=tid,
                title=rec.title,
                description=rec.description or rec.title,
                complexity=normalize_complexity(rec.complexity),
                depends_on=tuple(d for d in rec.depends_on if d != tid),
                target_files=tuple(rec.files),
            )
        )
    return subtasks


def _append_inline_file_paths(target_files: List[str], text: str) -> None:
    for inline_fp in _FILE_PATH_RE.findall(text):
        norm_fp = inline_fp.replace("\\", "/")
        if norm_fp not in target_files:
            target_files.append(norm_fp)


def _apply_continuation_metadata(
    current: Dict[str, Any], line: str, stripped: str, default_complexity: str
) -> Tuple[bool, bool]:
    """Consume continuation metadata lines for an open sub-task.

    Returns ``(consumed, found_explicit_complexity)``.
    """
    cont_comp = _COMPLEXITY_TAG_RE.search(stripped)
    cont_dep = _DEPENDS_TAG_RE.search(stripped)
    cont_files = _FILES_TAG_RE.search(stripped)
    if cont_comp or cont_dep or cont_files:
        found_complexity = False
        if cont_comp:
            current["complexity"] = normalize_complexity(cont_comp.group(1), default_complexity)
            found_complexity = True
        if cont_dep:
            current["depends_on"].extend(_parse_depends_tokens(cont_dep.group(1)))
        if cont_files:
            current["target_files"].extend(_parse_file_tokens(cont_files.group(1)))
        remainder = _strip_tags(stripped)
        if remainder:
            current["detail_lines"].append(remainder)
        return True, found_complexity

    m_dep = _INLINE_DEPENDS_LINE_RE.match(line)
    if m_dep:
        current["depends_on"].extend(_parse_depends_tokens(m_dep.group(1)))
        return True, False
    m_files = _INLINE_FILES_LINE_RE.match(line)
    if m_files:
        current["target_files"].extend(_parse_file_tokens(m_files.group(1)))
        return True, False
    m_comp = _INLINE_COMPLEXITY_LINE_RE.match(line)
    if m_comp:
        current["complexity"] = normalize_complexity(m_comp.group(1), default_complexity)
        return True, True
    return False, False


def _start_markdown_subtask(
    line: str, next_index: int, default_complexity: str
) -> Tuple[Optional[Dict[str, Any]], bool]:
    """Parse a markdown sub-task opening line into a raw entry dict, if it matches."""
    m_task = _SUBTASK_LINE_RE.match(line)
    comp_match = _COMPLEXITY_TAG_RE.search(line)
    has_task_id = bool(m_task and m_task.group(1))
    m_untagged = (
        _UNTAGGED_BULLET_WITH_COMPLEXITY_RE.match(line) if (not m_task and comp_match) else None
    )
    if not ((m_task and (comp_match or has_task_id)) or m_untagged):
        return None, False

    task_id = (m_task.group(1) if m_task and m_task.group(1) else f"T{next_index}").strip().upper()
    body = (m_task.group(2) if m_task else (m_untagged.group(1) if m_untagged else "")) or ""
    comp_val = normalize_complexity(comp_match.group(1), default_complexity) if comp_match else None
    dep_match = _DEPENDS_TAG_RE.search(body)
    file_match = _FILES_TAG_RE.search(body)
    deps = list(_parse_depends_tokens(dep_match.group(1))) if dep_match else []
    files = list(_parse_file_tokens(file_match.group(1))) if file_match else []
    _append_inline_file_paths(files, body)
    entry: Dict[str, Any] = {
        "id": task_id,
        "title": _strip_tags(body) or f"Sub-task {task_id}",
        "complexity": comp_val,
        "depends_on": deps,
        "target_files": files,
        "detail_lines": [],
    }
    return entry, bool(comp_match)


def _build_subtasks_from_entries(
    raw_entries: List[Dict[str, Any]], default_complexity: str
) -> List[SubTask]:
    """Filter non-task IDs, deduplicate IDs/deps/files, and materialize ``SubTask`` objects."""
    # Drop accidental matches on non-task requirement/use-case IDs (e.g., R1, UC1, AC1)
    # that lack both an explicit [COMPLEXITY: ...] tag and [DEPENDS: ...] metadata.
    filtered_entries = [
        entry
        for entry in raw_entries
        if entry["complexity"] is not None
        or entry["depends_on"]
        or _PRIMARY_TASK_ID_RE.match(str(entry["id"]))
    ]
    entries = filtered_entries or raw_entries

    subtasks: List[SubTask] = []
    seen_ids: Set[str] = set()
    for idx, entry in enumerate(entries, start=1):
        tid = entry["id"] if entry["id"] not in seen_ids else f"T{idx}"
        seen_ids.add(tid)
        details = "\n".join(entry["detail_lines"]).strip()
        desc = f"{entry['title']}\n{details}".strip() if details else entry["title"]
        comp = entry["complexity"] or normalize_complexity(default_complexity)
        deps_unique = tuple(dict.fromkeys(d for d in entry["depends_on"] if d != tid))
        files_unique = tuple(dict.fromkeys(entry["target_files"]))
        subtasks.append(
            SubTask(
                id=tid,
                title=entry["title"],
                description=desc,
                complexity=comp,
                depends_on=deps_unique,
                target_files=files_unique,
            )
        )
    return subtasks


def parse_spec_subtasks(
    spec_text: str,
    *,
    default_complexity: str = "SIMPLE",
) -> List[SubTask]:
    """Parse structured sub-tasks with complexity and dependency metadata from ``spec_text``.

    Supports structured JSON / JSONL sub-task records as well as human-editable markdown
    bullets with ``[COMPLEXITY: ...]``, ``[DEPENDS: ...]``, and ``[FILES: ...]`` tags.
    Returns an empty list when ``spec_text`` contains no parseable per-task
    complexity annotations so callers fall back cleanly to overall complexity.
    """
    if not spec_text or not spec_text.strip():
        return []

    cleaned_spec = _THINKING_BLOCK_RE.sub("", spec_text)
    structured = _parse_structured_subtasks(cleaned_spec)
    if structured:
        return structured

    raw_entries: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None
    in_code_fence = False
    has_explicit_complexity = False

    def _flush_current() -> None:
        nonlocal current
        if current is not None:
            raw_entries.append(current)
            current = None

    for line in cleaned_spec.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            if current is not None:
                current["detail_lines"].append(line)
            continue
        if in_code_fence:
            if current is not None:
                current["detail_lines"].append(line)
            continue

        # Top-level section header closes active sub-task unless it's a sub-task header itself
        if stripped.startswith("#") and not _COMPLEXITY_TAG_RE.search(stripped):
            m_hdr = _SUBTASK_LINE_RE.match(line)
            if not (m_hdr and m_hdr.group(1)):
                _flush_current()
                continue

        if current is not None and not _SUBTASK_LINE_RE.match(line):
            consumed, found_comp = _apply_continuation_metadata(
                current, line, stripped, default_complexity
            )
            has_explicit_complexity = has_explicit_complexity or found_comp
            if consumed:
                continue

        new_entry, found_comp = _start_markdown_subtask(
            line, len(raw_entries) + 1, default_complexity
        )
        if new_entry is not None:
            _flush_current()
            has_explicit_complexity = has_explicit_complexity or found_comp
            current = new_entry
            continue

        if current is not None and stripped:
            current["detail_lines"].append(stripped)
            _append_inline_file_paths(current["target_files"], stripped)

    _flush_current()

    if not has_explicit_complexity or not raw_entries:
        return []
    return _build_subtasks_from_entries(raw_entries, default_complexity)


_COMPLEXITY_RANK: Dict[str, int] = {
    "SIMPLE": 0,
    "MEDIUM": 1,
    "COMPLEX": 2,
    "VERY_COMPLEX": 3,
}


def coalesce_same_file_subtasks(subtasks: Sequence[SubTask]) -> List[SubTask]:
    """Merge consecutive topological sub-tasks targeting the exact same single file.

    Prevents over-fragmented specs (e.g. T1–T3 all editing ``billing/calculator.py``
    and T4–T6 all editing ``tests/test_billing.py``) from burning redundant sequential
    Coder LLM calls while preserving all descriptions, max complexity, and acyclicity.
    """
    if len(subtasks) < 2:
        return list(subtasks)

    ordered = build_execution_order(subtasks, allow_cycle_break=True)

    def _norm_single_file(task: SubTask) -> Optional[str]:
        if len(task.target_files) != 1:
            return None
        cleaned = task.target_files[0].strip().replace("\\", "/")
        while cleaned.startswith("./"):
            cleaned = cleaned[2:]
        return cleaned.lstrip("/") or None

    merged_groups: List[List[SubTask]] = []
    for task in ordered:
        single_file = _norm_single_file(task)
        if (
            single_file is not None
            and merged_groups
            and _norm_single_file(merged_groups[-1][-1]) == single_file
            and merged_groups[-1][-1].complexity == task.complexity
        ):
            merged_groups[-1].append(task)
        else:
            merged_groups.append([task])

    if len(merged_groups) == len(ordered):
        return list(subtasks)

    id_map: Dict[str, str] = {}
    for group in merged_groups:
        primary_id = group[0].id
        for member in group:
            id_map[member.id] = primary_id

    result: List[SubTask] = []
    for group in merged_groups:
        primary = group[0]
        if len(group) == 1:
            deps: List[str] = []
            for dep in primary.depends_on:
                mapped = id_map.get(dep, dep)
                if mapped != primary.id and mapped not in deps:
                    deps.append(mapped)
            result.append(
                SubTask(
                    id=primary.id,
                    title=primary.title,
                    description=primary.description,
                    complexity=primary.complexity,
                    depends_on=tuple(deps),
                    target_files=primary.target_files,
                )
            )
            continue

        max_comp = max(group, key=lambda t: _COMPLEXITY_RANK.get(t.complexity, 0)).complexity
        deps = []
        for member in group:
            for dep in member.depends_on:
                mapped = id_map.get(dep, dep)
                if mapped != primary.id and mapped not in deps:
                    deps.append(mapped)
        combined_lines: List[str] = []
        for member in group:
            detail = (member.description or "").strip()
            if detail and detail != member.title:
                combined_lines.append(f"{member.title}: {detail}")
            else:
                combined_lines.append(member.title)
        result.append(
            SubTask(
                id=primary.id,
                title=primary.title,
                description=" ".join(combined_lines),
                complexity=max_comp,
                depends_on=tuple(deps),
                target_files=primary.target_files,
            )
        )
    return result


def build_execution_order(
    subtasks: Sequence[SubTask],
    *,
    allow_cycle_break: bool = False,
) -> List[SubTask]:
    """Return a deterministic topological execution order for ``subtasks`` (Kahn's algorithm).

    Dependencies referencing unknown task IDs are safely ignored. When a cycle is
    detected, raises ``TaskDAGCycleError`` unless ``allow_cycle_break=True`` (in
    which case remaining cyclic nodes are appended in their original spec order
    with a warning so live workflow runs remain resilient).
    """
    if not subtasks:
        return []

    by_id: Dict[str, SubTask] = {t.id: t for t in subtasks}
    order_index: Dict[str, int] = {t.id: i for i, t in enumerate(subtasks)}

    in_degree: Dict[str, int] = {t.id: 0 for t in subtasks}
    dependents: Dict[str, List[str]] = {t.id: [] for t in subtasks}

    for task in subtasks:
        valid_deps = [d for d in task.depends_on if d in by_id and d != task.id]
        in_degree[task.id] = len(valid_deps)
        for dep_id in valid_deps:
            dependents[dep_id].append(task.id)

    ready: List[str] = [t.id for t in subtasks if in_degree[t.id] == 0]
    ordered: List[SubTask] = []

    while ready:
        ready.sort(key=lambda tid: order_index[tid])
        current_id = ready.pop(0)
        ordered.append(by_id[current_id])
        for child_id in dependents[current_id]:
            in_degree[child_id] -= 1
            if in_degree[child_id] == 0:
                ready.append(child_id)

    if len(ordered) != len(subtasks):
        remaining = [t for t in subtasks if t.id not in {o.id for o in ordered}]
        cycle_ids = ", ".join(t.id for t in remaining)
        if not allow_cycle_break:
            raise TaskDAGCycleError(
                f"Cycle detected in sub-task dependencies involving: {cycle_ids}"
            )
        logger.warning(
            "Cycle detected in spec sub-task dependencies (%s); falling back to spec order.",
            cycle_ids,
        )
        ordered.extend(remaining)

    return ordered


@dataclass
class SubTaskExecutionRecord:
    """Runtime execution metadata tracked for one DAG sub-task."""

    subtask: SubTask
    status: str = "pending"  # pending | completed | failed
    model_name: str = ""
    coder_type: str = ""
    generated_files: List[str] = field(default_factory=list)
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.subtask.id,
            "title": self.subtask.title,
            "complexity": self.subtask.complexity,
            "depends_on": list(self.subtask.depends_on),
            "target_files": list(self.subtask.target_files),
            "status": self.status,
            "model_name": self.model_name,
            "coder_type": self.coder_type,
            "generated_files": list(self.generated_files),
            "error": self.error,
        }


class TaskDAG:
    """Directed Acyclic Graph scheduler executing sub-tasks sequentially by dependency completion."""

    def __init__(
        self,
        subtasks: Sequence[SubTask],
        *,
        allow_cycle_break: bool = True,
    ) -> None:
        self._ordered: List[SubTask] = build_execution_order(
            subtasks, allow_cycle_break=allow_cycle_break
        )
        valid_ids = {t.id for t in self._ordered}
        self._deps: Dict[str, Set[str]] = {
            t.id: {d for d in t.depends_on if d in valid_ids and d != t.id} for t in self._ordered
        }
        self._records: Dict[str, SubTaskExecutionRecord] = {
            t.id: SubTaskExecutionRecord(subtask=t) for t in self._ordered
        }
        self._completed: Set[str] = set()
        self._failed: Set[str] = set()

    @property
    def tasks(self) -> List[SubTask]:
        """Topologically ordered sub-tasks."""
        return list(self._ordered)

    def next_ready(self) -> Optional[SubTask]:
        """Return the next pending sub-task whose required dependencies are all completed."""
        for task in self._ordered:
            if task.id in self._completed or task.id in self._failed:
                continue
            if self._deps[task.id].issubset(self._completed):
                return task
        # If cycle-break mode left an unsatisfied cycle, fall back to next pending in order
        for task in self._ordered:
            if task.id not in self._completed and task.id not in self._failed:
                return task
        return None

    def mark_completed(
        self,
        task_id: str,
        *,
        model_name: str = "",
        coder_type: str = "",
        generated_files: Iterable[str] = (),
    ) -> None:
        self._completed.add(task_id)
        rec = self._records.get(task_id)
        if rec is not None:
            rec.status = "completed"
            rec.model_name = model_name
            rec.coder_type = coder_type
            rec.generated_files = sorted(set(str(f) for f in generated_files if f))

    def mark_failed(self, task_id: str, error: str = "", *, model_name: str = "") -> None:
        self._failed.add(task_id)
        rec = self._records.get(task_id)
        if rec is not None:
            rec.status = "failed"
            rec.model_name = model_name
            rec.error = error

    def is_complete(self) -> bool:
        return len(self._completed) + len(self._failed) >= len(self._ordered)

    def to_progress_records(self) -> List[Dict[str, Any]]:
        return [self._records[t.id].to_dict() for t in self._ordered]
