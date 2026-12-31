"""Registry and dynamic loader for Swainiti's modular language/framework tech skills."""

from __future__ import annotations

import os
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from swainiti.tech_skills.base import TechSkill
from swainiti.tech_skills.go_skill import GO_SKILL
from swainiti.tech_skills.jvm_skill import JVM_SKILL, SPRING_BOOT_SKILL
from swainiti.tech_skills.node_ts_skill import NODE_TS_SKILL
from swainiti.tech_skills.python_skill import PYTHON_SKILL
from swainiti.tech_skills.rust_skill import RUST_SKILL

ALL_TECH_SKILLS: Tuple[TechSkill, ...] = (
    PYTHON_SKILL,
    GO_SKILL,
    JVM_SKILL,
    SPRING_BOOT_SKILL,
    NODE_TS_SKILL,
    RUST_SKILL,
)


def _normalize_values(mapping: Optional[Dict[str, Any]], keys: Sequence[str]) -> Set[str]:
    if not isinstance(mapping, dict):
        return set()
    found: Set[str] = set()
    for key in keys:
        val = mapping.get(key)
        if isinstance(val, str) and val.strip():
            found.add(val.strip().lower())
        elif isinstance(val, (list, tuple, set)):
            for item in val:
                if isinstance(item, str) and item.strip():
                    found.add(item.strip().lower())
    return found


def _token_matches_any(value: str, candidates: Tuple[str, ...]) -> bool:
    if not value or not candidates:
        return False
    low = value.lower()
    for cand in candidates:
        c = cand.lower()
        if low == c or re.search(rf"(?<![a-z0-9]){re.escape(c)}(?![a-z0-9])", low):
            return True
    return False


def _match_skill_from_metadata(
    skill: TechSkill,
    *,
    languages: Set[str],
    frameworks: Set[str],
    build_tools: Set[str],
) -> bool:
    if any(_token_matches_any(val, skill.languages) for val in languages):
        return True
    if any(_token_matches_any(val, skill.frameworks) for val in frameworks):
        return True
    if any(_token_matches_any(val, skill.build_tools) for val in build_tools):
        return True
    return False


def _match_skill_from_files(skill: TechSkill, file_paths: Sequence[str]) -> bool:
    if not file_paths:
        return False
    marker_set = {m.lower() for m in skill.marker_files}
    ext_tuple = tuple(e.lower() for e in skill.file_extensions)
    for fp in file_paths:
        norm = str(fp or "").replace("\\", "/").strip().lower()
        if not norm:
            continue
        base = os.path.basename(norm)
        if base in marker_set:
            return True
        if ext_tuple and norm.endswith(ext_tuple):
            return True
    return False


def _match_skill_from_task(skill: TechSkill, task_description: str) -> bool:
    text = (task_description or "").strip().lower()
    if not text:
        return False
    # Check explicit language keywords (with word boundary, avoiding false positives on English "go")
    for kw in skill.task_keywords:
        if re.search(rf"(?<![a-z0-9]){re.escape(kw.lower())}(?![a-z0-9])", text):
            return True
    if skill.skill_id == "go":
        if re.search(
            r"\bgo\s+\d+\.\d+|\bin\s+go\b|\bgo\s+(?:rest\s+)?(?:api|service|server|cli|project|app)\b",
            text,
        ):
            return True
    return False


def detect_tech_skills(
    *,
    tech_context: Optional[Dict[str, Any]] = None,
    bootstrap_config: Optional[Dict[str, Any]] = None,
    task_description: str = "",
    files: Optional[Iterable[str]] = None,
) -> List[TechSkill]:
    """Detect all applicable language/framework ``TechSkill`` modules for the active task."""
    languages = _normalize_values(
        tech_context, ("language", "primary_language", "languages")
    ) | _normalize_values(bootstrap_config, ("language", "primary_language"))
    frameworks = _normalize_values(
        tech_context, ("framework", "frameworks", "primary_framework")
    ) | _normalize_values(bootstrap_config, ("framework", "primary_framework"))
    build_tools = _normalize_values(
        tech_context, ("build_tool", "build_tools", "test_framework")
    ) | _normalize_values(bootstrap_config, ("build_tool", "build_system"))

    file_list = [str(fp) for fp in (files or ()) if fp]
    has_structured_meta = bool(languages or frameworks or build_tools)

    matched: List[TechSkill] = []
    seen_ids: Set[str] = set()

    def _add(skill: TechSkill) -> None:
        if skill.skill_id not in seen_ids:
            seen_ids.add(skill.skill_id)
            matched.append(skill)

    # 1. Primary signal: structured tech_context / bootstrap_config
    if has_structured_meta:
        for skill in ALL_TECH_SKILLS:
            if _match_skill_from_metadata(
                skill, languages=languages, frameworks=frameworks, build_tools=build_tools
            ):
                _add(skill)

    # 2. Secondary signal: staged / workspace files (always helpful for polyglot or unbootstrapped repos)
    if file_list and not matched:
        for skill in ALL_TECH_SKILLS:
            if _match_skill_from_files(skill, file_list):
                _add(skill)

    # 3. Fallback signal: explicit language/framework mentions in task prompt
    if task_description and not matched:
        for skill in ALL_TECH_SKILLS:
            if _match_skill_from_task(skill, task_description):
                _add(skill)

    return matched


def has_detected_skill(
    skill_id: str,
    *,
    tech_context: Optional[Dict[str, Any]] = None,
    bootstrap_config: Optional[Dict[str, Any]] = None,
    task_description: str = "",
    files: Optional[Iterable[str]] = None,
) -> bool:
    """Return True if ``skill_id`` is among the detected skills."""
    detected = detect_tech_skills(
        tech_context=tech_context,
        bootstrap_config=bootstrap_config,
        task_description=task_description,
        files=files,
    )
    return any(s.skill_id == skill_id for s in detected)


def render_skill_instructions(
    role: str,
    *,
    tech_context: Optional[Dict[str, Any]] = None,
    bootstrap_config: Optional[Dict[str, Any]] = None,
    task_description: str = "",
    files: Optional[Iterable[str]] = None,
) -> str:
    """Render a compact ``[Detected Stack Guidance]`` section for ``role`` from matched skills."""
    skills = detect_tech_skills(
        tech_context=tech_context,
        bootstrap_config=bootstrap_config,
        task_description=task_description,
        files=files,
    )
    if not skills:
        return ""

    blocks: List[str] = []
    names: List[str] = []
    for skill in skills:
        text = skill.instruction_for(role)
        if text:
            names.append(skill.display_name)
            blocks.append(f"[{skill.display_name} Guidance]\n{text}")

    if not blocks:
        return ""

    header = f"DETECTED STACK GUIDANCE ({', '.join(names)}):"
    return f"{header}\n" + "\n\n".join(blocks)
