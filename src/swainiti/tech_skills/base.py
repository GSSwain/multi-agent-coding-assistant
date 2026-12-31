"""Base schema for modular language and framework skill modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass(frozen=True)
class TechSkill:
    """Self-contained language, framework, or build-tool skill loaded dynamically into agents."""

    skill_id: str
    display_name: str
    languages: Tuple[str, ...] = ()
    frameworks: Tuple[str, ...] = ()
    build_tools: Tuple[str, ...] = ()
    file_extensions: Tuple[str, ...] = ()
    marker_files: Tuple[str, ...] = ()
    task_keywords: Tuple[str, ...] = ()
    role_instructions: Dict[str, str] = field(default_factory=dict)

    def instruction_for(self, role: str) -> str:
        """Return role-specific guidance text for ``role`` (empty string if none)."""
        return (self.role_instructions.get(role) or "").strip()
