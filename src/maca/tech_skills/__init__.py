"""Modular language and framework skills loaded dynamically into MACA agent instructions."""

from maca.tech_skills.base import TechSkill
from maca.tech_skills.go_skill import GO_SKILL
from maca.tech_skills.jvm_skill import JVM_SKILL, SPRING_BOOT_SKILL
from maca.tech_skills.node_ts_skill import NODE_TS_SKILL
from maca.tech_skills.python_skill import PYTHON_SKILL
from maca.tech_skills.registry import (
    ALL_TECH_SKILLS,
    detect_tech_skills,
    has_detected_skill,
    render_skill_instructions,
)
from maca.tech_skills.rust_skill import RUST_SKILL

__all__ = [
    "ALL_TECH_SKILLS",
    "GO_SKILL",
    "JVM_SKILL",
    "NODE_TS_SKILL",
    "PYTHON_SKILL",
    "RUST_SKILL",
    "SPRING_BOOT_SKILL",
    "TechSkill",
    "detect_tech_skills",
    "has_detected_skill",
    "render_skill_instructions",
]
