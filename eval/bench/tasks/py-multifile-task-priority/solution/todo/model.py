"""A single task."""

from __future__ import annotations

from dataclasses import dataclass

# Most important first.
PRIORITIES = ("high", "normal", "low")


@dataclass
class Task:
    id: int
    title: str
    priority: str = "normal"

    def __post_init__(self) -> None:
        if self.priority not in PRIORITIES:
            raise ValueError(f"priority must be one of: {', '.join(PRIORITIES)}")
