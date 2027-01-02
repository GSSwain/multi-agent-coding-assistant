"""Load and save tasks as JSON."""

from __future__ import annotations

import json
from pathlib import Path

from todo.model import Task


class Store:
    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> list[Task]:
        """Return the tasks in the order they were added."""
        if not self.path.exists():
            return []
        rows = json.loads(self.path.read_text(encoding="utf-8"))
        return [
            Task(id=row["id"], title=row["title"], priority=row.get("priority", "normal"))
            for row in rows
        ]

    def save(self, tasks: list[Task]) -> None:
        rows = [{"id": t.id, "title": t.title, "priority": t.priority} for t in tasks]
        self.path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    def add(self, title: str, priority: str = "normal") -> Task:
        tasks = self.load()
        next_id = max((t.id for t in tasks), default=0) + 1
        task = Task(id=next_id, title=title, priority=priority)
        self.save([*tasks, task])
        return task
