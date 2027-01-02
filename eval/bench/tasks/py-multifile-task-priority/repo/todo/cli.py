"""Command line for the to-do list."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from todo.store import Store


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="todo")
    parser.add_argument("--file", type=Path, default=Path("tasks.json"))
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add", help="Add a task.")
    add.add_argument("title")
    commands.add_parser("list", help="Show all tasks.")
    args = parser.parse_args(argv)

    store = Store(args.file)
    if args.command == "add":
        task = store.add(args.title)
        print(f"Added {task.id}: {task.title}")
    else:
        for task in store.load():
            print(f"{task.id}: {task.title}")
    return 0
