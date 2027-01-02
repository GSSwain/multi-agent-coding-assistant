"""Stock levels of a small shop."""

from __future__ import annotations

# Items with this many left, or fewer, need to be ordered.
LOW_STOCK = 5


def needs_order(count: int) -> bool:
    """Return whether more of an item should be ordered."""
    return count <= LOW_STOCK


def describe(name: str, count: int) -> str:
    """Describe an item's stock level in one line."""
    return f"{name}: {count} left"
