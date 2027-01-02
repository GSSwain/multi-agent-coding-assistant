"""Stock levels of a small shop."""

from __future__ import annotations

# Items with this many left, or fewer, need to be ordered.
LOW_STOCK = 8


def needs_order(count: int) -> bool:
    """Return whether more of an item should be ordered."""
    return count <= LOW_STOCK


def describe(name: str, count: int) -> str:
    """Describe an item's stock level in one line."""
    if count < 0:
        raise ValueError("count must not be negative")
    if count == 0:
        return f"{name}: sold out"
    note = " (order soon)" if needs_order(count) else ""
    return f"{name}: {count} left{note}"
