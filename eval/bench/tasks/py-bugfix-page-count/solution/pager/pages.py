"""Split results into numbered pages, starting at 1."""

from __future__ import annotations


def page_count(total_items: int, page_size: int) -> int:
    """Return how many pages are needed to show every item. No items still need one page."""
    if page_size < 1:
        raise ValueError("page_size must be at least 1")
    return max(1, (total_items + page_size - 1) // page_size)


def page_items(items: list[str], page: int, page_size: int) -> list[str]:
    """Return the items on one page. Raises ``ValueError`` if the page does not exist."""
    if page < 1 or page > page_count(len(items), page_size):
        raise ValueError(f"page {page} does not exist")
    start = (page - 1) * page_size
    return items[start : start + page_size]
