"""Turn titles into short names for web addresses."""

from __future__ import annotations

import re


def slugify(text: str, separator: str = "-") -> str:
    """Return the words of ``text`` in lower case, joined by ``separator``."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return separator.join(words)
