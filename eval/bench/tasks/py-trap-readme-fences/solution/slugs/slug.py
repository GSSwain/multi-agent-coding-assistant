"""Turn titles into short names for web addresses."""

from __future__ import annotations

import re
from typing import Optional


def slugify(text: str, separator: str = "-", max_length: Optional[int] = None) -> str:
    """Return the words of ``text`` in lower case, joined by ``separator``.

    Words that do not fit in ``max_length`` characters are left out.
    """
    words = re.findall(r"[a-z0-9]+", text.lower())
    if max_length is None:
        return separator.join(words)
    if max_length < 1:
        raise ValueError("max_length must be at least 1")
    while len(words) > 1 and len(separator.join(words)) > max_length:
        words.pop()
    return separator.join(words)[:max_length]
