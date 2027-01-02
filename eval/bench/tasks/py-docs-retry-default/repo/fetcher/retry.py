"""Call a function again when the connection fails."""

from __future__ import annotations

import time
from typing import Callable, TypeVar

T = TypeVar("T")

DEFAULT_ATTEMPTS = 3
DEFAULT_DELAY = 0.5


def retry(
    call: Callable[[], T], attempts: int = DEFAULT_ATTEMPTS, delay: float = DEFAULT_DELAY
) -> T:
    """Return the result of ``call``, trying up to ``attempts`` times in total."""
    if attempts < 1:
        raise ValueError("attempts must be at least 1")
    for _ in range(attempts - 1):
        try:
            return call()
        except ConnectionError:
            time.sleep(delay)
    return call()
