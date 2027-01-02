"""Summaries of test scores."""

from __future__ import annotations

from typing import Sequence

PASS_MARK = 50.0


def average(scores: Sequence[float]) -> float:
    """Return the mean score, or 0.0 if there are none."""
    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def pass_rate(scores: Sequence[float]) -> float:
    """Return the share of scores that reach the pass mark, from 0 to 1."""
    return sum(score >= PASS_MARK for score in scores) / len(scores)


def summary(scores: Sequence[float]) -> str:
    """Describe the scores in one line."""
    if not scores:
        return "No scores"
    return f"{len(scores)} scores, average {average(scores):.1f}, {pass_rate(scores):.0%} passed"
