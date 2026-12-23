"""Summarize a collection of numeric scores."""

from __future__ import annotations

import math
from numbers import Real
from typing import Iterable


def summarize_scores(values: Iterable[float]) -> dict[str, float | int | None]:
    """Return count, min, max and mean of ``values``.

    Empty input gives ``None`` for min, max and mean. NaN or infinite values
    raise ValueError; non-numeric values raise TypeError.
    """
    scores: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"score must be a real number, got {value!r}")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"score must be finite, got {value!r}")
        scores.append(number)
    if not scores:
        return {"count": 0, "min": None, "max": None, "mean": None}
    return {
        "count": len(scores),
        "min": min(scores),
        "max": max(scores),
        "mean": math.fsum(scores) / len(scores),
    }
