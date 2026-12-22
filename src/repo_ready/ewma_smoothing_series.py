"""Deterministic exponentially weighted moving averages (EWMA).

``ewma(values, alpha)`` returns a list the same length as ``values`` where the
first element equals the first input and each subsequent element is::

    s[0] = x[0]
    s[t] = alpha * x[t] + (1 - alpha) * s[t - 1]

``alpha`` must be a real number in the half-open interval (0, 1].  Invalid
arguments raise ``TypeError`` (wrong type) or ``ValueError`` (out-of-range or
non-finite values); exception messages never echo the offending input.
"""

from __future__ import annotations

import math
from collections.abc import Iterable


def _validate_alpha(alpha: object) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise TypeError("alpha must be a real number")
    value = float(alpha)
    if not math.isfinite(value) or not 0.0 < value <= 1.0:
        raise ValueError("alpha must be in the interval (0, 1]")
    return value


def _validate_value(index: int, item: object) -> float:
    if isinstance(item, bool) or not isinstance(item, (int, float)):
        raise TypeError(f"value at index {index} must be a real number")
    value = float(item)
    if not math.isfinite(value):
        raise ValueError(f"value at index {index} must be finite")
    return value


def ewma(values: Iterable[float], alpha: float) -> list[float]:
    """Return the exponentially weighted moving average of ``values``.

    An empty input yields an empty list.  The output is fully determined by the
    input order and ``alpha``.
    """
    weight = _validate_alpha(alpha)
    result: list[float] = []
    smoothed: float | None = None
    for index, item in enumerate(values):
        value = _validate_value(index, item)
        smoothed = value if smoothed is None else weight * value + (1.0 - weight) * smoothed
        result.append(smoothed)
    return result
