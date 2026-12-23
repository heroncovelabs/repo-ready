"""Exponentially weighted moving averages over numeric sequences.

The recurrence is seeded with the first observation and then follows
``s[i] = alpha * x[i] + (1 - alpha) * s[i - 1]``.  ``alpha`` must lie in the
half-open interval ``(0, 1]``; ``alpha == 1`` reproduces the input unchanged.
Results are plain floats computed in input order, so identical inputs always
yield identical outputs.

Booleans are rejected even though they are ``int`` subclasses, and NaN or
infinite values are rejected so a single bad sample cannot poison the series.
"""

from __future__ import annotations

import math
from collections.abc import Iterable


def ewma(values: Iterable[int | float], alpha: float) -> list[float]:
    """Return the exponentially weighted moving average of ``values``.

    An empty input yields an empty list.  Raises ``TypeError`` when ``alpha``
    or an element is not an ``int``/``float`` (or is a ``bool``) and
    ``ValueError`` when ``alpha`` is outside ``(0, 1]`` or any number is not
    finite.
    """
    weight = _validate_alpha(alpha)
    smoothed: list[float] = []
    for index, value in enumerate(values):
        sample = _validate_value(value, index)
        if smoothed:
            sample = weight * sample + (1.0 - weight) * smoothed[-1]
        smoothed.append(sample)
    return smoothed


def ewma_last(values: Iterable[int | float], alpha: float) -> float:
    """Return the final smoothed value of ``values``.

    Raises ``ValueError`` when ``values`` is empty, otherwise validates
    exactly like :func:`ewma`.
    """
    smoothed = ewma(values, alpha)
    if not smoothed:
        raise ValueError("values must not be empty")
    return smoothed[-1]


def _validate_alpha(alpha: object) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise TypeError(f"alpha must be an int or float, got {type(alpha).__name__}")
    weight = float(alpha)
    if not math.isfinite(weight):
        raise ValueError("alpha must be finite")
    if not 0.0 < weight <= 1.0:
        raise ValueError(f"alpha must be in (0, 1], got {weight!r}")
    return weight


def _validate_value(value: object, index: int) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"values[{index}] must be an int or float, got {type(value).__name__}"
        )
    sample = float(value)
    if not math.isfinite(sample):
        raise ValueError(f"values[{index}] must be finite")
    return sample
