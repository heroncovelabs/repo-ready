"""Deterministic exponentially weighted moving average (EWMA) smoothing.

For a sequence ``x_0, x_1, ..., x_{n-1}`` and smoothing factor ``alpha`` in
``(0, 1]`` the smoothed series ``s`` is defined as::

    s_0 = x_0
    s_t = alpha * x_t + (1 - alpha) * s_{t-1}   for t >= 1

The computation is a pure left-to-right fold, so identical inputs always
produce identical outputs.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from numbers import Real

__all__ = ["ewma", "ewma_last"]


def _validate_alpha(alpha: object) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, Real):
        raise TypeError("alpha must be a real number")
    value = float(alpha)
    if not math.isfinite(value) or not (0.0 < value <= 1.0):
        raise ValueError("alpha must be finite and satisfy 0 < alpha <= 1")
    return value


def _validate_values(values: Iterable[object]) -> list[float]:
    result: list[float] = []
    for index, item in enumerate(values):
        if isinstance(item, bool) or not isinstance(item, Real):
            raise TypeError(f"value at index {index} must be a real number")
        number = float(item)
        if not math.isfinite(number):
            raise ValueError(f"value at index {index} must be finite")
        result.append(number)
    return result


def ewma(values: Iterable[float], alpha: float) -> list[float]:
    """Return the EWMA-smoothed series for ``values``.

    The result has the same length as ``values``. An empty input yields an
    empty list.

    Raises:
        TypeError: if ``alpha`` or any value is not a real number (bools are
            rejected), or if ``values`` is not iterable.
        ValueError: if ``alpha`` is not in ``(0, 1]`` or is not finite, or if
            any value is NaN or infinite.
    """
    smoothing = _validate_alpha(alpha)
    data = _validate_values(values)
    if not data:
        return []

    smoothed: list[float] = [data[0]]
    previous = data[0]
    for number in data[1:]:
        previous = smoothing * number + (1.0 - smoothing) * previous
        smoothed.append(previous)
    return smoothed


def ewma_last(values: Iterable[float], alpha: float) -> float:
    """Return the final EWMA value of ``values``.

    Raises:
        ValueError: if ``values`` is empty, in addition to the errors raised
            by :func:`ewma`.
    """
    smoothed = ewma(values, alpha)
    if not smoothed:
        raise ValueError("values must not be empty")
    return smoothed[-1]
