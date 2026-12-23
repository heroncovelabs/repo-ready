"""Deterministic exponentially weighted moving averages (EWMA).

Pure standard library.  :func:`ewma` smooths a numeric sequence ``x`` with a
smoothing factor ``alpha`` in the half-open interval ``(0, 1]``::

    s[0] = x[0]
    s[t] = alpha * x[t] + (1 - alpha) * s[t - 1]     for t >= 1

``alpha == 1`` reproduces the input exactly; smaller values weight the history
more heavily.  The result has the same length as the input and an empty input
yields an empty list.

Invalid input is rejected explicitly: ``alpha`` must be a real number (not a
``bool``) within ``(0, 1]``, and every value must be a finite real number (not a
``bool``).
"""

from __future__ import annotations

import math
from collections.abc import Iterable

__all__ = ["ewma"]


def _validate_alpha(alpha: object) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise TypeError(f"alpha must be a real number, got {alpha!r}")
    value = float(alpha)
    if math.isnan(value) or not 0.0 < value <= 1.0:
        raise ValueError(f"alpha must be in (0, 1], got {alpha!r}")
    return value


def _validate_value(index: int, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"value at index {index} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"value at index {index} must be finite, got {value!r}")
    return number


def ewma(values: Iterable[float], alpha: float) -> list[float]:
    """Return the exponentially weighted moving average of ``values``.

    The first output equals the first value; each later output is
    ``alpha * value + (1 - alpha) * previous_output``.  The output has one
    entry per input value, and an empty input returns ``[]``.

    Raises :class:`TypeError` when ``alpha`` or a value is not a real number
    (``bool`` is rejected), and :class:`ValueError` when ``alpha`` is not in
    ``(0, 1]`` or a value is not finite.
    """
    factor = _validate_alpha(alpha)
    numbers = [_validate_value(i, v) for i, v in enumerate(values)]
    if not numbers:
        return []
    smoothed = [numbers[0]]
    for number in numbers[1:]:
        smoothed.append(factor * number + (1.0 - factor) * smoothed[-1])
    return smoothed
