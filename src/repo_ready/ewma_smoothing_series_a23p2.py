"""Deterministic exponentially weighted moving averages (EWMA) over numeric series.

Pure standard library.  :func:`ewma` takes an iterable of finite real numbers
and a smoothing factor ``alpha`` with ``0 < alpha <= 1`` and returns the
smoothed series of the same length, where:

- ``s[0] = x[0]``;
- ``s[t] = alpha * x[t] + (1 - alpha) * s[t - 1]`` for ``t >= 1``.

``alpha == 1`` reproduces the input exactly; smaller values weight history
more heavily.  An empty input yields an empty list.

Invalid input raises :class:`TypeError` when a value has the wrong type
(booleans, strings and other non-numbers are rejected) and
:class:`ValueError` when a number is out of range (``alpha`` outside
``(0, 1]``, or a NaN or infinite value).
"""

from __future__ import annotations

import math
from collections.abc import Iterable

__all__ = ["ewma"]


def _is_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_alpha(alpha: object) -> float:
    if not _is_real(alpha):
        raise TypeError(f"alpha must be a real number, got {alpha!r}")
    value = float(alpha)  # type: ignore[arg-type]
    if not math.isfinite(value) or not 0.0 < value <= 1.0:
        raise ValueError(f"alpha must satisfy 0 < alpha <= 1, got {alpha!r}")
    return value


def _validate_values(values: Iterable[object]) -> list[float]:
    checked: list[float] = []
    for index, value in enumerate(values):
        if not _is_real(value):
            raise TypeError(f"values[{index}] must be a real number, got {value!r}")
        number = float(value)  # type: ignore[arg-type]
        if not math.isfinite(number):
            raise ValueError(f"values[{index}] must be finite, got {value!r}")
        checked.append(number)
    return checked


def ewma(values: Iterable[float], alpha: float) -> list[float]:
    """Return the exponentially weighted moving average of ``values``.

    The result has the same length as the input.  Raises :class:`TypeError`
    for non-numeric values or alpha, and :class:`ValueError` when ``alpha``
    is not in ``(0, 1]`` or a value is NaN or infinite.
    """
    factor = _validate_alpha(alpha)
    series = _validate_values(values)
    if not series:
        return []
    smoothed = [series[0]]
    for current in series[1:]:
        smoothed.append(factor * current + (1.0 - factor) * smoothed[-1])
    return smoothed
