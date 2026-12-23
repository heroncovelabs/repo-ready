"""Deterministic exponentially weighted moving averages (EWMA).

``ewma_series`` smooths a numeric sequence with the recurrence::

    s[0] = x[0]                                  (no ``initial`` given)
    s[0] = alpha * x[0] + (1 - alpha) * initial  (``initial`` given)
    s[t] = alpha * x[t] + (1 - alpha) * s[t - 1]

``alpha`` must lie strictly in ``(0, 1]``; ``alpha == 1`` returns the input
unchanged (as floats).  ``ewma_final`` returns only the last smoothed value.

Inputs are validated explicitly: booleans, non-numeric items, NaN and
infinities are rejected with :class:`TypeError` or :class:`ValueError` rather
than silently coerced.  The computation is a plain left-to-right loop, so the
same input always yields the same output.  Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Real

__all__ = ["ewma_final", "ewma_series", "validate_alpha"]


def _check_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {result!r}")
    return result


def validate_alpha(alpha: float) -> float:
    """Return ``alpha`` as a float, raising if it is not a real in ``(0, 1]``."""
    result = _check_real(alpha, "alpha")
    if not 0.0 < result <= 1.0:
        raise ValueError(f"alpha must be in (0, 1], got {result!r}")
    return result


def _check_values(values: Sequence[float]) -> list[float]:
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise TypeError(
            f"values must be a sequence of numbers, got {type(values).__name__}"
        )
    return [_check_real(item, f"values[{index}]") for index, item in enumerate(values)]


def ewma_series(
    values: Sequence[float], alpha: float, *, initial: float | None = None
) -> list[float]:
    """Return the EWMA of ``values`` as a new list of the same length.

    Without ``initial`` the first output equals the first input.  With
    ``initial`` it seeds the previous state, so the first output is
    ``alpha * values[0] + (1 - alpha) * initial``.  An empty sequence yields
    an empty list.
    """
    weight = validate_alpha(alpha)
    numbers = _check_values(values)
    previous = None if initial is None else _check_real(initial, "initial")
    smoothed: list[float] = []
    for number in numbers:
        if previous is None:
            current = number
        else:
            current = weight * number + (1.0 - weight) * previous
        smoothed.append(current)
        previous = current
    return smoothed


def ewma_final(
    values: Sequence[float], alpha: float, *, initial: float | None = None
) -> float:
    """Return the last EWMA value of ``values``; raise if ``values`` is empty."""
    smoothed = ewma_series(values, alpha, initial=initial)
    if not smoothed:
        raise ValueError("values must not be empty")
    return smoothed[-1]
