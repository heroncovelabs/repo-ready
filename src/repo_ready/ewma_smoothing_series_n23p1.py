"""Deterministic exponentially weighted moving averages (EWMA).

``ewma`` smooths a numeric series with the recurrence::

    s[0] = x[0]                          (or ``initial`` when given)
    s[i] = alpha * x[i] + (1 - alpha) * s[i - 1]

``alpha`` must lie strictly in ``(0, 1]``: ``alpha == 1`` reproduces the input
unchanged, while values close to ``0`` smooth heavily.  ``ewma_last`` returns
only the final smoothed value.

Inputs are validated explicitly: values and ``alpha`` must be finite real
numbers (``bool`` is rejected even though it subclasses ``int``), and strings
or bytes are refused as series.  The computation is a plain left-to-right loop
over floats, so identical input always yields identical output.  Only the
standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from numbers import Real

__all__ = ["ewma", "ewma_last", "validate_alpha"]


def _as_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {result!r}")
    return result


def validate_alpha(alpha: float) -> float:
    """Return ``alpha`` as a float, raising if it is not a real number in ``(0, 1]``."""
    value = _as_finite_float(alpha, "alpha")
    if not 0.0 < value <= 1.0:
        raise ValueError(f"alpha must be in (0, 1], got {value!r}")
    return value


def ewma(values: Iterable[float], alpha: float, *, initial: float | None = None) -> list[float]:
    """Return the exponentially weighted moving average of ``values``.

    The result has one entry per input value.  Without ``initial`` the first
    output equals the first value; with ``initial`` the first output is
    ``alpha * x[0] + (1 - alpha) * initial``.  An empty series yields ``[]``.

    Raises ``TypeError`` for non-iterable or string inputs and non-real
    elements, and ``ValueError`` for non-finite numbers or ``alpha`` outside
    ``(0, 1]``.
    """
    weight = validate_alpha(alpha)
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Iterable):
        raise TypeError(f"values must be an iterable of numbers, got {type(values).__name__}")
    series = [_as_finite_float(value, f"values[{index}]") for index, value in enumerate(values)]
    state = None if initial is None else _as_finite_float(initial, "initial")

    smoothed: list[float] = []
    for value in series:
        state = value if state is None else weight * value + (1.0 - weight) * state
        smoothed.append(state)
    return smoothed


def ewma_last(values: Iterable[float], alpha: float, *, initial: float | None = None) -> float:
    """Return the final EWMA value of ``values``; raises ``ValueError`` if empty."""
    smoothed = ewma(values, alpha, initial=initial)
    if not smoothed:
        raise ValueError("values must contain at least one number")
    return smoothed[-1]
