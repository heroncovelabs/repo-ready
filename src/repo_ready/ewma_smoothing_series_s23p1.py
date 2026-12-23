"""Deterministic exponentially weighted moving averages with strict alpha."""

from __future__ import annotations

import math
from collections.abc import Iterable


def _check_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def validate_alpha(alpha: float) -> float:
    """Return alpha as float; require 0 < alpha <= 1."""
    a = _check_number(alpha, "alpha")
    if not 0.0 < a <= 1.0:
        raise ValueError("alpha must be in the interval (0, 1]")
    return a


def ewma_series(values: Iterable[float], alpha: float) -> list[float]:
    """Return EWMA series: s0 = x0, s_t = alpha*x_t + (1-alpha)*s_(t-1)."""
    a = validate_alpha(alpha)
    if isinstance(values, (str, bytes)):
        raise TypeError("values must be an iterable of numbers")
    out: list[float] = []
    prev = 0.0
    for i, raw in enumerate(values):
        x = _check_number(raw, f"values[{i}]")
        prev = x if not out else a * x + (1.0 - a) * prev
        out.append(prev)
    return out


def ewma_last(values: Iterable[float], alpha: float) -> float:
    """Return the final EWMA value; raise ValueError on empty input."""
    series = ewma_series(values, alpha)
    if not series:
        raise ValueError("values must not be empty")
    return series[-1]
