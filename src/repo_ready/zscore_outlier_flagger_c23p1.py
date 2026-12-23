"""Population mean, standard deviation and z-score outlier flags.

Zero-variance series have no outliers: every z-score is ``0.0``.
Only the Python standard library is used.
"""

from __future__ import annotations

import math
from typing import Sequence

__all__ = ["mean", "population_std", "zscores", "flag_outliers"]


def _validate(values: Sequence[float]) -> list[float]:
    if isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
        raise TypeError("values must be a sequence of numbers")
    out: list[float] = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TypeError(f"non-numeric value: {v!r}")
        if not math.isfinite(v):
            raise ValueError(f"non-finite value: {v!r}")
        out.append(float(v))
    if not out:
        raise ValueError("values must not be empty")
    return out


def mean(values: Sequence[float]) -> float:
    """Return the arithmetic mean."""
    data = _validate(values)
    return math.fsum(data) / len(data)


def population_std(values: Sequence[float]) -> float:
    """Return the population standard deviation (divisor N)."""
    data = _validate(values)
    if all(x == data[0] for x in data):
        return 0.0
    mu = math.fsum(data) / len(data)
    return math.sqrt(math.fsum((x - mu) ** 2 for x in data) / len(data))


def zscores(values: Sequence[float]) -> list[float]:
    """Return z-scores; all ``0.0`` when the standard deviation is zero."""
    data = _validate(values)
    if all(x == data[0] for x in data):
        return [0.0] * len(data)
    mu = math.fsum(data) / len(data)
    sd = math.sqrt(math.fsum((x - mu) ** 2 for x in data) / len(data))
    if sd == 0.0:
        return [0.0] * len(data)
    return [(x - mu) / sd for x in data]


def flag_outliers(values: Sequence[float], threshold: float = 3.0) -> list[bool]:
    """Flag items whose absolute z-score exceeds ``threshold``."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError("threshold must be a number")
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be a positive finite number")
    return [abs(z) > threshold for z in zscores(values)]
