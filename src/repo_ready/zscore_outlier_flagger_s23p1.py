"""Population mean, standard deviation and z-score outlier flags.

Zero-variance series have a z-score of ``0.0`` for every value, so nothing is
flagged.  Booleans, NaN and infinities are rejected with ``ValueError`` or
``TypeError``.  Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

__all__ = ["population_mean", "population_std", "z_scores", "flag_outliers"]


def _validate(values: Iterable[float]) -> list[float]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise TypeError("values must be an iterable of numbers")
    out: list[float] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise TypeError(f"non-numeric value: {item!r}")
        number = float(item)
        if not math.isfinite(number):
            raise ValueError(f"non-finite value: {item!r}")
        out.append(number)
    if not out:
        raise ValueError("values must not be empty")
    return out


def population_mean(values: Iterable[float]) -> float:
    """Return the arithmetic mean of ``values``."""
    data = _validate(values)
    if all(x == data[0] for x in data):
        return data[0]
    return math.fsum(data) / len(data)


def population_std(values: Iterable[float]) -> float:
    """Return the population standard deviation (divisor N)."""
    data = _validate(values)
    if all(x == data[0] for x in data):
        return 0.0
    mean = math.fsum(data) / len(data)
    return math.sqrt(math.fsum((x - mean) ** 2 for x in data) / len(data))


def z_scores(values: Iterable[float]) -> list[float]:
    """Return z-scores; all ``0.0`` when the standard deviation is zero."""
    data = _validate(values)
    mean = population_mean(data)
    std = population_std(data)
    if std == 0.0:
        return [0.0 for _ in data]
    return [(x - mean) / std for x in data]


def flag_outliers(values: Sequence[float], threshold: float = 3.0) -> list[bool]:
    """Flag values whose absolute z-score is strictly above ``threshold``."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError("threshold must be a number")
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and non-negative")
    return [abs(z) > threshold for z in z_scores(values)]
