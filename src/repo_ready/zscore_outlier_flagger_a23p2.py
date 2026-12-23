"""Population mean, standard deviation and z-score outlier flags for numeric series.

Pure standard library.  All functions take a finite numeric series (``int`` or
``float``; ``bool`` is rejected) and validate it before computing:

- :func:`mean` and :func:`population_stdev` use the population definitions
  (divide by ``n``, not ``n - 1``).
- :func:`z_scores` returns ``(x - mean) / stdev`` for every value.  A
  zero-variance series (every value equal) has no meaningful z-score, so every
  z-score is reported as ``0.0`` and nothing is flagged.
- :func:`flag_outliers` flags a value when ``abs(z) > threshold`` (strict, so a
  value exactly at the threshold is not an outlier).
- :func:`summarize` bundles the statistics and the flagged indices.

Malformed input raises :class:`TypeError` (wrong element type) or
:class:`ValueError` (empty, non-finite, or invalid threshold).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "DEFAULT_THRESHOLD",
    "OutlierFlag",
    "SeriesSummary",
    "flag_outliers",
    "mean",
    "population_stdev",
    "summarize",
    "z_scores",
]

#: Default ``abs(z)`` above which a value is flagged as an outlier.
DEFAULT_THRESHOLD = 3.0


@dataclass(frozen=True)
class OutlierFlag:
    """The z-score assessment of one value in a series."""

    index: int
    value: float
    z_score: float
    is_outlier: bool


@dataclass(frozen=True)
class SeriesSummary:
    """Population statistics of a series and the indices flagged as outliers."""

    count: int
    mean: float
    stdev: float
    zero_variance: bool
    outlier_indices: tuple[int, ...]


def _validate_values(values: Iterable[object]) -> list[float]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise TypeError(f"values must be an iterable of numbers, got {type(values).__name__}")
    result: list[float] = []
    for position, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"values[{position}] must be a number, got {value!r}")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"values[{position}] must be finite, got {value!r}")
        result.append(number)
    if not result:
        raise ValueError("values must not be empty")
    return result


def _validate_threshold(threshold: object) -> float:
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError(f"threshold must be a number, got {threshold!r}")
    number = float(threshold)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"threshold must be a positive finite number, got {threshold!r}")
    return number


def _is_zero_variance(numbers: list[float]) -> bool:
    first = numbers[0]
    return all(value == first for value in numbers)


def _mean(numbers: list[float]) -> float:
    return math.fsum(numbers) / len(numbers)


def _stdev(numbers: list[float]) -> float:
    if _is_zero_variance(numbers):
        return 0.0
    centre = _mean(numbers)
    return math.sqrt(math.fsum((value - centre) ** 2 for value in numbers) / len(numbers))


def mean(values: Iterable[object]) -> float:
    """Return the population mean of ``values``."""
    return _mean(_validate_values(values))


def population_stdev(values: Iterable[object]) -> float:
    """Return the population standard deviation of ``values`` (``0.0`` when all are equal)."""
    return _stdev(_validate_values(values))


def z_scores(values: Iterable[object]) -> list[float]:
    """Return the z-score of every value; all ``0.0`` when the series has zero variance."""
    numbers = _validate_values(values)
    if _is_zero_variance(numbers):
        return [0.0] * len(numbers)
    centre = _mean(numbers)
    spread = _stdev(numbers)
    return [(value - centre) / spread for value in numbers]


def flag_outliers(
    values: Iterable[object], threshold: float = DEFAULT_THRESHOLD
) -> list[OutlierFlag]:
    """Return one :class:`OutlierFlag` per value, in input order.

    A value is an outlier when ``abs(z_score) > threshold``.
    """
    limit = _validate_threshold(threshold)
    numbers = _validate_values(values)
    scores = z_scores(numbers)
    return [
        OutlierFlag(index=i, value=value, z_score=score, is_outlier=abs(score) > limit)
        for i, (value, score) in enumerate(zip(numbers, scores))
    ]


def summarize(
    values: Iterable[object], threshold: float = DEFAULT_THRESHOLD
) -> SeriesSummary:
    """Return the population statistics of ``values`` and the flagged indices."""
    limit = _validate_threshold(threshold)
    numbers = _validate_values(values)
    scores = z_scores(numbers)
    outliers = tuple(i for i, score in enumerate(scores) if abs(score) > limit)
    return SeriesSummary(
        count=len(numbers),
        mean=_mean(numbers),
        stdev=_stdev(numbers),
        zero_variance=_is_zero_variance(numbers),
        outlier_indices=outliers,
    )
