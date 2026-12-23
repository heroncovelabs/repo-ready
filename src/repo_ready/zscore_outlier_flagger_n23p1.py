"""Population mean, standard deviation and z-score outlier flags for numeric series.

Pure standard library.  All functions take any iterable of real numbers
(``int`` or ``float``, not ``bool``) and raise :class:`ValueError` for
malformed input: an empty series, a non-numeric or boolean value, a NaN or
infinite value, or a non-positive / non-finite outlier threshold.

- :func:`population_mean` and :func:`population_stdev` use the population
  (divide by ``n``) definitions.  Sums are computed with :func:`math.fsum`
  so results do not depend on floating-point accumulation order.
- A zero-variance series (every value equal) has standard deviation ``0.0``
  exactly and every z-score is ``0.0``; nothing is flagged.  No division by
  zero occurs.
- :func:`flag_zscore_outliers` returns one :class:`ZScoreFlag` per input value,
  in input order.  A value is an outlier when ``abs(z_score) > threshold``
  (strictly greater), so a value exactly at the threshold is not flagged.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "DEFAULT_THRESHOLD",
    "SeriesStats",
    "ZScoreFlag",
    "flag_zscore_outliers",
    "population_mean",
    "population_stdev",
    "series_stats",
]

#: Default absolute z-score above which a value is flagged as an outlier.
DEFAULT_THRESHOLD = 3.0


@dataclass(frozen=True)
class SeriesStats:
    """Count, population mean and population standard deviation of a series."""

    count: int
    mean: float
    stdev: float


@dataclass(frozen=True)
class ZScoreFlag:
    """The z-score assessment of one value; ``index`` is its input position."""

    index: int
    value: float
    z_score: float
    is_outlier: bool


def _to_floats(values: Iterable[object]) -> list[float]:
    numbers: list[float] = []
    for position, raw in enumerate(values):
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"value at position {position} is not a number: {raw!r}")
        number = float(raw)
        if not math.isfinite(number):
            raise ValueError(f"value at position {position} is not finite: {raw!r}")
        numbers.append(number)
    if not numbers:
        raise ValueError("series must contain at least one value")
    return numbers


def _validate_threshold(threshold: object) -> float:
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError(f"threshold must be a number, got {threshold!r}")
    value = float(threshold)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"threshold must be a positive finite number, got {threshold!r}")
    return value


def _mean(numbers: list[float]) -> float:
    if min(numbers) == max(numbers):
        return numbers[0]
    return math.fsum(numbers) / len(numbers)


def _stdev(numbers: list[float], mean: float) -> float:
    if min(numbers) == max(numbers):
        return 0.0
    variance = math.fsum((x - mean) ** 2 for x in numbers) / len(numbers)
    return math.sqrt(variance)


def population_mean(values: Iterable[object]) -> float:
    """Return the population mean of ``values``.

    Raises :class:`ValueError` for an empty or malformed series.
    """
    return _mean(_to_floats(values))


def population_stdev(values: Iterable[object]) -> float:
    """Return the population standard deviation of ``values``.

    A zero-variance series returns ``0.0``.  Raises :class:`ValueError` for an
    empty or malformed series.
    """
    numbers = _to_floats(values)
    return _stdev(numbers, _mean(numbers))


def series_stats(values: Iterable[object]) -> SeriesStats:
    """Return the count, population mean and population standard deviation."""
    numbers = _to_floats(values)
    mean = _mean(numbers)
    return SeriesStats(count=len(numbers), mean=mean, stdev=_stdev(numbers, mean))


def flag_zscore_outliers(
    values: Iterable[object], *, threshold: float = DEFAULT_THRESHOLD
) -> list[ZScoreFlag]:
    """Return a z-score flag for each value, in input order.

    A value is an outlier when ``abs(z_score) > threshold``.  When the series
    has zero variance every z-score is ``0.0`` and no value is flagged.

    Raises :class:`ValueError` for an empty or malformed series, or when
    ``threshold`` is not a positive finite number.
    """
    limit = _validate_threshold(threshold)
    numbers = _to_floats(values)
    mean = _mean(numbers)
    stdev = _stdev(numbers, mean)
    flags: list[ZScoreFlag] = []
    for index, number in enumerate(numbers):
        z_score = 0.0 if stdev == 0.0 else (number - mean) / stdev
        flags.append(
            ZScoreFlag(
                index=index,
                value=number,
                z_score=z_score,
                is_outlier=abs(z_score) > limit,
            )
        )
    return flags
