"""Flag outliers in a numeric series by population z-score.

Model
-----
For a series ``x`` of ``n`` values::

    mean    = sum(x) / n
    stddev  = sqrt(sum((x_i - mean) ** 2) / n)      # population, not sample
    z_i     = (x_i - mean) / stddev
    outlier = abs(z_i) > threshold

A series whose values are all equal has zero variance.  Every z-score is
then ``0.0`` and no value is flagged, instead of dividing by zero.

Inputs must be a non-empty sequence of finite ``int`` or ``float`` values;
``bool``, strings, ``None``, NaN and infinities are rejected explicitly.
Sums use :func:`math.fsum`, so results are deterministic and independent
of input order.  Only the Python standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "DEFAULT_THRESHOLD",
    "OutlierReport",
    "flag_outliers",
    "population_mean",
    "population_stddev",
    "zscores",
]

DEFAULT_THRESHOLD = 3.0


@dataclass(frozen=True)
class OutlierReport:
    """Summary statistics and per-value outlier flags for one series."""

    mean: float
    stddev: float
    threshold: float
    zscores: tuple[float, ...]
    flags: tuple[bool, ...]

    @property
    def outlier_indices(self) -> tuple[int, ...]:
        return tuple(index for index, flagged in enumerate(self.flags) if flagged)


def _is_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_series(values: object) -> tuple[float, ...]:
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise TypeError(f"values must be a sequence of numbers, got {type(values).__name__}")
    if not values:
        raise ValueError("values must not be empty")
    series: list[float] = []
    for index, value in enumerate(values):
        if not _is_real(value):
            raise TypeError(f"values[{index}] must be an int or float, got {type(value).__name__}")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"values[{index}] must be finite, got {value!r}")
        series.append(number)
    return tuple(series)


def _validate_threshold(threshold: object) -> float:
    if not _is_real(threshold):
        raise TypeError(f"threshold must be an int or float, got {type(threshold).__name__}")
    number = float(threshold)  # type: ignore[arg-type]
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"threshold must be a positive finite number, got {threshold!r}")
    return number


def _mean(series: tuple[float, ...]) -> float:
    return math.fsum(series) / len(series)


def _stddev(series: tuple[float, ...], mean: float) -> float:
    return math.sqrt(math.fsum((x - mean) ** 2 for x in series) / len(series))


def _zscores(series: tuple[float, ...], mean: float, stddev: float) -> tuple[float, ...]:
    if stddev == 0.0:
        return tuple(0.0 for _ in series)
    return tuple((x - mean) / stddev for x in series)


def population_mean(values: Sequence[float]) -> float:
    """Return the arithmetic mean of ``values``."""
    return _mean(_validate_series(values))


def population_stddev(values: Sequence[float]) -> float:
    """Return the population standard deviation of ``values``."""
    series = _validate_series(values)
    return _stddev(series, _mean(series))


def zscores(values: Sequence[float]) -> tuple[float, ...]:
    """Return the population z-score of each value; all ``0.0`` at zero variance."""
    series = _validate_series(values)
    mean = _mean(series)
    return _zscores(series, mean, _stddev(series, mean))


def flag_outliers(values: Sequence[float], threshold: float = DEFAULT_THRESHOLD) -> OutlierReport:
    """Flag each value whose absolute z-score is strictly greater than ``threshold``."""
    series = _validate_series(values)
    limit = _validate_threshold(threshold)
    mean = _mean(series)
    stddev = _stddev(series, mean)
    scores = _zscores(series, mean, stddev)
    return OutlierReport(
        mean=mean,
        stddev=stddev,
        threshold=limit,
        zscores=scores,
        flags=tuple(abs(score) > limit for score in scores),
    )
