"""Population z-score statistics and outlier flags for numeric series.

:func:`population_mean` and :func:`population_stdev` compute the population
(divide by ``n``) mean and standard deviation of a series.  :func:`zscores`
turns each value into its z-score and :func:`flag_outliers` marks values whose
absolute z-score is strictly greater than ``threshold``.
:func:`analyze_series` bundles everything into a :class:`ZScoreReport`.

A zero-variance series (every value equal, including a single value) has a
standard deviation of ``0.0``; every z-score is then ``0.0`` and nothing is
flagged, instead of dividing by zero.

Inputs must be non-empty sequences of finite ``int``/``float`` values
(``bool`` is rejected).  Wrong types raise ``TypeError`` and bad values raise
``ValueError``.  Sums use :func:`math.fsum`, so they are correctly rounded and
do not depend on the order of the values.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

DEFAULT_THRESHOLD = 3.0


@dataclass(frozen=True)
class ZScoreReport:
    """Population statistics, z-scores and outlier flags for one series."""

    count: int
    mean: float
    stdev: float
    threshold: float
    zscores: tuple[float, ...]
    flags: tuple[bool, ...]

    @property
    def outlier_indices(self) -> tuple[int, ...]:
        """Indices of flagged values, in ascending order."""
        return tuple(index for index, flagged in enumerate(self.flags) if flagged)

    @property
    def zero_variance(self) -> bool:
        return self.stdev == 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "count": self.count,
            "mean": self.mean,
            "stdev": self.stdev,
            "threshold": self.threshold,
            "zero_variance": self.zero_variance,
            "zscores": list(self.zscores),
            "flags": list(self.flags),
            "outlier_indices": list(self.outlier_indices),
        }


def population_mean(values: Sequence[float]) -> float:
    """Return the population mean of ``values``."""
    series = _validate_series(values)
    return _mean(series)


def population_stdev(values: Sequence[float]) -> float:
    """Return the population standard deviation of ``values``."""
    series = _validate_series(values)
    return _stdev(series, _mean(series))


def zscores(values: Sequence[float]) -> list[float]:
    """Return the z-score of each value; all ``0.0`` for zero variance."""
    series = _validate_series(values)
    mean = _mean(series)
    return _zscores(series, mean, _stdev(series, mean))


def flag_outliers(values: Sequence[float], threshold: float = DEFAULT_THRESHOLD) -> list[bool]:
    """Return ``True`` for each value whose ``|z|`` is strictly above ``threshold``."""
    return list(analyze_series(values, threshold).flags)


def analyze_series(values: Sequence[float], threshold: float = DEFAULT_THRESHOLD) -> ZScoreReport:
    """Compute mean, standard deviation, z-scores and outlier flags."""
    series = _validate_series(values)
    limit = _validate_threshold(threshold)
    mean = _mean(series)
    stdev = _stdev(series, mean)
    scores = _zscores(series, mean, stdev)
    return ZScoreReport(
        count=len(series),
        mean=mean,
        stdev=stdev,
        threshold=limit,
        zscores=tuple(scores),
        flags=tuple(abs(score) > limit for score in scores),
    )


def _validate_series(values: Sequence[float]) -> list[float]:
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise TypeError("values must be a sequence of numbers")
    if not values:
        raise ValueError("values must not be empty")
    series: list[float] = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"values[{index}] must be an int or float, got {type(value).__name__}")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"values[{index}] must be finite, got {value!r}")
        series.append(number)
    return series


def _validate_threshold(threshold: float) -> float:
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError("threshold must be an int or float")
    limit = float(threshold)
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("threshold must be finite and positive")
    return limit


def _mean(series: list[float]) -> float:
    # Clamp to the data range so rounding never moves the mean of identical
    # values off those values, which would fake a non-zero variance.
    return min(max(math.fsum(series) / len(series), min(series)), max(series))


def _stdev(series: list[float], mean: float) -> float:
    return math.sqrt(math.fsum((value - mean) ** 2 for value in series) / len(series))


def _zscores(series: list[float], mean: float, stdev: float) -> list[float]:
    if stdev == 0.0:
        return [0.0] * len(series)
    return [(value - mean) / stdev for value in series]
