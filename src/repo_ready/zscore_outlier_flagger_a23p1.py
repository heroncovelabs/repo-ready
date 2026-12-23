"""Flag z-score outliers in a numeric series using population statistics.

Model
-----
For a series of ``n`` values::

    mean = sum(x) / n
    std  = sqrt(sum((x - mean) ** 2) / n)      (population, not sample)
    z    = (x - mean) / std
    outlier when abs(z) > threshold            (strictly greater)

A zero-variance series (all values equal, including a single value) has
``std == 0.0``; every z-score is then ``0.0`` and nothing is flagged.

With population statistics no ``abs(z)`` can exceed ``sqrt(n - 1)``, so the
default threshold of ``3.0`` cannot flag anything in series of ten or fewer
values.  Results are deterministic and only the Python standard library is used.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Real

__all__ = ["DEFAULT_THRESHOLD", "ZScoreSummary", "flag_zscore_outliers"]

DEFAULT_THRESHOLD = 3.0


@dataclass(frozen=True)
class ZScoreSummary:
    """Statistics and per-value results, in the order of the input series."""

    values: tuple[float, ...]
    mean: float
    std_dev: float
    threshold: float
    z_scores: tuple[float, ...]
    outlier_flags: tuple[bool, ...]

    @property
    def outlier_indices(self) -> tuple[int, ...]:
        """Zero-based positions of the flagged values."""
        return tuple(i for i, flagged in enumerate(self.outlier_flags) if flagged)

    def to_dict(self) -> dict:
        """Return a JSON-friendly dict."""
        return {
            "values": list(self.values),
            "mean": self.mean,
            "std_dev": self.std_dev,
            "threshold": self.threshold,
            "z_scores": list(self.z_scores),
            "outlier_flags": list(self.outlier_flags),
            "outlier_indices": list(self.outlier_indices),
        }


def _to_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} is too large for a float") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _z_score(value: float, mean: float, std_dev: float) -> float:
    if std_dev == 0.0:
        return 0.0
    deviation = value - mean
    if math.isfinite(deviation):
        return deviation / std_dev
    # The subtraction overflowed; scale each term first.
    return value / std_dev - mean / std_dev


def flag_zscore_outliers(
    series: Iterable[Real], threshold: Real = DEFAULT_THRESHOLD
) -> ZScoreSummary:
    """Return the :class:`ZScoreSummary` for ``series``.

    Raises ``TypeError`` for values or a threshold that are not real numbers
    (bools and ``Decimal`` included) and ``ValueError`` for an empty series,
    non-finite numbers or a threshold that is not positive.
    """
    limit = _to_float("threshold", threshold)
    if limit <= 0:
        raise ValueError("threshold must be positive")
    values = tuple(_to_float(f"series[{i}]", v) for i, v in enumerate(series))
    if not values:
        raise ValueError("series must not be empty")
    # ``statistics`` accumulates exactly, so equal values give exactly zero spread.
    mean = statistics.mean(values)
    std_dev = statistics.pstdev(values)
    z_scores = tuple(_z_score(v, mean, std_dev) for v in values)
    return ZScoreSummary(
        values=values,
        mean=mean,
        std_dev=std_dev,
        threshold=limit,
        z_scores=z_scores,
        outlier_flags=tuple(abs(z) > limit for z in z_scores),
    )
