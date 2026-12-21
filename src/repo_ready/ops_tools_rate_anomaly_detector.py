"""Detect sudden spikes and drops in an event rate time series.

The input is a plain sequence of rates in time order at a fixed interval, for
example Graded runs per hour on a public repo or a private repo.

Each point is compared with a rolling baseline made of up to ``window`` points
*before* it, so a spike never dilutes its own baseline.  The score is the
robust z-score ``(value - median) / scale``, where ``scale`` is 1.4826 times
the median absolute deviation (MAD) of the baseline.  A point is a ``spike``
when its score is above ``threshold`` and a ``drop`` when it is below
``-threshold``.

When more than half of the baseline is identical the MAD is zero, so ``scale``
falls back to 1.253314 times the mean absolute deviation from the median.  If
the baseline is completely flat, any change scores as infinite.  Use
``min_scale`` (in the units of the series) to ignore small wobbles on quiet or
flat series.

Anomalous points stay in later baselines.  The median resists short bursts,
while a lasting level shift is reported at its onset and becomes the new
normal once it fills enough of the window.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

SPIKE = "spike"
DROP = "drop"

DEFAULT_WINDOW = 20
DEFAULT_MIN_HISTORY = 5
DEFAULT_THRESHOLD = 3.5

MAD_TO_SIGMA = 1.4826
MEAN_AD_TO_SIGMA = 1.253314


@dataclass(frozen=True)
class RateAnomaly:
    """One anomalous point and the baseline it was judged against.

    ``score`` is signed and is infinite when the baseline scale is zero.
    """

    index: int
    value: float
    direction: str
    median: float
    mad: float
    score: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-safe mapping; an infinite score becomes ``None``."""
        return {
            "index": self.index,
            "value": self.value,
            "direction": self.direction,
            "median": self.median,
            "mad": self.mad,
            "score": self.score if math.isfinite(self.score) else None,
        }


@dataclass(frozen=True)
class RateAnomalyReport:
    """Result of :func:`detect_rate_anomalies`.

    ``evaluated_count`` is the number of points that had enough history to be
    scored.  ``anomalies`` is ordered by index.
    """

    point_count: int
    evaluated_count: int
    anomalies: tuple[RateAnomaly, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "point_count": self.point_count,
            "evaluated_count": self.evaluated_count,
            "anomalies": [anomaly.to_dict() for anomaly in self.anomalies],
        }


def detect_rate_anomalies(
    rates: Iterable[float],
    *,
    window: int = DEFAULT_WINDOW,
    min_history: int = DEFAULT_MIN_HISTORY,
    threshold: float = DEFAULT_THRESHOLD,
    min_scale: float = 0.0,
) -> RateAnomalyReport:
    """Flag spikes and drops in ``rates`` using a rolling median and MAD.

    The first ``min_history`` points only build the baseline and are never
    flagged.

    Raises ``TypeError`` for arguments or rates of the wrong type and
    ``ValueError`` for negative or non-finite rates, ``min_history`` below 2,
    ``window`` below ``min_history``, a ``threshold`` that is not finite and
    positive, or a ``min_scale`` that is not finite and non-negative.  Input
    values are never echoed into error messages.
    """
    _require_int(window, "window")
    _require_int(min_history, "min_history")
    if min_history < 2:
        raise ValueError("min_history must be at least 2")
    if window < min_history:
        raise ValueError("window must be at least min_history")
    threshold = _non_negative(threshold, "threshold")
    if threshold == 0:
        raise ValueError("threshold must be positive")
    min_scale = _non_negative(min_scale, "min_scale")
    if isinstance(rates, (str, bytes)) or not isinstance(rates, Iterable):
        raise TypeError("rates must be an iterable of numbers")
    # Validate everything first so a bad value never yields a partial report.
    values = [_non_negative(rate, f"rates[{index}]") for index, rate in enumerate(rates)]

    baseline: deque[float] = deque(maxlen=window)
    anomalies: list[RateAnomaly] = []
    evaluated = 0
    for index, value in enumerate(values):
        if len(baseline) >= min_history:
            evaluated += 1
            anomaly = _score_point(index, value, baseline, threshold, min_scale)
            if anomaly is not None:
                anomalies.append(anomaly)
        baseline.append(value)

    return RateAnomalyReport(len(values), evaluated, tuple(anomalies))


def _score_point(
    index: int,
    value: float,
    baseline: Iterable[float],
    threshold: float,
    min_scale: float,
) -> RateAnomaly | None:
    """Return the anomaly at ``index``, or ``None`` if the value is normal."""
    history = sorted(baseline)
    median = _median(history)
    deviations = sorted(abs(item - median) for item in history)
    mad = _median(deviations)
    if mad > 0:
        scale = MAD_TO_SIGMA * mad
    else:
        scale = MEAN_AD_TO_SIGMA * math.fsum(d / len(deviations) for d in deviations)
    scale = max(scale, min_scale)

    delta = value - median
    if delta == 0:
        return None
    score = delta / scale if scale > 0 else math.copysign(math.inf, delta)
    if abs(score) <= threshold:
        return None
    return RateAnomaly(index, value, SPIKE if delta > 0 else DROP, median, mad, score)


def _median(sorted_values: list[float]) -> float:
    """Median of non-empty ``sorted_values``, safe from overflow."""
    middle = len(sorted_values) // 2
    upper = sorted_values[middle]
    if len(sorted_values) % 2:
        return upper
    lower = sorted_values[middle - 1]
    return lower + (upper - lower) / 2


def _require_int(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")


def _non_negative(value: object, name: str) -> float:
    """Return ``value`` as a finite, non-negative float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} is too large") from None
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return number
