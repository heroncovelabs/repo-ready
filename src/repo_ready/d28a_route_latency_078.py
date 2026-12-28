"""Route latency percentiles, timeout rates and sliding-window breach indicators.

Pure, stdlib-only helpers over timestamped latency samples:

- ``percentile`` computes an exact nearest-rank percentile (no interpolation).
- ``summarize`` reports count, p50/p95/p99 latency, and timeout count and rate.
- ``sliding_window_breaches`` evaluates one window per distinct sample
  timestamp and flags windows whose chosen latency percentile exceeds a
  threshold.

Inputs are validated eagerly and malformed values raise ``TypeError`` (wrong
type) or ``ValueError`` (wrong value) with a message naming the offending
field.  Nothing is read from or written to the environment.  Output tuples are
sorted deterministically.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "LatencySample",
    "LatencySummary",
    "WindowIndicator",
    "percentile",
    "summarize",
    "sliding_window_breaches",
]


def _check_real(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


@dataclass(frozen=True)
class LatencySample:
    """One route request: when it started, how long it took, and whether it timed out."""

    timestamp_ms: float
    latency_ms: float
    timed_out: bool = False

    def __post_init__(self) -> None:
        _check_real("timestamp_ms", self.timestamp_ms)
        latency = _check_real("latency_ms", self.latency_ms)
        if latency < 0:
            raise ValueError(f"latency_ms must be >= 0, got {self.latency_ms!r}")
        if not isinstance(self.timed_out, bool):
            raise TypeError(f"timed_out must be a bool, got {type(self.timed_out).__name__}")


@dataclass(frozen=True)
class LatencySummary:
    """Aggregate latency statistics.

    Percentiles and ``timeout_rate`` are ``None`` when ``count`` is zero.
    ``timeout_rate`` is ``timeout_count / count`` in the closed range [0, 1].
    """

    count: int
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    timeout_count: int
    timeout_rate: float | None


@dataclass(frozen=True)
class WindowIndicator:
    """Evaluation of the window ending at ``end_ms`` covering ``(end_ms - window_ms, end_ms]``.

    ``percentile_ms`` is ``None`` when the window holds no samples.  ``breached``
    is true when the window has at least ``min_samples`` samples and its
    percentile is strictly greater than the threshold.
    """

    start_ms: float
    end_ms: float
    count: int
    percentile_ms: float | None
    breached: bool


def _validate_percentile(pct: object) -> Fraction:
    value = _check_real("pct", pct)
    if not 0 < value <= 100:
        raise ValueError(f"pct must be in (0, 100], got {pct!r}")
    return Fraction(pct)  # type: ignore[arg-type]


def _nearest_rank(sorted_values: Sequence[float], pct: Fraction) -> float:
    # Nearest-rank: smallest value such that at least pct% of values are <= it.
    rank = math.ceil(pct * len(sorted_values) / 100)
    return sorted_values[rank - 1]


def _validate_samples(samples: Iterable[LatencySample]) -> list[LatencySample]:
    if isinstance(samples, (str, bytes)) or not isinstance(samples, Iterable):
        raise TypeError("samples must be an iterable of LatencySample")
    checked: list[LatencySample] = []
    for index, sample in enumerate(samples):
        if not isinstance(sample, LatencySample):
            raise TypeError(
                f"samples[{index}] must be a LatencySample, got {type(sample).__name__}"
            )
        checked.append(sample)
    return checked


def percentile(values: Iterable[float], pct: float) -> float:
    """Return the exact nearest-rank ``pct`` percentile of ``values``.

    ``pct`` must lie in (0, 100].  Values must be finite real numbers; an empty
    input raises ``ValueError`` because no percentile exists.
    """
    fraction = _validate_percentile(pct)
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise TypeError("values must be an iterable of real numbers")
    numbers = sorted(_check_real("values item", v) for v in values)
    if not numbers:
        raise ValueError("cannot compute a percentile of an empty sequence")
    return _nearest_rank(numbers, fraction)


def summarize(samples: Iterable[LatencySample]) -> LatencySummary:
    """Summarize latency percentiles and timeouts over all ``samples``.

    An empty input yields a zero count with ``None`` percentiles and rate.
    """
    checked = _validate_samples(samples)
    count = len(checked)
    timeout_count = sum(1 for s in checked if s.timed_out)
    if count == 0:
        return LatencySummary(0, None, None, None, 0, None)
    latencies = sorted(s.latency_ms for s in checked)
    return LatencySummary(
        count=count,
        p50_ms=_nearest_rank(latencies, Fraction(50)),
        p95_ms=_nearest_rank(latencies, Fraction(95)),
        p99_ms=_nearest_rank(latencies, Fraction(99)),
        timeout_count=timeout_count,
        timeout_rate=timeout_count / count,
    )


def sliding_window_breaches(
    samples: Iterable[LatencySample],
    *,
    window_ms: float,
    threshold_ms: float,
    pct: float = 95,
    min_samples: int = 1,
) -> tuple[WindowIndicator, ...]:
    """Evaluate a sliding window ending at each distinct sample timestamp.

    For each distinct timestamp ``end``, the window is ``(end - window_ms, end]``.
    Returns one ``WindowIndicator`` per distinct end timestamp, sorted ascending
    by ``end_ms``.  A window breaches when it holds at least ``min_samples``
    samples and its nearest-rank ``pct`` latency is strictly greater than
    ``threshold_ms``.
    """
    checked = _validate_samples(samples)
    window = _check_real("window_ms", window_ms)
    if window <= 0:
        raise ValueError(f"window_ms must be > 0, got {window_ms!r}")
    threshold = _check_real("threshold_ms", threshold_ms)
    if threshold < 0:
        raise ValueError(f"threshold_ms must be >= 0, got {threshold_ms!r}")
    fraction = _validate_percentile(pct)
    if isinstance(min_samples, bool) or not isinstance(min_samples, int):
        raise TypeError(f"min_samples must be an int, got {type(min_samples).__name__}")
    if min_samples < 1:
        raise ValueError(f"min_samples must be >= 1, got {min_samples!r}")

    ordered = sorted(checked, key=lambda s: (s.timestamp_ms, s.latency_ms, s.timed_out))
    ends = sorted({s.timestamp_ms for s in ordered})
    results: list[WindowIndicator] = []
    for end in ends:
        start = end - window
        in_window = sorted(
            s.latency_ms for s in ordered if start < s.timestamp_ms <= end
        )
        count = len(in_window)
        if count == 0:
            value: float | None = None
            breached = False
        else:
            value = _nearest_rank(in_window, fraction)
            breached = count >= min_samples and value > threshold
        results.append(WindowIndicator(start, end, count, value, breached))
    return tuple(results)
