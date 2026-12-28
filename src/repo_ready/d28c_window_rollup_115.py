"""Fixed and tumbling UTC time-window metric rollups (variant d28c-115).

Inputs
------
Samples are :class:`MetricSample` values or mappings with a ``"timestamp"``
key (timezone-aware ``datetime`` or ISO-8601 string with an explicit offset)
and a ``"value"`` key (finite ``int`` or ``float``, not ``bool``).  Timestamps
are normalised to UTC.

Windows
-------
A window is ``[start, start + window)``.  Window starts lie on a grid of
spacing ``step`` anchored at ``anchor`` (default: the Unix epoch, UTC).

* ``step`` omitted (or equal to ``window``) gives **tumbling** windows: they
  are contiguous and non-overlapping.
* ``step`` shorter than ``window`` gives **fixed-step** (overlapping) windows,
  and a sample may belong to several of them.

With ``fill_gaps=True`` (default) every grid window between the first and last
covered window is emitted, empty ones with ``count == 0`` and ``None``
statistics.  With ``fill_gaps=False`` only windows containing samples are
emitted.

Summaries
---------
Percentiles use the nearest-rank method on the sorted values of the window:
``p`` maps to ``sorted_values[ceil(p / 100 * n) - 1]``.  Arithmetic is done in
``float``.  Output is ordered by ascending ``window_start``.

Only the Python standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "DEFAULT_MAX_WINDOWS",
    "MetricSample",
    "WindowRollup",
    "parse_sample",
    "percentile",
    "rollup_windows",
]

DEFAULT_MAX_WINDOWS = 1_000_000

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


@dataclass(frozen=True)
class MetricSample:
    """One metric observation at a UTC instant."""

    timestamp: datetime
    value: float


@dataclass(frozen=True)
class WindowRollup:
    """Summary of the samples falling into ``[window_start, window_end)``.

    ``count`` is the number of samples; the statistics are ``None`` when the
    window is empty.
    """

    window_start: datetime
    window_end: datetime
    count: int
    total: float | None
    mean: float | None
    minimum: float | None
    maximum: float | None
    p50: float | None
    p95: float | None


def _check_aware(value: object, name: str) -> datetime:
    if type(value) is not datetime:
        raise TypeError(f"{name} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    try:
        return value.astimezone(timezone.utc)
    except OverflowError as exc:
        raise ValueError(f"{name} is out of range for UTC") from exc


def _check_value(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"value must be a finite number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError("value is too large to represent as a float") from exc
    if not math.isfinite(number):
        raise ValueError("value must be finite")
    return number


def _check_delta(value: object, name: str) -> timedelta:
    if type(value) is not timedelta:
        raise TypeError(f"{name} must be a timedelta, got {type(value).__name__}")
    if value <= timedelta(0):
        raise ValueError(f"{name} must be positive")
    return value


def parse_sample(record: object) -> MetricSample:
    """Validate a mapping record ``{"timestamp": ..., "value": ...}``."""
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, got {type(record).__name__}")
    if "timestamp" not in record or "value" not in record:
        raise ValueError("record must contain 'timestamp' and 'value'")
    raw_ts = record["timestamp"]
    if isinstance(raw_ts, str):
        try:
            parsed = datetime.fromisoformat(raw_ts)
        except ValueError as exc:
            raise ValueError(f"timestamp is not ISO-8601: {raw_ts!r}") from exc
        ts = _check_aware(parsed, "timestamp")
    else:
        ts = _check_aware(raw_ts, "timestamp")
    return MetricSample(timestamp=ts, value=_check_value(record["value"]))


def _coerce_sample(item: object) -> MetricSample:
    if isinstance(item, MetricSample):
        return MetricSample(
            timestamp=_check_aware(item.timestamp, "timestamp"),
            value=_check_value(item.value),
        )
    return parse_sample(item)


def percentile(sorted_values: list[float], pct: float) -> float:
    """Nearest-rank percentile of an already sorted, non-empty list."""
    if type(sorted_values) is not list:
        raise TypeError("sorted_values must be a list")
    if not sorted_values:
        raise ValueError("sorted_values must not be empty")
    if isinstance(pct, bool) or not isinstance(pct, (int, float)):
        raise TypeError("pct must be a number")
    if not (0 < pct <= 100) or not math.isfinite(pct):
        raise ValueError("pct must be in (0, 100]")
    rank = math.ceil(pct / 100 * len(sorted_values))
    return sorted_values[max(rank, 1) - 1]


def _summarise(
    start: datetime, end: datetime, values: list[float]
) -> WindowRollup:
    if not values:
        return WindowRollup(start, end, 0, None, None, None, None, None, None)
    ordered = sorted(values)
    total = math.fsum(ordered)
    return WindowRollup(
        window_start=start,
        window_end=end,
        count=len(ordered),
        total=total,
        mean=total / len(ordered),
        minimum=ordered[0],
        maximum=ordered[-1],
        p50=percentile(ordered, 50),
        p95=percentile(ordered, 95),
    )


def rollup_windows(
    samples: Iterable[object],
    window: timedelta,
    *,
    step: timedelta | None = None,
    anchor: datetime | None = None,
    fill_gaps: bool = True,
    max_windows: int = DEFAULT_MAX_WINDOWS,
) -> list[WindowRollup]:
    """Roll samples up into UTC time windows.

    Raises ``TypeError``/``ValueError`` for malformed samples or arguments.
    Every sample is validated, including those that fall outside the emitted
    windows.  Returns an empty list when there are no samples.
    """
    if isinstance(samples, (str, bytes, Mapping)) or not isinstance(samples, Iterable):
        raise TypeError("samples must be an iterable of samples or mappings")
    size = _check_delta(window, "window")
    if step is None:
        grid = size
    else:
        grid = _check_delta(step, "step")
    if anchor is None:
        origin = _EPOCH
    else:
        origin = _check_aware(anchor, "anchor")
    if type(fill_gaps) is not bool:
        raise TypeError("fill_gaps must be a bool")
    if type(max_windows) is not int:
        raise TypeError("max_windows must be an int")
    if max_windows < 1:
        raise ValueError("max_windows must be at least 1")

    parsed = [_coerce_sample(item) for item in samples]
    if not parsed:
        return []

    def covering_range(instant: datetime) -> range:
        # Window k is [origin + k*grid, origin + k*grid + size); it covers
        # instant iff floor((instant - origin - size) / grid) < k <= floor((instant - origin) / grid).
        first = (instant - origin - size) // grid + 1
        last = (instant - origin) // grid
        return range(first, last + 1)

    if (size // grid) + 1 > max_windows:
        raise ValueError(f"window overlap exceeds max_windows={max_windows}")

    buckets: dict[int, list[float]] = {}
    for sample in parsed:
        for k in covering_range(sample.timestamp):
            buckets.setdefault(k, []).append(sample.value)
    if not buckets:
        return []

    if fill_gaps:
        k_min, k_max = min(buckets), max(buckets)
        span = k_max - k_min + 1
        if span > max_windows:
            raise ValueError(
                f"rollup would produce {span} windows, above max_windows={max_windows}"
            )
        indices: Iterable[int] = range(k_min, k_max + 1)
    else:
        indices = sorted(buckets)

    results: list[WindowRollup] = []
    try:
        for k in indices:
            start = origin + k * grid
            results.append(_summarise(start, start + size, buckets.get(k, [])))
    except OverflowError as exc:
        raise ValueError("window bounds fall outside the datetime range") from exc
    return results
