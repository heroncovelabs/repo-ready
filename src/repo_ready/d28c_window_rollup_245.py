"""Fixed and tumbling UTC time-window rollups for metric samples (variant d28c-245).

Each sample is a :class:`MetricPoint` or a mapping with a timezone-aware
``timestamp`` (:class:`datetime.datetime`) and a finite numeric ``value``::

    {"timestamp": datetime(2024, 1, 1, tzinfo=timezone.utc), "value": 1.5}

``rollup_windows`` groups samples into consecutive, non-overlapping windows of
``window_seconds`` and reports count, total, min, max, mean, p50 and p95 per
window.  Two alignment modes are supported:

* ``"fixed"`` -- window boundaries are multiples of the window size since the
  Unix epoch (UTC), so the same timestamp always lands in the same window.
* ``"tumbling"`` -- windows start at ``start`` when given, otherwise at the
  earliest sample, and tumble forward from there.

Windows without samples between the first and last window are emitted with a
count of zero and ``None`` statistics (gap filling).  Malformed records raise
:class:`ValueError` naming the offending index.  Output is ordered by window
start and is independent of input ordering.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Literal, Union

WindowMode = Literal["fixed", "tumbling"]
WINDOW_MODES: tuple[WindowMode, ...] = ("fixed", "tumbling")
UNIX_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


@dataclass(frozen=True)
class MetricPoint:
    """One metric sample; ``timestamp`` is normalised to UTC."""

    timestamp: datetime
    value: float


@dataclass(frozen=True)
class WindowRollup:
    """Statistics for the half-open window ``[start, end)``.

    All statistics are ``None`` when ``count`` is zero (a gap-filled window).
    """

    start: datetime
    end: datetime
    count: int
    total: float
    minimum: float | None
    maximum: float | None
    mean: float | None
    p50: float | None
    p95: float | None


PointInput = Union[MetricPoint, Mapping[str, object]]


def percentile(values: Sequence[float], q: float) -> float:
    """Return the ``q``-th percentile (0-100) using linear interpolation."""
    if not values:
        raise ValueError("percentile requires at least one value")
    if isinstance(q, bool) or not isinstance(q, (int, float)) or not 0 <= q <= 100:
        raise ValueError("q must be a number between 0 and 100")
    ordered = sorted(values)
    rank = (len(ordered) - 1) * q / 100
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return float(ordered[lower])
    fraction = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def rollup_windows(
    points: Iterable[PointInput],
    *,
    window_seconds: int,
    mode: WindowMode = "fixed",
    start: datetime | None = None,
    end: datetime | None = None,
) -> list[WindowRollup]:
    """Roll ``points`` up into UTC windows of ``window_seconds``.

    ``start`` (inclusive) and ``end`` (exclusive) optionally bound the range:
    samples outside it are dropped and the emitted windows are extended to
    cover it, gap-filling empty windows.  Without bounds the windows span the
    earliest to the latest sample.  Returns an empty list when there is
    nothing to cover.
    """
    if isinstance(window_seconds, bool) or not isinstance(window_seconds, int):
        raise ValueError("window_seconds must be an integer")
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")
    if mode not in WINDOW_MODES:
        raise ValueError(f"mode must be one of {WINDOW_MODES}")
    range_start = None if start is None else _to_utc(start, "start")
    range_end = None if end is None else _to_utc(end, "end")
    if range_start is not None and range_end is not None and range_start >= range_end:
        raise ValueError("start must be earlier than end")

    samples = [_coerce_point(point, index) for index, point in enumerate(points)]
    samples = [
        sample
        for sample in samples
        if (range_start is None or sample.timestamp >= range_start)
        and (range_end is None or sample.timestamp < range_end)
    ]

    if mode == "fixed":
        origin = UNIX_EPOCH
    elif range_start is not None:
        origin = range_start
    elif samples:
        origin = min(sample.timestamp for sample in samples)
    else:
        return []

    window = timedelta(seconds=window_seconds)
    buckets: dict[int, list[float]] = {}
    for sample in samples:
        buckets.setdefault((sample.timestamp - origin) // window, []).append(sample.value)

    first = (range_start - origin) // window if range_start is not None else None
    last = -((origin - range_end) // window) - 1 if range_end is not None else None
    if first is None:
        first = min(buckets, default=None)
    if last is None:
        last = max(buckets, default=None)
    if first is None or last is None:
        return []

    return [
        _summarise(origin + window * index, window, buckets.get(index, []))
        for index in range(first, last + 1)
    ]


def _summarise(start: datetime, window: timedelta, values: list[float]) -> WindowRollup:
    if not values:
        return WindowRollup(start, start + window, 0, 0.0, None, None, None, None, None)
    ordered = sorted(values)
    total = math.fsum(ordered)
    return WindowRollup(
        start=start,
        end=start + window,
        count=len(ordered),
        total=total,
        minimum=ordered[0],
        maximum=ordered[-1],
        mean=total / len(ordered),
        p50=percentile(ordered, 50),
        p95=percentile(ordered, 95),
    )


def _coerce_point(point: object, index: int) -> MetricPoint:
    if isinstance(point, MetricPoint):
        timestamp, value = point.timestamp, point.value
    elif isinstance(point, Mapping):
        if "timestamp" not in point or "value" not in point:
            raise ValueError(f"point {index}: missing 'timestamp' or 'value'")
        timestamp, value = point["timestamp"], point["value"]
    else:
        raise ValueError(f"point {index}: expected MetricPoint or mapping")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"point {index}: value must be a number")
    if not math.isfinite(value):
        raise ValueError(f"point {index}: value must be finite")
    return MetricPoint(_to_utc(timestamp, f"point {index}: timestamp"), float(value))


def _to_utc(moment: object, label: str) -> datetime:
    if not isinstance(moment, datetime):
        raise ValueError(f"{label} must be a datetime")
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f"{label} must be timezone-aware")
    return moment.astimezone(timezone.utc)
