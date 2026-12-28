"""Fixed and tumbling UTC time-window metric rollups (variant d28c-055).

Pure standard library.  Records are mappings with:

- ``metric``: non-empty metric name, required;
- ``timestamp``: a timezone-aware :class:`~datetime.datetime`, an ISO 8601
  string with a UTC offset (``Z`` allowed), or epoch seconds, required;
- ``value``: a finite ``int`` or ``float``, required.

Other keys are ignored.  Naive timestamps, booleans, NaN/infinite numbers and
missing keys are rejected with :class:`WindowRollupError` naming the record
index, so malformed input never yields a partial rollup.

:func:`rollup_tumbling` groups points into consecutive, non-overlapping
windows of ``width_s`` seconds aligned to the Unix epoch, each covering
``[start, end)``.  With ``fill_gaps`` every metric gets a bucket for every
window of the span (the explicit ``start``/``end`` bounds, else the data's
earliest to latest window across all metrics); empty buckets have
``count == 0`` and ``None`` statistics.  :func:`rollup_fixed` summarizes one
explicit ``[start, end)`` window per metric.

The metrics reported are those named by any valid record, plus any listed in
``metrics``, even when none of their points fall inside the bounds.  Buckets
are ordered by metric name, then window start, so the output is
deterministic.  ``p50``/``p95`` use the nearest-rank method, so every
percentile is an observed value.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "MetricPoint",
    "WindowBucket",
    "WindowRollupError",
    "parse_points",
    "percentile",
    "rollup_fixed",
    "rollup_tumbling",
]

EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


class WindowRollupError(ValueError):
    """Raised for malformed records or invalid window parameters."""


@dataclass(frozen=True)
class MetricPoint:
    """One validated observation; ``timestamp`` is always in UTC."""

    metric: str
    timestamp: datetime
    value: float


@dataclass(frozen=True)
class WindowBucket:
    """Summary of one metric over the half-open window ``[start, end)``."""

    metric: str
    start: datetime
    end: datetime
    count: int
    total: float
    minimum: float | None
    maximum: float | None
    mean: float | None
    p50: float | None
    p95: float | None

    @property
    def is_gap(self) -> bool:
        """Whether the window held no points (a gap-filled bucket)."""
        return self.count == 0


def percentile(values: Sequence[float], q: float) -> float:
    """Return the nearest-rank ``q``-th percentile (``0 <= q <= 100``)."""
    if isinstance(q, bool) or not isinstance(q, (int, float)):
        raise WindowRollupError(f"percentile must be a number, got {q!r}")
    if not 0 <= q <= 100:
        raise WindowRollupError(f"percentile must be within [0, 100], got {q!r}")
    if not values:
        raise WindowRollupError("percentile of an empty sequence is undefined")
    ordered = sorted(values)
    rank = max(1, math.ceil(q * len(ordered) / 100))
    return ordered[rank - 1]


def parse_points(records: Iterable[Mapping[str, object]]) -> list[MetricPoint]:
    """Validate raw records into :class:`MetricPoint` objects, in input order."""
    if isinstance(records, (str, bytes, Mapping)):
        raise WindowRollupError("records must be an iterable of mappings")
    points = []
    for index, record in enumerate(records):
        label = f"record {index}"
        if not isinstance(record, Mapping):
            raise WindowRollupError(f"{label}: expected a mapping, got {type(record).__name__}")
        for key in ("metric", "timestamp", "value"):
            if key not in record:
                raise WindowRollupError(f"{label}: missing {key!r}")
        points.append(
            MetricPoint(
                metric=_to_metric(record["metric"], label),
                timestamp=_to_utc(record["timestamp"], f"{label} timestamp"),
                value=_to_value(record["value"], label),
            )
        )
    return points


def rollup_tumbling(
    records: Iterable[Mapping[str, object]],
    *,
    width_s: int,
    start: object = None,
    end: object = None,
    metrics: Iterable[str] | None = None,
    fill_gaps: bool = True,
) -> list[WindowBucket]:
    """Roll records up into epoch-aligned tumbling windows of ``width_s`` seconds.

    ``start`` and ``end`` optionally bound the span; they must be aligned to
    the window width and points outside ``[start, end)`` are ignored.
    """
    if isinstance(width_s, bool) or not isinstance(width_s, int) or width_s <= 0:
        raise WindowRollupError(f"width_s must be a positive integer, got {width_s!r}")
    width = timedelta(seconds=width_s)
    first = None if start is None else _aligned_index(start, width, "start")
    stop = None if end is None else _aligned_index(end, width, "end")
    if first is not None and stop is not None and stop <= first:
        raise WindowRollupError("end must be after start")

    points = parse_points(records)
    names = _metric_names(points, metrics)
    grouped: dict[str, dict[int, list[float]]] = {name: {} for name in names}
    for point in points:
        index = (point.timestamp - EPOCH) // width
        if (first is not None and index < first) or (stop is not None and index >= stop):
            continue
        grouped[point.metric].setdefault(index, []).append(point.value)

    seen = [index for windows in grouped.values() for index in windows]
    low = first if first is not None else min(seen, default=None)
    high = stop - 1 if stop is not None else max(seen, default=None)

    buckets = []
    for name in sorted(names):
        windows = grouped[name]
        if fill_gaps and low is not None and high is not None:
            indices: Iterable[int] = range(low, high + 1)
        else:
            indices = sorted(windows)
        for index in indices:
            window_start = EPOCH + index * width
            buckets.append(
                _summarize(name, window_start, window_start + width, windows.get(index, []))
            )
    return buckets


def rollup_fixed(
    records: Iterable[Mapping[str, object]],
    *,
    start: object,
    end: object,
    metrics: Iterable[str] | None = None,
) -> list[WindowBucket]:
    """Summarize each metric over the single fixed window ``[start, end)``."""
    window_start = _to_utc(start, "start")
    window_end = _to_utc(end, "end")
    if window_end <= window_start:
        raise WindowRollupError("end must be after start")

    points = parse_points(records)
    names = _metric_names(points, metrics)
    grouped: dict[str, list[float]] = {name: [] for name in names}
    for point in points:
        if window_start <= point.timestamp < window_end:
            grouped[point.metric].append(point.value)
    return [_summarize(name, window_start, window_end, grouped[name]) for name in sorted(names)]


def _summarize(metric: str, start: datetime, end: datetime, values: list[float]) -> WindowBucket:
    if not values:
        return WindowBucket(metric, start, end, 0, 0.0, None, None, None, None, None)
    total = math.fsum(values)
    return WindowBucket(
        metric=metric,
        start=start,
        end=end,
        count=len(values),
        total=total,
        minimum=min(values),
        maximum=max(values),
        mean=total / len(values),
        p50=percentile(values, 50),
        p95=percentile(values, 95),
    )


def _metric_names(points: list[MetricPoint], metrics: Iterable[str] | None) -> set[str]:
    names = {point.metric for point in points}
    if metrics is not None:
        if isinstance(metrics, (str, bytes)):
            raise WindowRollupError("metrics must be an iterable of names, not a string")
        names.update(_to_metric(name, "metrics") for name in metrics)
    return names


def _aligned_index(value: object, width: timedelta, label: str) -> int:
    offset = _to_utc(value, label) - EPOCH
    if offset % width:
        raise WindowRollupError(f"{label} must be aligned to the {width.total_seconds():g}s window")
    return offset // width


def _to_metric(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise WindowRollupError(f"{label}: metric must be a non-empty string, got {value!r}")
    return value.strip()


def _to_value(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WindowRollupError(f"{label}: value must be a number, got {value!r}")
    if not math.isfinite(value):
        raise WindowRollupError(f"{label}: value must be finite, got {value!r}")
    return float(value)


def _to_utc(value: object, label: str) -> datetime:
    if isinstance(value, bool):
        raise WindowRollupError(f"{label} must be a datetime, ISO string or epoch seconds")
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise WindowRollupError(f"{label} must be finite, got {value!r}")
        try:
            return EPOCH + timedelta(seconds=value)
        except OverflowError:
            raise WindowRollupError(f"{label} is out of range: {value!r}") from None
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.strip())
        except ValueError:
            raise WindowRollupError(f"{label} is not ISO 8601: {value!r}") from None
    if not isinstance(value, datetime):
        raise WindowRollupError(f"{label} must be a datetime, ISO string or epoch seconds")
    if value.utcoffset() is None:
        raise WindowRollupError(f"{label} must be timezone-aware")
    return value.astimezone(timezone.utc)
