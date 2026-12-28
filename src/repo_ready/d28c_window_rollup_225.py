"""Deterministic UTC time-window rollups of metric samples (variant d28c-225).

Each record is a :class:`MetricPoint` or a mapping with the same fields::

    {"metric": "latency_ms", "timestamp": datetime(..., tzinfo=timezone.utc),
     "value": 12.5}

Windows are half-open (``start <= timestamp < end``) and never overlap.  Two
layouts are offered:

* *tumbling* (:func:`tumbling_rollup`): windows are aligned to the Unix epoch
  and span from the earliest to the latest record of the whole input;
* *fixed* (:func:`fixed_rollup`): windows are anchored at ``start`` and cover
  ``[start, end)``.  The last window is clipped to ``end`` and records outside
  the range are not aggregated.

Every metric in the input gets one row per window, so missing buckets are
filled with empty rows (``count == 0``, ``total == 0.0``, other statistics
``None``).  Rows are ordered by metric name and then window start, and do not
depend on the order of the input.  Invalid input raises ``TypeError`` or
``ValueError``; nothing is silently skipped.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_MICROSECOND = timedelta(microseconds=1)
_FIELDS = ("metric", "timestamp", "value")


@dataclass(frozen=True)
class MetricPoint:
    """One validated metric sample.

    ``metric`` must be a non-blank string and is kept as given.  ``timestamp``
    must be a timezone-aware ``datetime`` and is converted to UTC.  ``value``
    must be a finite ``int`` or ``float`` (not ``bool``) and is stored as a
    ``float``.

    Raises ``TypeError`` for wrongly typed fields and ``ValueError`` for
    out-of-range ones.
    """

    metric: str
    timestamp: datetime
    value: float

    def __post_init__(self) -> None:
        if not isinstance(self.metric, str):
            raise TypeError("metric must be a string")
        if not self.metric.strip():
            raise ValueError("metric must not be blank")
        object.__setattr__(self, "timestamp", _to_utc(self.timestamp, "timestamp"))
        if isinstance(self.value, bool) or not isinstance(self.value, (int, float)):
            raise TypeError("value must be an int or float")
        try:
            value = float(self.value)
        except OverflowError:
            raise ValueError("value is too large for a float") from None
        if not math.isfinite(value):
            raise ValueError("value must be finite")
        object.__setattr__(self, "value", value)


@dataclass(frozen=True)
class WindowRollup:
    """Summary of one metric over the window ``[window_start, window_end)``."""

    metric: str
    window_start: datetime
    window_end: datetime
    count: int
    total: float
    minimum: float | None
    maximum: float | None
    mean: float | None
    p50: float | None
    p95: float | None


def window_rollup(
    records: Iterable[MetricPoint | Mapping[str, object]],
    window_seconds: int,
    *,
    start: datetime | None = None,
    end: datetime | None = None,
) -> tuple[WindowRollup, ...]:
    """Roll ``records`` up into windows of ``window_seconds``.

    With neither ``start`` nor ``end`` this is :func:`tumbling_rollup`; with
    both it is :func:`fixed_rollup`.  Giving only one raises ``ValueError``.
    """
    if start is None and end is None:
        return tumbling_rollup(records, window_seconds)
    if start is None or end is None:
        raise ValueError("start and end must be given together")
    return fixed_rollup(records, window_seconds, start=start, end=end)


def tumbling_rollup(
    records: Iterable[MetricPoint | Mapping[str, object]], window_seconds: int
) -> tuple[WindowRollup, ...]:
    """Roll ``records`` up into epoch-aligned tumbling windows.

    Returns ``()`` for empty input.  Percentiles use linear interpolation
    between closest ranks.

    Raises ``TypeError`` for wrongly typed arguments or record fields, and
    ``ValueError`` for a non-positive window, invalid record values, a window
    boundary outside the ``datetime`` range or a sum that overflows a float.
    """
    width = _window_width(window_seconds)
    points = _parse_records(records)
    if not points:
        return ()
    offsets = [(point.timestamp - _EPOCH) // _MICROSECOND for point in points]
    first = min(offsets) // width * width
    stop = (max(offsets) // width + 1) * width
    return _rollup(points, width, first, stop)


def fixed_rollup(
    records: Iterable[MetricPoint | Mapping[str, object]],
    window_seconds: int,
    *,
    start: datetime,
    end: datetime,
) -> tuple[WindowRollup, ...]:
    """Roll ``records`` up into windows anchored at ``start`` up to ``end``.

    A metric whose records all fall outside ``[start, end)`` still gets empty
    rows.  Returns ``()`` for empty input.

    Raises the same errors as :func:`tumbling_rollup`, plus ``TypeError`` or
    ``ValueError`` for non-datetime or naive bounds and ``ValueError`` if
    ``end`` is not after ``start``.
    """
    width = _window_width(window_seconds)
    start = _to_utc(start, "start")
    end = _to_utc(end, "end")
    if end <= start:
        raise ValueError("end must be after start")
    first = (start - _EPOCH) // _MICROSECOND
    stop = (end - _EPOCH) // _MICROSECOND
    return _rollup(_parse_records(records), width, first, stop)


def _to_utc(moment: object, label: str) -> datetime:
    """Return the aware datetime ``moment`` converted to UTC."""
    if not isinstance(moment, datetime):
        raise TypeError(f"{label} must be a datetime")
    if moment.utcoffset() is None:
        raise ValueError(f"{label} must be timezone-aware")
    try:
        return moment.astimezone(timezone.utc)
    except OverflowError:
        raise ValueError(f"{label} is outside the UTC datetime range") from None


def _window_width(window_seconds: object) -> int:
    """Validate ``window_seconds`` and return it in microseconds."""
    if isinstance(window_seconds, bool) or not isinstance(window_seconds, int):
        raise TypeError("window_seconds must be an integer")
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")
    return window_seconds * 1_000_000


def _parse_records(records: object) -> list[MetricPoint]:
    """Validate every record, naming the index of the first invalid one."""
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of records")
    points = []
    for index, record in enumerate(records):
        if isinstance(record, MetricPoint):
            points.append(record)
            continue
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a MetricPoint or a mapping")
        missing = [field for field in _FIELDS if field not in record]
        if missing:
            raise ValueError(f"record {index} is missing: {', '.join(missing)}")
        try:
            points.append(MetricPoint(*(record[field] for field in _FIELDS)))
        except (TypeError, ValueError) as error:
            raise type(error)(f"record {index}: {error}") from None
    return points


def _rollup(
    points: list[MetricPoint], width: int, first: int, stop: int
) -> tuple[WindowRollup, ...]:
    """Build rows for ``[first, stop)``, in microseconds since the epoch."""
    buckets: dict[str, dict[int, list[float]]] = {}
    for point in points:
        by_window = buckets.setdefault(point.metric, {})
        offset = (point.timestamp - _EPOCH) // _MICROSECOND
        if first <= offset < stop:
            by_window.setdefault((offset - first) // width, []).append(point.value)

    rows = []
    for metric in sorted(buckets):
        for index, lower in enumerate(range(first, stop, width)):
            rows.append(
                _summarize(
                    metric,
                    _from_offset(lower),
                    _from_offset(min(lower + width, stop)),
                    buckets[metric].get(index, []),
                )
            )
    return tuple(rows)


def _from_offset(offset: int) -> datetime:
    """Convert microseconds since the epoch to a UTC datetime."""
    try:
        return _EPOCH + timedelta(microseconds=offset)
    except OverflowError:
        raise ValueError("window boundary is outside the datetime range") from None


def _summarize(
    metric: str, window_start: datetime, window_end: datetime, values: list[float]
) -> WindowRollup:
    """Summarize the values of one window, which may be empty."""
    if not values:
        return WindowRollup(
            metric, window_start, window_end, 0, 0.0, None, None, None, None, None
        )
    # The sign key orders -0.0 before 0.0 so input order cannot show through.
    ordered = sorted(values, key=lambda value: (value, math.copysign(1.0, value)))
    try:
        total = math.fsum(ordered)
    except OverflowError:
        raise ValueError("sum of values overflows a float") from None
    return WindowRollup(
        metric=metric,
        window_start=window_start,
        window_end=window_end,
        count=len(ordered),
        total=total,
        minimum=ordered[0],
        maximum=ordered[-1],
        mean=total / len(ordered),
        p50=_percentile(ordered, 0.50),
        p95=_percentile(ordered, 0.95),
    )


def _percentile(sorted_values: list[float], fraction: float) -> float:
    """Linearly interpolated percentile of non-empty ``sorted_values``."""
    position = (len(sorted_values) - 1) * fraction
    lower = math.floor(position)
    low = sorted_values[lower]
    high = sorted_values[min(lower + 1, len(sorted_values) - 1)]
    if low == high:
        return low
    weight = position - lower
    # Weighting each end avoids overflowing on ``high - low``.
    return low * (1 - weight) + high * weight
