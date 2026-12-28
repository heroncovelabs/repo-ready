"""UTC time-window metric rollups (variant d28c-185).

``window_rollup`` groups :class:`MetricSample` records into fixed-size UTC
windows and summarises each window per metric (count, sum, min, max, mean,
nearest-rank p50 and p95).  Two window kinds are supported:

* ``"fixed"``    - window boundaries are aligned to the UNIX epoch.
* ``"tumbling"`` - window boundaries are aligned to ``origin`` (epoch when
  omitted).

Both kinds produce contiguous, non-overlapping windows of ``window_seconds``.
With ``fill_gaps=True`` (the default) every window between the first and the
last populated window of a metric is emitted, and empty ones carry
``gap=True`` with ``count=0`` and ``None`` for the statistics.

Output is sorted by ``(metric, window_start)``.  Invalid arguments and
malformed records raise ``TypeError`` (wrong type) or ``ValueError`` (wrong
value).  Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

__all__ = [
    "FIXED",
    "MAX_WINDOWS_PER_METRIC",
    "MAX_WINDOW_SECONDS",
    "TUMBLING",
    "MetricSample",
    "WindowKind",
    "WindowRollup",
    "percentile",
    "window_rollup",
]

WindowKind = Literal["fixed", "tumbling"]

FIXED: WindowKind = "fixed"
TUMBLING: WindowKind = "tumbling"

#: Largest accepted window size (about 31 years).
MAX_WINDOW_SECONDS = 10**9
#: Upper bound on windows materialised for one metric when gap filling.
MAX_WINDOWS_PER_METRIC = 100_000

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_ONE_MICROSECOND = timedelta(microseconds=1)


def _to_utc(value: Any, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    try:
        return value.astimezone(timezone.utc)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} is out of range: {exc}") from exc


def _check_real(value: Any, name: str) -> float:
    """Return ``value`` as a finite float; reject bools, non-numbers, NaN, inf."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to be a float") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


@dataclass(frozen=True)
class MetricSample:
    """One metric observation at a UTC instant.

    ``timestamp`` must be timezone-aware; it is normalised to UTC.
    ``value`` must be a finite int or float (bools are rejected).
    """

    timestamp: datetime
    metric: str
    value: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", _to_utc(self.timestamp, "timestamp"))
        if not isinstance(self.metric, str):
            raise TypeError(f"metric must be a str, got {type(self.metric).__name__}")
        if not self.metric.strip():
            raise ValueError("metric must be a non-empty string")
        object.__setattr__(self, "value", _check_real(self.value, "value"))


@dataclass(frozen=True)
class WindowRollup:
    """Summary of one window for one metric.

    Gap windows (``gap=True``) have ``count=0``, ``total=0.0`` and ``None``
    for minimum, maximum, mean, p50 and p95.
    """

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
    gap: bool


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile of ``values`` for ``0 <= q <= 100``."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError("values must be a sequence of numbers")
    if isinstance(q, bool) or not isinstance(q, (int, float)):
        raise TypeError("q must be a real number")
    quantile = _check_real(q, "q")
    if not 0.0 <= quantile <= 100.0:
        raise ValueError("q must be between 0 and 100")
    if len(values) == 0:
        raise ValueError("values must not be empty")
    ordered = sorted(_check_real(v, "value") for v in values)
    rank = max(1, math.ceil(quantile / 100.0 * len(ordered)))
    return ordered[rank - 1]


def _window_size(window_seconds: Any) -> timedelta:
    if isinstance(window_seconds, bool) or not isinstance(window_seconds, int):
        raise TypeError("window_seconds must be an int")
    if not 1 <= window_seconds <= MAX_WINDOW_SECONDS:
        raise ValueError(
            f"window_seconds must be between 1 and {MAX_WINDOW_SECONDS}"
        )
    return timedelta(seconds=window_seconds)


def _summarise(
    metric: str, start: datetime, end: datetime, values: list[float]
) -> WindowRollup:
    if not values:
        return WindowRollup(metric, start, end, 0, 0.0, None, None, None, None, None, True)
    ordered = sorted(values)
    try:
        total = math.fsum(ordered)
    except OverflowError as exc:
        raise ValueError(f"sum of values overflows for metric {metric!r}") from exc
    count = len(ordered)

    def nearest_rank(q: float) -> float:
        return ordered[max(1, math.ceil(q / 100.0 * count)) - 1]

    return WindowRollup(
        metric=metric,
        window_start=start,
        window_end=end,
        count=count,
        total=total,
        minimum=ordered[0],
        maximum=ordered[-1],
        mean=total / count,
        p50=nearest_rank(50.0),
        p95=nearest_rank(95.0),
        gap=False,
    )


def window_rollup(
    samples: Iterable[MetricSample],
    *,
    window_seconds: int,
    kind: WindowKind = TUMBLING,
    origin: datetime | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    fill_gaps: bool = True,
) -> list[WindowRollup]:
    """Roll ``samples`` up into UTC windows of ``window_seconds``.

    * ``kind`` - ``"fixed"`` (epoch-aligned, ``origin`` not allowed) or
      ``"tumbling"`` (aligned to ``origin``, default epoch).
    * ``start`` / ``end`` - optional half-open ``[start, end)`` range.  Samples
      outside it are ignored.  Without ``end`` the range ends at the last sample.
    * ``fill_gaps`` - emit empty windows between populated ones (per metric),
      or the whole ``[start, end)`` range when it is given.

    Returns a list sorted by ``(metric, window_start)``.
    """
    if isinstance(samples, (str, bytes)) or not isinstance(samples, Iterable):
        raise TypeError("samples must be an iterable of MetricSample")
    size = _window_size(window_seconds)
    if not isinstance(kind, str):
        raise TypeError("kind must be a str")
    if kind not in (FIXED, TUMBLING):
        raise ValueError(f"kind must be 'fixed' or 'tumbling', got {kind!r}")
    if not isinstance(fill_gaps, bool):
        raise TypeError("fill_gaps must be a bool")
    if kind == FIXED and origin is not None:
        raise ValueError("origin is not allowed for fixed windows")
    anchor = _EPOCH if origin is None else _to_utc(origin, "origin")
    lo = None if start is None else _to_utc(start, "start")
    hi = None if end is None else _to_utc(end, "end")
    if lo is not None and hi is not None and lo >= hi:
        raise ValueError("start must be earlier than end")

    records = list(samples)
    for record in records:
        if not isinstance(record, MetricSample):
            raise TypeError(
                f"samples must contain MetricSample, got {type(record).__name__}"
            )

    kept = [
        r
        for r in records
        if (lo is None or r.timestamp >= lo) and (hi is None or r.timestamp < hi)
    ]
    if not kept:
        return []

    def index_of(ts: datetime) -> int:
        return (ts - anchor) // size

    def window_bounds(index: int) -> tuple[datetime, datetime]:
        try:
            return anchor + size * index, anchor + size * (index + 1)
        except OverflowError as exc:
            raise ValueError("window falls outside the supported date range") from exc

    by_metric: dict[str, dict[int, list[float]]] = {}
    for record in kept:
        buckets = by_metric.setdefault(record.metric, {})
        buckets.setdefault(index_of(record.timestamp), []).append(record.value)

    first_index = index_of(lo) if lo is not None else None
    last_index = index_of(hi - _ONE_MICROSECOND) if hi is not None else None
    result: list[WindowRollup] = []
    for metric in sorted(by_metric):
        buckets = by_metric[metric]
        if fill_gaps:
            low = first_index if first_index is not None else min(buckets)
            high = last_index if last_index is not None else max(buckets)
            if high - low + 1 > MAX_WINDOWS_PER_METRIC:
                raise ValueError(
                    f"gap filling for metric {metric!r} would create more than "
                    f"{MAX_WINDOWS_PER_METRIC} windows"
                )
            indices: Iterable[int] = range(low, high + 1)
        else:
            indices = sorted(buckets)
        for index in indices:
            window_start, window_end = window_bounds(index)
            result.append(
                _summarise(metric, window_start, window_end, buckets.get(index, []))
            )
    return result
