"""Fixed and tumbling UTC time-window metric rollups (variant d28c-005).

Points are grouped into half-open ``[start, end)`` windows of a constant
width. Windows without any points are emitted as gap buckets so the output
is a contiguous, chronologically ordered series. Each populated bucket
carries count/sum/min/max/mean plus nearest-rank p50 and p95 summaries.

Two modes are offered:

* :func:`rollup_fixed` covers an explicit ``[start, end)`` range; points
  outside it are counted in ``RollupResult.out_of_range`` and ignored.
* :func:`rollup_tumbling` covers the span of the data itself, with windows
  aligned to ``origin`` (the Unix epoch by default).

Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "DEFAULT_MAX_BUCKETS",
    "EPOCH",
    "MetricPoint",
    "RollupResult",
    "WindowBucket",
    "WindowRollupError",
    "parse_record",
    "parse_records",
    "percentile",
    "rollup_fixed",
    "rollup_tumbling",
]

EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
DEFAULT_MAX_BUCKETS = 10_000


class WindowRollupError(ValueError):
    """Raised for malformed records or invalid rollup parameters."""


@dataclass(frozen=True)
class MetricPoint:
    """A single observation at an aware UTC timestamp."""

    timestamp: datetime
    value: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", _require_utc(self.timestamp, "timestamp"))
        object.__setattr__(self, "value", _require_finite(self.value, "value"))


@dataclass(frozen=True)
class WindowBucket:
    """Summary of the points falling in ``[start, end)``.

    Gap buckets have ``count == 0``, ``total == 0.0`` and ``None`` for every
    other statistic.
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

    @property
    def is_gap(self) -> bool:
        return self.count == 0


@dataclass(frozen=True)
class RollupResult:
    """Ordered buckets plus the number of points excluded by the range."""

    buckets: tuple[WindowBucket, ...]
    width: timedelta
    out_of_range: int = 0

    @property
    def gap_count(self) -> int:
        return sum(1 for bucket in self.buckets if bucket.is_gap)


def parse_record(record: object) -> MetricPoint:
    """Build a :class:`MetricPoint` from a ``{"timestamp", "value"}`` mapping.

    ``timestamp`` may be an aware ``datetime`` or an ISO-8601 string with an
    explicit offset (``Z`` is accepted). ``value`` must be a finite number.
    """
    if not isinstance(record, Mapping):
        raise WindowRollupError(f"record must be a mapping, got {type(record).__name__}")
    missing = [key for key in ("timestamp", "value") if key not in record]
    if missing:
        raise WindowRollupError(f"record is missing required field(s): {', '.join(missing)}")
    raw_ts = record["timestamp"]
    if isinstance(raw_ts, str):
        try:
            raw_ts = datetime.fromisoformat(raw_ts)
        except ValueError as exc:
            raise WindowRollupError(f"timestamp is not valid ISO-8601: {record['timestamp']!r}") from exc
    return MetricPoint(timestamp=raw_ts, value=record["value"])


def parse_records(records: Iterable[object]) -> list[MetricPoint]:
    """Parse every record, reporting the index of the first malformed one."""
    points: list[MetricPoint] = []
    for index, record in enumerate(records):
        try:
            points.append(parse_record(record))
        except WindowRollupError as exc:
            raise WindowRollupError(f"record {index}: {exc}") from exc
    return points


def percentile(values: Iterable[float], pct: float) -> float:
    """Return the nearest-rank percentile of ``values`` (0 < pct <= 100)."""
    if isinstance(pct, bool) or not isinstance(pct, (int, float)) or not 0 < pct <= 100:
        raise WindowRollupError(f"pct must be a number in (0, 100], got {pct!r}")
    ordered = sorted(values)
    if not ordered:
        raise WindowRollupError("percentile of an empty sequence is undefined")
    rank = math.ceil(pct / 100 * len(ordered))
    return ordered[rank - 1]


def rollup_fixed(
    points: Iterable[MetricPoint],
    *,
    start: datetime,
    end: datetime,
    width: timedelta,
    max_buckets: int = DEFAULT_MAX_BUCKETS,
) -> RollupResult:
    """Roll ``points`` into windows tiling ``[start, end)`` exactly.

    ``end - start`` must be a positive whole multiple of ``width``. Every
    window in the range is emitted, populated or not.
    """
    _require_width(width)
    _require_max_buckets(max_buckets)
    start = _require_utc(start, "start")
    end = _require_utc(end, "end")
    if end <= start:
        raise WindowRollupError("end must be later than start")
    span = end - start
    if span % width:
        raise WindowRollupError("end - start must be a whole multiple of width")
    bucket_count = span // width
    if bucket_count > max_buckets:
        raise WindowRollupError(f"range needs {bucket_count} buckets, exceeding max_buckets={max_buckets}")

    grouped: dict[int, list[float]] = {}
    out_of_range = 0
    for point in _require_points(points):
        if not start <= point.timestamp < end:
            out_of_range += 1
            continue
        grouped.setdefault((point.timestamp - start) // width, []).append(point.value)

    buckets = tuple(
        _summarize(start + index * width, width, grouped.get(index, []))
        for index in range(bucket_count)
    )
    return RollupResult(buckets=buckets, width=width, out_of_range=out_of_range)


def rollup_tumbling(
    points: Iterable[MetricPoint],
    *,
    width: timedelta,
    origin: datetime = EPOCH,
    max_buckets: int = DEFAULT_MAX_BUCKETS,
) -> RollupResult:
    """Roll ``points`` into ``origin``-aligned windows spanning the data.

    Output runs from the window holding the earliest point to the window
    holding the latest one, with interior gaps filled. No points yields an
    empty result.
    """
    _require_width(width)
    _require_max_buckets(max_buckets)
    origin = _require_utc(origin, "origin")

    grouped: dict[int, list[float]] = {}
    for point in _require_points(points):
        grouped.setdefault((point.timestamp - origin) // width, []).append(point.value)
    if not grouped:
        return RollupResult(buckets=(), width=width)

    first, last = min(grouped), max(grouped)
    bucket_count = last - first + 1
    if bucket_count > max_buckets:
        raise WindowRollupError(f"data spans {bucket_count} buckets, exceeding max_buckets={max_buckets}")

    buckets = tuple(
        _summarize(origin + index * width, width, grouped.get(index, []))
        for index in range(first, last + 1)
    )
    return RollupResult(buckets=buckets, width=width)


def _summarize(start: datetime, width: timedelta, values: list[float]) -> WindowBucket:
    end = start + width
    if not values:
        return WindowBucket(start, end, 0, 0.0, None, None, None, None, None)
    total = math.fsum(values)
    return WindowBucket(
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


def _require_utc(value: object, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise WindowRollupError(f"{name} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise WindowRollupError(f"{name} must be timezone-aware")
    return value.astimezone(timezone.utc)


def _require_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WindowRollupError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise WindowRollupError(f"{name} must be finite, got {value!r}")
    return float(value)


def _require_width(width: object) -> None:
    if not isinstance(width, timedelta):
        raise WindowRollupError(f"width must be a timedelta, got {type(width).__name__}")
    if width <= timedelta(0):
        raise WindowRollupError("width must be positive")


def _require_max_buckets(max_buckets: object) -> None:
    if isinstance(max_buckets, bool) or not isinstance(max_buckets, int) or max_buckets < 1:
        raise WindowRollupError(f"max_buckets must be a positive int, got {max_buckets!r}")


def _require_points(points: Iterable[MetricPoint]) -> list[MetricPoint]:
    checked = list(points)
    for index, point in enumerate(checked):
        if not isinstance(point, MetricPoint):
            raise WindowRollupError(f"point {index} must be a MetricPoint, got {type(point).__name__}")
    return checked
