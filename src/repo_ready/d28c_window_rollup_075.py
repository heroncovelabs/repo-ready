"""Fixed and tumbling UTC time-window metric rollups (variant d28c-075).

Records are mappings with ``timestamp``, ``metric`` and ``value`` keys.
Timestamps may be timezone-aware datetimes, ISO-8601 strings with an offset,
or epoch seconds; all are normalised to UTC. Windows are half-open
``[start, end)``, tumbling windows are aligned to whole multiples of the window
size since the Unix epoch, and percentiles use the nearest-rank method so every
summary is an observed value and results are fully deterministic.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
MAX_BUCKETS = 100_000
REQUIRED_FIELDS = ("timestamp", "metric", "value")


@dataclass(frozen=True)
class MetricPoint:
    """A validated observation with a UTC timestamp."""

    timestamp: datetime
    metric: str
    value: float


@dataclass(frozen=True)
class WindowRollup:
    """Summary of one metric over one ``[start, end)`` window.

    Gap-filled windows have ``count == 0``, ``total == 0.0`` and ``None`` for
    every statistic that is undefined without observations.
    """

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
        return self.count == 0


def parse_timestamp(raw: object) -> datetime:
    """Normalise an aware datetime, ISO-8601 string or epoch seconds to UTC."""
    if isinstance(raw, bool):
        raise ValueError("timestamp must not be a boolean")
    if isinstance(raw, datetime):
        moment = raw
    elif isinstance(raw, str):
        try:
            moment = datetime.fromisoformat(raw.strip())
        except ValueError as exc:
            raise ValueError(f"invalid ISO-8601 timestamp: {raw!r}") from exc
    elif isinstance(raw, (int, float)):
        if not math.isfinite(raw):
            raise ValueError(f"epoch timestamp must be finite: {raw!r}")
        try:
            return EPOCH + timedelta(seconds=raw)
        except OverflowError as exc:
            raise ValueError(f"epoch timestamp out of range: {raw!r}") from exc
    else:
        raise ValueError(f"unsupported timestamp type: {type(raw).__name__}")
    if moment.utcoffset() is None:
        raise ValueError(f"timestamp must be timezone-aware: {raw!r}")
    return moment.astimezone(timezone.utc)


def parse_record(record: object) -> MetricPoint:
    """Validate one raw record and return it as a :class:`MetricPoint`."""
    if not isinstance(record, Mapping):
        raise ValueError(f"record must be a mapping, got {type(record).__name__}")
    missing = [field for field in REQUIRED_FIELDS if field not in record]
    if missing:
        raise ValueError(f"record is missing required field(s): {', '.join(missing)}")
    metric = record["metric"]
    if not isinstance(metric, str) or not metric.strip():
        raise ValueError(f"metric must be a non-empty string: {metric!r}")
    value = record["value"]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"value must be a finite number: {value!r}")
    return MetricPoint(parse_timestamp(record["timestamp"]), metric.strip(), float(value))


def percentile(values: Iterable[float], q: float) -> float:
    """Return the nearest-rank ``q``-th percentile (``0 < q <= 100``)."""
    if isinstance(q, bool) or not isinstance(q, (int, float)) or not 0 < q <= 100:
        raise ValueError(f"percentile must be in (0, 100]: {q!r}")
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile of empty data is undefined")
    rank = math.ceil(q * len(ordered) / 100)
    return ordered[rank - 1]


def rollup_fixed(
    records: Iterable[Mapping[str, object]],
    *,
    start: object,
    end: object,
) -> list[WindowRollup]:
    """Summarise every metric over the single window ``[start, end)``.

    Metrics whose observations all fall outside the window still get a
    gap-filled row. Results are ordered by metric name.
    """
    lower, upper = _parse_bounds(start, end)
    points = [parse_record(record) for record in records]
    grouped: dict[str, list[float]] = {point.metric: [] for point in points}
    for point in points:
        if lower <= point.timestamp < upper:
            grouped[point.metric].append(point.value)
    return [_summarise(metric, lower, upper, grouped[metric]) for metric in sorted(grouped)]


def rollup_tumbling(
    records: Iterable[Mapping[str, object]],
    *,
    window_seconds: int,
    start: object = None,
    end: object = None,
) -> list[WindowRollup]:
    """Summarise every metric over consecutive epoch-aligned windows.

    Without bounds the windows span the data from the first to the last
    observation; with bounds (both required, aligned to ``window_seconds``)
    they span exactly ``[start, end)`` and observations outside are ignored.
    Missing windows are gap-filled for every metric seen in the input, and
    results are ordered by metric name, then window start.
    """
    if isinstance(window_seconds, bool) or not isinstance(window_seconds, int) or window_seconds <= 0:
        raise ValueError(f"window_seconds must be a positive integer: {window_seconds!r}")
    if (start is None) != (end is None):
        raise ValueError("start and end must be given together")
    size = timedelta(seconds=window_seconds)
    if start is not None:
        lower, upper = _parse_bounds(start, end)
        for name, bound in (("start", lower), ("end", upper)):
            if (bound - EPOCH) % size:
                raise ValueError(f"{name} must be aligned to {window_seconds}s windows: {bound.isoformat()}")
    points = [parse_record(record) for record in records]
    if not points:
        return []

    if start is None:
        first = (min(point.timestamp for point in points) - EPOCH) // size
        stop = (max(point.timestamp for point in points) - EPOCH) // size + 1
    else:
        first = (lower - EPOCH) // size
        stop = (upper - EPOCH) // size
    if stop - first > MAX_BUCKETS:
        raise ValueError(f"rollup spans {stop - first} windows, more than the limit of {MAX_BUCKETS}")

    buckets: dict[str, dict[int, list[float]]] = {point.metric: defaultdict(list) for point in points}
    for point in points:
        index = (point.timestamp - EPOCH) // size
        if first <= index < stop:
            buckets[point.metric][index].append(point.value)

    rollups = []
    for metric in sorted(buckets):
        for index in range(first, stop):
            window_start = EPOCH + index * size
            rollups.append(_summarise(metric, window_start, window_start + size, buckets[metric].get(index, [])))
    return rollups


def _parse_bounds(start: object, end: object) -> tuple[datetime, datetime]:
    lower = parse_timestamp(start)
    upper = parse_timestamp(end)
    if lower >= upper:
        raise ValueError(f"start must be before end: {lower.isoformat()} >= {upper.isoformat()}")
    return lower, upper


def _summarise(metric: str, start: datetime, end: datetime, values: list[float]) -> WindowRollup:
    if not values:
        return WindowRollup(metric, start, end, 0, 0.0, None, None, None, None, None)
    ordered = sorted(values)
    total = math.fsum(ordered)
    return WindowRollup(
        metric=metric,
        start=start,
        end=end,
        count=len(ordered),
        total=total,
        minimum=ordered[0],
        maximum=ordered[-1],
        mean=total / len(ordered),
        p50=percentile(ordered, 50),
        p95=percentile(ordered, 95),
    )
