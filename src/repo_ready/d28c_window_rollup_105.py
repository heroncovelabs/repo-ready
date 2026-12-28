"""Fixed and tumbling UTC time-window rollups for metric samples (variant d28c-105).

Each record is a mapping with a ``timestamp`` and a numeric ``value``::

    {"timestamp": "2024-01-01T00:00:30Z", "value": 12.5}

``timestamp`` may be a timezone-aware :class:`~datetime.datetime`, an ISO 8601
string with an explicit UTC offset (``Z`` is accepted), or a number of seconds
since the Unix epoch.  ``value`` must be a finite ``int`` or ``float`` (booleans
are rejected).  Validation is strict: any malformed record raises
:class:`WindowRollupError` naming the record index, without echoing input
values.

``fixed_window_rollup`` covers an explicit ``[start, end)`` range and
``tumbling_window_rollup`` covers the span of the samples, with windows aligned
to an origin.  Both emit one bucket per window in chronological order, filling
windows that received no samples with empty buckets.  Percentiles use linear
interpolation between closest ranks, so results are independent of input order.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

UNIX_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


class WindowRollupError(ValueError):
    """Raised when rollup inputs or parameters are invalid."""


@dataclass(frozen=True)
class MetricSample:
    """A single validated metric observation at a UTC instant."""

    timestamp: datetime
    value: float


@dataclass(frozen=True)
class WindowBucket:
    """Summary of the samples falling in the window ``[start, end)``.

    Gap-filled buckets have ``count == 0``, ``total == 0.0`` and ``None`` for
    every statistic that is undefined without samples.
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
    """Chronologically ordered buckets plus the number of samples outside the range."""

    buckets: tuple[WindowBucket, ...]
    dropped: int


def parse_samples(records: Iterable[Mapping[str, Any]]) -> tuple[MetricSample, ...]:
    """Validate ``records`` and return them as :class:`MetricSample` values."""
    if isinstance(records, (str, bytes, Mapping)):
        raise WindowRollupError("records must be an iterable of mappings")
    samples = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise WindowRollupError(f"record {index} is not a mapping")
        if "timestamp" not in record or "value" not in record:
            raise WindowRollupError(f"record {index} needs 'timestamp' and 'value'")
        timestamp = _parse_timestamp(record["timestamp"], index)
        value = _parse_value(record["value"], index)
        samples.append(MetricSample(timestamp=timestamp, value=value))
    return tuple(samples)


def percentile(values: Sequence[float], q: float) -> float:
    """Return the ``q``-th percentile (0-100) of ``values`` by linear interpolation."""
    if not values:
        raise WindowRollupError("percentile of an empty sequence is undefined")
    if isinstance(q, bool) or not isinstance(q, (int, float)) or not 0 <= q <= 100:
        raise WindowRollupError("q must be a number between 0 and 100")
    ordered = sorted(values)
    rank = (len(ordered) - 1) * q / 100
    lower = math.floor(rank)
    upper = math.ceil(rank)
    fraction = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def fixed_window_rollup(
    records: Iterable[Mapping[str, Any]],
    *,
    start: datetime,
    end: datetime,
    width: timedelta,
) -> RollupResult:
    """Roll ``records`` up into consecutive ``width`` windows covering ``[start, end)``.

    ``end - start`` must be a whole multiple of ``width``.  Samples outside the
    range are not bucketed and are counted in :attr:`RollupResult.dropped`.
    """
    start_utc = _require_aware(start, "start")
    end_utc = _require_aware(end, "end")
    _require_width(width)
    if end_utc <= start_utc:
        raise WindowRollupError("end must be after start")
    span = end_utc - start_utc
    if span % width:
        raise WindowRollupError("end - start must be a whole multiple of width")

    samples = parse_samples(records)
    window_count = span // width
    grouped: dict[int, list[float]] = {}
    dropped = 0
    for sample in samples:
        if not start_utc <= sample.timestamp < end_utc:
            dropped += 1
            continue
        grouped.setdefault((sample.timestamp - start_utc) // width, []).append(sample.value)
    buckets = _build_buckets(grouped, start_utc, width, 0, window_count)
    return RollupResult(buckets=buckets, dropped=dropped)


def tumbling_window_rollup(
    records: Iterable[Mapping[str, Any]],
    *,
    width: timedelta,
    origin: datetime = UNIX_EPOCH,
) -> RollupResult:
    """Roll ``records`` up into ``width`` windows aligned to ``origin``.

    Buckets span from the window holding the earliest sample to the window
    holding the latest one, with empty windows in between gap-filled.  Empty
    input yields no buckets.
    """
    _require_width(width)
    origin_utc = _require_aware(origin, "origin")
    samples = parse_samples(records)
    if not samples:
        return RollupResult(buckets=(), dropped=0)

    grouped: dict[int, list[float]] = {}
    for sample in samples:
        grouped.setdefault((sample.timestamp - origin_utc) // width, []).append(sample.value)
    first = min(grouped)
    last = max(grouped)
    buckets = _build_buckets(grouped, origin_utc, width, first, last + 1)
    return RollupResult(buckets=buckets, dropped=0)


def _build_buckets(
    grouped: Mapping[int, list[float]],
    anchor: datetime,
    width: timedelta,
    first: int,
    stop: int,
) -> tuple[WindowBucket, ...]:
    return tuple(
        _summarize(anchor + width * index, anchor + width * (index + 1), grouped.get(index, []))
        for index in range(first, stop)
    )


def _summarize(start: datetime, end: datetime, values: Sequence[float]) -> WindowBucket:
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


def _parse_timestamp(raw: Any, index: int) -> datetime:
    if isinstance(raw, datetime):
        if raw.tzinfo is None or raw.utcoffset() is None:
            raise WindowRollupError(f"record {index} timestamp must be timezone-aware")
        return raw.astimezone(timezone.utc)
    if isinstance(raw, str):
        try:
            parsed = datetime.fromisoformat(raw)
        except ValueError:
            raise WindowRollupError(f"record {index} timestamp is not ISO 8601") from None
        if parsed.tzinfo is None:
            raise WindowRollupError(f"record {index} timestamp must include a UTC offset")
        return parsed.astimezone(timezone.utc)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        if not math.isfinite(raw):
            raise WindowRollupError(f"record {index} timestamp must be finite")
        try:
            return UNIX_EPOCH + timedelta(seconds=raw)
        except OverflowError:
            raise WindowRollupError(f"record {index} timestamp is out of range") from None
    raise WindowRollupError(f"record {index} timestamp has an unsupported type")


def _parse_value(raw: Any, index: int) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise WindowRollupError(f"record {index} value must be a number")
    try:
        value = float(raw)
    except OverflowError:
        raise WindowRollupError(f"record {index} value is out of range") from None
    if not math.isfinite(value):
        raise WindowRollupError(f"record {index} value must be finite")
    return value


def _require_aware(moment: Any, name: str) -> datetime:
    if not isinstance(moment, datetime):
        raise WindowRollupError(f"{name} must be a datetime")
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise WindowRollupError(f"{name} must be timezone-aware")
    return moment.astimezone(timezone.utc)


def _require_width(width: Any) -> None:
    if not isinstance(width, timedelta):
        raise WindowRollupError("width must be a timedelta")
    if width <= timedelta(0):
        raise WindowRollupError("width must be positive")
