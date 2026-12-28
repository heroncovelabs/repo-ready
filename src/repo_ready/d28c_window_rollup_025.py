"""Fixed and tumbling UTC time-window metric rollups (variant d28c-025).

Samples are bucketed into contiguous, non-overlapping, half-open windows
``[start, end)`` of ``window_s`` whole seconds:

* ``WindowMode.FIXED`` aligns window boundaries to the Unix epoch, so an
  hourly window always starts on the hour (UTC).
* ``WindowMode.TUMBLING`` aligns window boundaries to an origin: the explicit
  ``start`` if given, otherwise the earliest sample timestamp.

Every bucket reports count, sum, min, max, mean, p50 and p95 (linear
interpolation between closest ranks).  Windows without samples between the
first and last emitted window are gap-filled with ``count == 0`` and ``None``
statistics unless ``fill_missing=False``.  Buckets are always returned in
ascending start order.

Input is validated strictly: malformed samples or records raise
``ValueError``/``TypeError`` instead of being skipped.  Only the standard
library is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any

__all__ = [
    "Sample",
    "WindowBucket",
    "WindowMode",
    "percentile",
    "rollup_windows",
    "samples_from_records",
]

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_MICROSECOND = timedelta(microseconds=1)
_US_PER_S = 1_000_000


class WindowMode(str, Enum):
    """How window boundaries are aligned."""

    FIXED = "fixed"
    TUMBLING = "tumbling"


@dataclass(frozen=True)
class Sample:
    """One metric observation at a timezone-aware instant."""

    timestamp: datetime
    value: float

    def __post_init__(self) -> None:
        if not isinstance(self.timestamp, datetime):
            raise TypeError("timestamp must be a datetime")
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise ValueError("timestamp must be timezone-aware")
        _check_finite_number(self.value, "value")
        object.__setattr__(self, "timestamp", self.timestamp.astimezone(timezone.utc))
        object.__setattr__(self, "value", float(self.value))


@dataclass(frozen=True)
class WindowBucket:
    """Rollup of the samples falling in ``[start, end)``.

    Statistics are ``None`` when the bucket is a gap (``count == 0``).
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


def percentile(values: Iterable[float], q: float) -> float:
    """Return the ``q``-th percentile (0-100) of ``values`` by linear interpolation."""
    if isinstance(q, bool) or not isinstance(q, (int, float)) or not 0 <= q <= 100:
        raise ValueError("q must be a number between 0 and 100")
    ordered = sorted(values)
    if not ordered:
        raise ValueError("values must not be empty")
    rank = (len(ordered) - 1) * q / 100
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return float(ordered[lower])
    fraction = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def samples_from_records(records: Iterable[Mapping[str, Any]]) -> tuple[Sample, ...]:
    """Build samples from mappings with ``timestamp`` and ``value`` keys.

    ``timestamp`` may be an aware ``datetime``, an ISO-8601 string with a UTC
    offset (``Z`` accepted) or epoch seconds as an int/float.  Any malformed
    record raises ``ValueError`` naming its index.
    """
    samples = []
    for index, record in enumerate(records):
        try:
            if not isinstance(record, Mapping):
                raise ValueError("record must be a mapping")
            missing = {"timestamp", "value"} - record.keys()
            if missing:
                raise ValueError(f"missing keys: {', '.join(sorted(missing))}")
            samples.append(Sample(_parse_timestamp(record["timestamp"]), record["value"]))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"record {index}: {exc}") from None
    return tuple(samples)


def rollup_windows(
    samples: Iterable[Sample],
    *,
    window_s: int,
    mode: WindowMode = WindowMode.FIXED,
    start: datetime | None = None,
    end: datetime | None = None,
    fill_missing: bool = True,
) -> tuple[WindowBucket, ...]:
    """Roll ``samples`` up into UTC windows of ``window_s`` seconds.

    ``start`` and ``end`` optionally bound the half-open range of interest;
    samples outside it are ignored and every window overlapping it is emitted
    (gap-filled when ``fill_missing``).  Without bounds, windows span from the
    earliest to the latest sample.  Empty input without bounds yields ``()``.
    """
    if isinstance(window_s, bool) or not isinstance(window_s, int) or window_s <= 0:
        raise ValueError("window_s must be a positive integer")
    mode = WindowMode(mode)
    if not isinstance(fill_missing, bool):
        raise TypeError("fill_missing must be a bool")
    start_us = None if start is None else _to_micros(start, "start")
    end_us = None if end is None else _to_micros(end, "end")
    if start_us is not None and end_us is not None and start_us >= end_us:
        raise ValueError("start must be earlier than end")

    points: list[tuple[int, float]] = []
    for index, sample in enumerate(samples):
        if not isinstance(sample, Sample):
            raise TypeError(f"samples[{index}] must be a Sample")
        ts = _to_micros(sample.timestamp, "timestamp")
        if start_us is not None and ts < start_us:
            continue
        if end_us is not None and ts >= end_us:
            continue
        points.append((ts, sample.value))

    first_us = start_us if start_us is not None else min((ts for ts, _ in points), default=None)
    last_us = end_us - 1 if end_us is not None else max((ts for ts, _ in points), default=None)
    if first_us is None or last_us is None:
        return ()

    width_us = window_s * _US_PER_S
    if mode is WindowMode.FIXED:
        origin_us = 0
    else:
        origin_us = first_us
    first_index = (first_us - origin_us) // width_us
    last_index = (last_us - origin_us) // width_us

    grouped: dict[int, list[float]] = {}
    for ts, value in points:
        grouped.setdefault((ts - origin_us) // width_us, []).append(value)

    indices = range(first_index, last_index + 1) if fill_missing else sorted(grouped)
    buckets = []
    for index in indices:
        bucket_start = origin_us + index * width_us
        buckets.append(_build_bucket(bucket_start, bucket_start + width_us, grouped.get(index, [])))
    return tuple(buckets)


def _build_bucket(start_us: int, end_us: int, values: list[float]) -> WindowBucket:
    start = _from_micros(start_us)
    end = _from_micros(end_us)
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


def _check_finite_number(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def _parse_timestamp(raw: object) -> datetime:
    if isinstance(raw, datetime):
        return raw
    if isinstance(raw, str):
        try:
            parsed = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
        except ValueError:
            raise ValueError("timestamp is not valid ISO-8601") from None
        if parsed.tzinfo is None:
            raise ValueError("timestamp must include a UTC offset")
        return parsed
    _check_finite_number(raw, "timestamp")
    try:
        return _EPOCH + timedelta(seconds=raw)
    except OverflowError:
        raise ValueError("timestamp is out of range") from None


def _to_micros(moment: datetime, name: str) -> int:
    if not isinstance(moment, datetime):
        raise TypeError(f"{name} must be a datetime")
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return (moment - _EPOCH) // _MICROSECOND


def _from_micros(micros: int) -> datetime:
    return _EPOCH + timedelta(microseconds=micros)
