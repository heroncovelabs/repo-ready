"""Window rollup (variant d28c-145): UTC time-window metric summaries.

Metric samples are grouped into contiguous, non-overlapping windows of a fixed
width and each window is summarised with its count, sum, min, max, mean and
nearest-rank p50/p95.  Two layouts are supported:

* :func:`rollup_tumbling` aligns windows to the Unix epoch, so the same sample
  always lands in the same window regardless of the other samples.
* :func:`rollup_fixed` anchors windows at an explicit ``start`` and covers the
  half-open range ``[start, end)``; samples outside that range are ignored.

Windows without samples between the first and last window are emitted as
empty buckets (``count == 0`` and ``None`` statistics) unless gap filling is
disabled.  Output is always ordered by window start, and timestamps are
handled as integer microseconds so window boundaries are exact.

Records may be :class:`MetricPoint` instances or mappings with ``timestamp``
and ``value`` keys.  A timestamp is a timezone-aware :class:`datetime` or
Unix epoch seconds (``int`` or ``float``); a value is a finite ``int`` or
``float``.  Booleans, naive datetimes, NaN and infinities are rejected with
:class:`ValueError` or :class:`TypeError`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

MAX_BUCKETS = 100_000

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_MICROS_PER_SECOND = 1_000_000
_ONE_MICROSECOND = timedelta(microseconds=1)


@dataclass(frozen=True)
class MetricPoint:
    """A single metric sample at a UTC instant."""

    timestamp: datetime
    value: float


@dataclass(frozen=True)
class WindowBucket:
    """Summary of the samples in the half-open window ``[start, end)``."""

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
        """Return ``True`` when the window holds no samples."""
        return self.count == 0


def percentile(values: Iterable[float], pct: float) -> float:
    """Return the nearest-rank ``pct`` percentile of ``values``.

    ``pct`` must lie in ``(0, 100]`` and ``values`` must not be empty.
    """
    if isinstance(pct, bool) or not isinstance(pct, (int, float)):
        raise TypeError("pct must be a number")
    if not 0 < pct <= 100:
        raise ValueError("pct must be in (0, 100]")
    ordered = sorted(values)
    if not ordered:
        raise ValueError("values must not be empty")
    rank = math.ceil(pct / 100 * len(ordered))
    return ordered[max(rank, 1) - 1]


def rollup_tumbling(
    records: Iterable[MetricPoint | Mapping[str, object]],
    width_seconds: int,
    *,
    fill_gaps: bool = True,
) -> list[WindowBucket]:
    """Roll ``records`` up into epoch-aligned windows of ``width_seconds``.

    Windows span from the one holding the earliest sample to the one holding
    the latest sample.  An empty input yields an empty list.
    """
    width = _validate_width(width_seconds)
    samples = _normalize_records(records)
    if not samples:
        return []
    first = min(ts for ts, _ in samples) // width * width
    last = max(ts for ts, _ in samples) // width * width + width
    return _build_buckets(samples, first, last, width, fill_gaps)


def rollup_fixed(
    records: Iterable[MetricPoint | Mapping[str, object]],
    width_seconds: int,
    *,
    start: datetime,
    end: datetime,
    fill_gaps: bool = True,
) -> list[WindowBucket]:
    """Roll ``records`` up into windows anchored at ``start`` covering ``[start, end)``.

    ``end - start`` must be a positive whole multiple of ``width_seconds``.
    Samples outside the range are ignored, so every window in the range is
    emitted (as an empty bucket when it has no samples) if ``fill_gaps``.
    """
    width = _validate_width(width_seconds)
    lo = _datetime_to_micros(start, "start")
    hi = _datetime_to_micros(end, "end")
    if hi <= lo:
        raise ValueError("end must be after start")
    if (hi - lo) % width:
        raise ValueError("end - start must be a whole multiple of width_seconds")
    samples = [(ts, v) for ts, v in _normalize_records(records) if lo <= ts < hi]
    return _build_buckets(samples, lo, hi, width, fill_gaps)


def _build_buckets(
    samples: list[tuple[int, float]],
    lo: int,
    hi: int,
    width: int,
    fill_gaps: bool,
) -> list[WindowBucket]:
    if (hi - lo) // width > MAX_BUCKETS:
        raise ValueError(f"rollup would produce more than {MAX_BUCKETS} buckets")
    grouped: dict[int, list[float]] = {}
    for ts, value in samples:
        grouped.setdefault(lo + (ts - lo) // width * width, []).append(value)
    buckets = []
    for bucket_start in range(lo, hi, width):
        values = grouped.get(bucket_start)
        if values is None and not fill_gaps:
            continue
        buckets.append(_summarize(bucket_start, bucket_start + width, values or []))
    return buckets


def _summarize(start: int, end: int, values: list[float]) -> WindowBucket:
    ordered = sorted(values)
    if not ordered:
        return WindowBucket(
            start=_micros_to_datetime(start),
            end=_micros_to_datetime(end),
            count=0,
            total=0.0,
            minimum=None,
            maximum=None,
            mean=None,
            p50=None,
            p95=None,
        )
    total = math.fsum(ordered)
    return WindowBucket(
        start=_micros_to_datetime(start),
        end=_micros_to_datetime(end),
        count=len(ordered),
        total=total,
        minimum=ordered[0],
        maximum=ordered[-1],
        mean=total / len(ordered),
        p50=percentile(ordered, 50),
        p95=percentile(ordered, 95),
    )


def _validate_width(width_seconds: int) -> int:
    if isinstance(width_seconds, bool) or not isinstance(width_seconds, int):
        raise TypeError("width_seconds must be an int")
    if width_seconds <= 0:
        raise ValueError("width_seconds must be positive")
    return width_seconds * _MICROS_PER_SECOND


def _normalize_records(
    records: Iterable[MetricPoint | Mapping[str, object]],
) -> list[tuple[int, float]]:
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of records")
    samples = []
    for index, record in enumerate(records):
        if isinstance(record, MetricPoint):
            raw_ts: object = record.timestamp
            raw_value: object = record.value
        elif isinstance(record, Mapping):
            missing = [key for key in ("timestamp", "value") if key not in record]
            if missing:
                raise ValueError(f"record {index} is missing {', '.join(missing)}")
            raw_ts, raw_value = record["timestamp"], record["value"]
        else:
            raise TypeError(f"record {index} must be a MetricPoint or mapping")
        samples.append(
            (_timestamp_to_micros(raw_ts, index), _validate_value(raw_value, index))
        )
    return samples


def _timestamp_to_micros(raw: object, index: int) -> int:
    if isinstance(raw, datetime):
        return _datetime_to_micros(raw, f"record {index} timestamp")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise TypeError(f"record {index} timestamp must be a datetime or epoch seconds")
    if isinstance(raw, float) and not math.isfinite(raw):
        raise ValueError(f"record {index} timestamp must be finite")
    if isinstance(raw, int):
        return raw * _MICROS_PER_SECOND
    return round(raw * _MICROS_PER_SECOND)


def _datetime_to_micros(raw: object, label: str) -> int:
    if not isinstance(raw, datetime):
        raise TypeError(f"{label} must be a datetime")
    if raw.tzinfo is None or raw.utcoffset() is None:
        raise ValueError(f"{label} must be timezone-aware")
    return (raw - _EPOCH) // _ONE_MICROSECOND


def _micros_to_datetime(micros: int) -> datetime:
    return _EPOCH + timedelta(microseconds=micros)


def _validate_value(raw: object, index: int) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise TypeError(f"record {index} value must be a number")
    try:
        value = float(raw)
    except OverflowError:
        raise ValueError(f"record {index} value must be finite") from None
    if not math.isfinite(value):
        raise ValueError(f"record {index} value must be finite")
    return value
