"""Roll metric samples up into fixed or tumbling UTC time windows (variant d28c-095).

Pure standard library.  Each input record is a mapping with:

- ``timestamp``: a timezone-aware :class:`~datetime.datetime`, an ISO-8601
  string with an explicit offset (``Z`` allowed), or epoch seconds as
  ``int``/``float``; naive datetimes are rejected;
- ``value``: a finite ``int`` or ``float`` (``bool`` is rejected).

Two rollups are offered:

- :func:`rollup_tumbling` aligns windows of ``window_s`` seconds to ``origin``
  (the Unix epoch by default) and covers the first through the last occupied
  window;
- :func:`rollup_fixed` covers the explicit half-open range ``[start, end)``,
  whose length must be a whole number of windows; samples outside it are
  ignored.

Windows without samples are gap-filled with ``count == 0`` and ``None``
statistics.  Buckets are returned in ascending start order and summaries are
computed from sorted values, so the output never depends on input order.
Percentiles use linear interpolation between closest ranks.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "EPOCH",
    "WindowBucket",
    "percentile",
    "rollup_fixed",
    "rollup_tumbling",
]

EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


@dataclass(frozen=True)
class WindowBucket:
    """Summary of the samples in the half-open window ``[start, end)``.

    ``start`` and ``end`` are UTC datetimes.  The statistics are ``None`` for
    gap-filled windows, which have ``count == 0``.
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


def percentile(values: Sequence[float], q: float) -> float:
    """Return the ``q``-th percentile (0-100) of ``values`` by linear interpolation."""
    if not values:
        raise ValueError("percentile of empty sequence")
    if isinstance(q, bool) or not isinstance(q, (int, float)) or not 0 <= q <= 100:
        raise ValueError(f"percentile q must be a number in [0, 100], got {q!r}")
    ordered = sorted(values)
    rank = (len(ordered) - 1) * q / 100
    low = math.floor(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def rollup_tumbling(
    records: Iterable[Mapping[str, object]],
    *,
    window_s: int,
    origin: datetime | str | int | float = EPOCH,
) -> list[WindowBucket]:
    """Roll ``records`` into ``window_s``-second windows aligned to ``origin``.

    Returns one bucket per window from the earliest through the latest sample,
    gap-filling empty windows; an empty input yields an empty list.
    """
    width = _window(window_s)
    anchor = _parse_timestamp(origin, "origin")
    samples = _parse_records(records)
    if not samples:
        return []
    first = _align(min(ts for ts, _ in samples), anchor, width)
    last = _align(max(ts for ts, _ in samples), anchor, width)
    count = (last - first) // width + 1
    return _build_buckets(samples, first, width, count)


def rollup_fixed(
    records: Iterable[Mapping[str, object]],
    *,
    start: datetime | str | int | float,
    end: datetime | str | int | float,
    window_s: int,
) -> list[WindowBucket]:
    """Roll ``records`` into consecutive ``window_s``-second windows over ``[start, end)``.

    Every window in the range is returned, gap-filled when empty.  Samples
    outside the range are ignored, but are still validated.
    """
    width = _window(window_s)
    lower = _parse_timestamp(start, "start")
    upper = _parse_timestamp(end, "end")
    if upper <= lower:
        raise ValueError("end must be after start")
    if (upper - lower) % width:
        raise ValueError("range from start to end must be a whole number of windows")
    samples = [(ts, value) for ts, value in _parse_records(records) if lower <= ts < upper]
    return _build_buckets(samples, lower, width, (upper - lower) // width)


def _window(window_s: object) -> timedelta:
    if isinstance(window_s, bool) or not isinstance(window_s, int) or window_s <= 0:
        raise ValueError(f"window_s must be a positive integer, got {window_s!r}")
    return timedelta(seconds=window_s)


def _align(ts: datetime, anchor: datetime, width: timedelta) -> datetime:
    return anchor + ((ts - anchor) // width) * width


def _build_buckets(
    samples: list[tuple[datetime, float]],
    first: datetime,
    width: timedelta,
    count: int,
) -> list[WindowBucket]:
    grouped: list[list[float]] = [[] for _ in range(count)]
    for ts, value in samples:
        grouped[(ts - first) // width].append(value)
    return [
        _summarise(first + index * width, first + (index + 1) * width, values)
        for index, values in enumerate(grouped)
    ]


def _summarise(start: datetime, end: datetime, values: list[float]) -> WindowBucket:
    if not values:
        return WindowBucket(start, end, 0, 0.0, None, None, None, None, None)
    ordered = sorted(values)
    total = math.fsum(ordered)
    return WindowBucket(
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


def _parse_records(records: Iterable[Mapping[str, object]]) -> list[tuple[datetime, float]]:
    samples: list[tuple[datetime, float]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record {index} must be a mapping, got {type(record).__name__}")
        if "timestamp" not in record or "value" not in record:
            raise ValueError(f"record {index} must have 'timestamp' and 'value'")
        ts = _parse_timestamp(record["timestamp"], f"record {index} timestamp")
        samples.append((ts, _parse_value(record["value"], index)))
    return samples


def _parse_timestamp(raw: object, label: str) -> datetime:
    if isinstance(raw, datetime):
        parsed = raw
    elif isinstance(raw, str):
        try:
            parsed = datetime.fromisoformat(raw.strip())
        except ValueError:
            raise ValueError(f"{label} is not an ISO-8601 timestamp: {raw!r}") from None
    elif isinstance(raw, (int, float)) and not isinstance(raw, bool):
        if not math.isfinite(raw):
            raise ValueError(f"{label} must be finite, got {raw!r}")
        try:
            return EPOCH + timedelta(seconds=raw)
        except OverflowError:
            raise ValueError(f"{label} is out of range: {raw!r}") from None
    else:
        raise ValueError(f"{label} must be a datetime, ISO string or epoch seconds, got {raw!r}")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{label} must be timezone-aware: {raw!r}")
    return parsed.astimezone(timezone.utc)


def _parse_value(raw: object, index: int) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"record {index} value must be a number, got {raw!r}")
    try:
        value = float(raw)
    except OverflowError:
        raise ValueError(f"record {index} value is out of range: {raw!r}") from None
    if not math.isfinite(value):
        raise ValueError(f"record {index} value must be finite, got {raw!r}")
    return value
