"""Roll metric samples up into UTC time windows (variant d28c-235).

Pure standard library.  Each record is a mapping with:

- ``timestamp``: a timezone-aware :class:`~datetime.datetime`, an ISO-8601
  string with a UTC offset (``Z`` allowed), or Unix epoch seconds;
- ``value``: a finite ``int`` or ``float`` (``bool`` is rejected).

Two window layouts are supported:

- :func:`rollup_tumbling` uses back-to-back windows aligned to the Unix epoch,
  spanning from the window of the earliest record to that of the latest;
- :func:`rollup_fixed` uses windows anchored at an explicit ``start`` and
  covering ``[start, end)``; records outside that range are ignored.

Windows without samples are emitted as empty buckets (``count == 0`` and
``None`` statistics) so the series has no gaps; :func:`rollup_tumbling` can
skip them with ``fill_gaps=False``.  Percentiles use the nearest-rank method,
so every summary value is an observed sample.  Buckets are always returned
in ascending start order, independent of record order.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "WindowBucket",
    "parse_timestamp",
    "percentile",
    "rollup_fixed",
    "rollup_tumbling",
]

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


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
        """Whether the window held no samples and was filled in."""
        return self.count == 0


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def parse_timestamp(value: object) -> datetime:
    """Return ``value`` as an aware UTC datetime.

    Raises :class:`ValueError` for naive datetimes, strings without a UTC
    offset, non-finite epoch seconds and unsupported types.
    """
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.strip())
        except ValueError:
            raise ValueError(f"timestamp is not a valid ISO-8601 string: {value!r}") from None
    elif _is_number(value):
        if not math.isfinite(value):
            raise ValueError(f"timestamp must be finite, got {value!r}")
        try:
            return datetime.fromtimestamp(value, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            raise ValueError(f"timestamp is out of range: {value!r}") from None
    else:
        raise ValueError(f"timestamp must be a datetime, ISO string or epoch seconds, got {value!r}")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"timestamp must be timezone-aware: {value!r}")
    return parsed.astimezone(timezone.utc)


def percentile(sorted_values: list[float], fraction: float) -> float:
    """Return the nearest-rank percentile of non-empty ascending values.

    ``fraction`` is in ``(0, 1]``, for example ``0.95`` for p95.
    """
    if not sorted_values:
        raise ValueError("percentile of an empty sequence is undefined")
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction must be in (0, 1], got {fraction!r}")
    rank = math.ceil(fraction * len(sorted_values))
    return sorted_values[rank - 1]


def _parse_record(record: object, index: int) -> tuple[datetime, float]:
    if not isinstance(record, Mapping):
        raise ValueError(f"record {index} must be a mapping, got {record!r}")
    if "timestamp" not in record:
        raise ValueError(f"record {index} has no timestamp")
    if "value" not in record:
        raise ValueError(f"record {index} has no value")
    try:
        timestamp = parse_timestamp(record["timestamp"])
    except ValueError as exc:
        raise ValueError(f"record {index}: {exc}") from None
    value = record["value"]
    if not _is_number(value) or not math.isfinite(value):
        raise ValueError(f"record {index} value must be a finite number, got {value!r}")
    return timestamp, float(value)


def _parse_records(records: Iterable[Mapping[str, object]]) -> list[tuple[datetime, float]]:
    return [_parse_record(record, index) for index, record in enumerate(records)]


def _window_seconds(window_seconds: object) -> int:
    if not isinstance(window_seconds, int) or isinstance(window_seconds, bool):
        raise ValueError(f"window_seconds must be an int, got {window_seconds!r}")
    if window_seconds <= 0:
        raise ValueError(f"window_seconds must be positive, got {window_seconds!r}")
    return window_seconds


def _bucket(start: datetime, width: timedelta, values: list[float]) -> WindowBucket:
    if not values:
        return WindowBucket(start, start + width, 0, 0.0, None, None, None, None, None)
    ordered = sorted(values)
    total = math.fsum(ordered)
    return WindowBucket(
        start=start,
        end=start + width,
        count=len(ordered),
        total=total,
        minimum=ordered[0],
        maximum=ordered[-1],
        mean=total / len(ordered),
        p50=percentile(ordered, 0.5),
        p95=percentile(ordered, 0.95),
    )


def _rollup(
    samples: list[tuple[datetime, float]],
    anchor: datetime,
    width: timedelta,
    first: int,
    last: int,
    fill_gaps: bool,
) -> list[WindowBucket]:
    grouped: dict[int, list[float]] = {}
    for timestamp, value in samples:
        grouped.setdefault((timestamp - anchor) // width, []).append(value)
    indexes = range(first, last + 1) if fill_gaps else sorted(grouped)
    return [_bucket(anchor + index * width, width, grouped.get(index, [])) for index in indexes]


def rollup_tumbling(
    records: Iterable[Mapping[str, object]],
    *,
    window_seconds: int,
    fill_gaps: bool = True,
) -> list[WindowBucket]:
    """Roll ``records`` up into epoch-aligned tumbling windows.

    Returns an empty list for empty input.  Raises :class:`ValueError` for
    malformed records or a non-positive ``window_seconds``.
    """
    width = timedelta(seconds=_window_seconds(window_seconds))
    samples = _parse_records(records)
    if not samples:
        return []
    indexes = [(timestamp - _EPOCH) // width for timestamp, _ in samples]
    return _rollup(samples, _EPOCH, width, min(indexes), max(indexes), fill_gaps)


def rollup_fixed(
    records: Iterable[Mapping[str, object]],
    *,
    start: object,
    end: object,
    window_seconds: int,
) -> list[WindowBucket]:
    """Roll ``records`` up into windows covering ``[start, end)``.

    Windows are anchored at ``start``; every window in the range is returned,
    gaps included.  Records outside the range are ignored.  Raises
    :class:`ValueError` for malformed records or bounds, when ``end`` is not
    after ``start``, or when the range is not a whole number of windows.
    """
    seconds = _window_seconds(window_seconds)
    range_start = parse_timestamp(start)
    range_end = parse_timestamp(end)
    if range_end <= range_start:
        raise ValueError(f"end must be after start: {range_start} >= {range_end}")
    width = timedelta(seconds=seconds)
    windows, remainder = divmod(range_end - range_start, width)
    if remainder:
        raise ValueError(f"range {range_start} to {range_end} is not a multiple of {seconds}s windows")
    samples = [(ts, value) for ts, value in _parse_records(records) if range_start <= ts < range_end]
    return _rollup(samples, range_start, width, 0, windows - 1, True)
