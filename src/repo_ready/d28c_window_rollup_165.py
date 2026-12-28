"""Fixed and tumbling UTC time-window rollups for metric samples (variant d28c-165).

Each record is a mapping with a ``ts`` and a ``value``::

    {"ts": datetime(2026, 1, 1, tzinfo=timezone.utc), "value": 12.5}
    {"ts": 1767225600, "value": 3}

``ts`` is either a timezone-aware :class:`~datetime.datetime` (converted to
UTC) or a finite number of seconds since the Unix epoch; ``value`` is a finite
number.  Naive datetimes, booleans, NaN/inf and missing keys make a record
malformed; malformed records are skipped and counted rather than raised.

``tumbling_rollup`` buckets samples into windows aligned to the Unix epoch and
spanning the observed samples.  ``fixed_rollup`` buckets samples into the
windows of an explicit ``[start, end)`` range and counts samples outside it.
Both fill missing buckets with empty entries by default, summarise each bucket
with count/sum/min/max and linearly interpolated p50/p95, and return buckets
ordered by start time regardless of input ordering.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

DEFAULT_MAX_BUCKETS = 100_000


@dataclass(frozen=True)
class WindowBucket:
    """Summary of the samples falling in one ``[start, end)`` UTC window.

    Gap-filled buckets have ``count == 0``, ``total == 0.0`` and ``None`` for
    every order statistic.
    """

    start: datetime
    end: datetime
    count: int
    total: float
    minimum: float | None
    maximum: float | None
    p50: float | None
    p95: float | None

    @property
    def is_gap(self) -> bool:
        return self.count == 0


@dataclass(frozen=True)
class RollupReport:
    """Result of :func:`tumbling_rollup` or :func:`fixed_rollup`."""

    buckets: tuple[WindowBucket, ...]
    window_s: int
    sample_count: int
    skipped_records: int
    out_of_range: int
    gap_count: int


def tumbling_rollup(
    records: Sequence[Mapping[str, Any]],
    *,
    window_s: int,
    fill_gaps: bool = True,
    max_buckets: int = DEFAULT_MAX_BUCKETS,
) -> RollupReport:
    """Roll ``records`` up into epoch-aligned windows of ``window_s`` seconds.

    Buckets span from the window holding the earliest sample to the window
    holding the latest one; with no valid samples the report has no buckets.

    Raises ``TypeError`` for a non-sequence ``records`` or non-integer/boolean
    parameters, and ``ValueError`` for a non-positive ``window_s`` or
    ``max_buckets`` or when the span would need more than ``max_buckets``.
    """
    _check_records(records)
    _check_options(window_s, fill_gaps, max_buckets)

    samples, skipped = _parse_records(records)
    grouped = _group(samples, origin=0.0, window_s=window_s)
    if grouped:
        first, last = min(grouped), max(grouped)
    else:
        first, last = 0, -1
    return _build_report(
        grouped,
        indices=range(first, last + 1),
        origin=0.0,
        window_s=window_s,
        fill_gaps=fill_gaps,
        max_buckets=max_buckets,
        sample_count=len(samples),
        skipped=skipped,
        out_of_range=0,
    )


def fixed_rollup(
    records: Sequence[Mapping[str, Any]],
    *,
    start: datetime,
    end: datetime,
    window_s: int,
    fill_gaps: bool = True,
    max_buckets: int = DEFAULT_MAX_BUCKETS,
) -> RollupReport:
    """Roll ``records`` up into the ``window_s`` windows of ``[start, end)``.

    ``start`` and ``end`` must be timezone-aware and ``end - start`` must be a
    positive whole multiple of ``window_s``.  Samples before ``start`` or at or
    after ``end`` are counted in ``out_of_range``.

    Raises ``TypeError`` for a non-sequence ``records``, naive or non-datetime
    bounds or non-integer/boolean parameters, and ``ValueError`` for an empty
    or misaligned range, a non-positive ``window_s`` or ``max_buckets``, or a
    range needing more than ``max_buckets``.
    """
    _check_records(records)
    _check_options(window_s, fill_gaps, max_buckets)
    _check_bound(start, "start")
    _check_bound(end, "end")
    span = end - start
    width = timedelta(seconds=window_s)
    if span <= timedelta(0):
        raise ValueError("end must be after start")
    if span % width:
        raise ValueError("end - start must be a whole multiple of window_s")

    origin, stop = start.timestamp(), end.timestamp()
    samples, skipped = _parse_records(records)
    in_range = [(ts, value) for ts, value in samples if origin <= ts < stop]
    grouped = _group(in_range, origin=origin, window_s=window_s)
    return _build_report(
        grouped,
        indices=range(span // width),
        origin=origin,
        window_s=window_s,
        fill_gaps=fill_gaps,
        max_buckets=max_buckets,
        sample_count=len(in_range),
        skipped=skipped,
        out_of_range=len(samples) - len(in_range),
    )


def _check_records(records: object) -> None:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")


def _check_options(window_s: object, fill_gaps: object, max_buckets: object) -> None:
    if isinstance(window_s, bool) or not isinstance(window_s, int):
        raise TypeError("window_s must be an integer")
    if window_s <= 0:
        raise ValueError("window_s must be positive")
    if not isinstance(fill_gaps, bool):
        raise TypeError("fill_gaps must be a boolean")
    if isinstance(max_buckets, bool) or not isinstance(max_buckets, int):
        raise TypeError("max_buckets must be an integer")
    if max_buckets <= 0:
        raise ValueError("max_buckets must be positive")


def _check_bound(bound: object, name: str) -> None:
    if not isinstance(bound, datetime):
        raise TypeError(f"{name} must be a datetime")
    if bound.utcoffset() is None:
        raise TypeError(f"{name} must be timezone-aware")


def _parse_records(records: Sequence[object]) -> tuple[list[tuple[float, float]], int]:
    """Return the valid ``(epoch_s, value)`` samples and the skipped count."""
    samples: list[tuple[float, float]] = []
    skipped = 0
    for record in records:
        parsed = _parse_record(record)
        if parsed is None:
            skipped += 1
        else:
            samples.append(parsed)
    return samples, skipped


def _parse_record(record: object) -> tuple[float, float] | None:
    if not isinstance(record, Mapping):
        return None
    ts = _parse_timestamp(record.get("ts"))
    value = _parse_number(record.get("value"))
    if ts is None or value is None:
        return None
    return ts, value


def _parse_timestamp(ts: object) -> float | None:
    if isinstance(ts, datetime):
        return ts.timestamp() if ts.utcoffset() is not None else None
    return _parse_number(ts)


def _parse_number(raw: object) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    number = float(raw)
    return number if math.isfinite(number) else None


def _group(
    samples: list[tuple[float, float]], *, origin: float, window_s: int
) -> dict[int, list[float]]:
    grouped: dict[int, list[float]] = {}
    for ts, value in samples:
        index = math.floor((ts - origin) / window_s)
        grouped.setdefault(index, []).append(value)
    return grouped


def _build_report(
    grouped: dict[int, list[float]],
    *,
    indices: range,
    origin: float,
    window_s: int,
    fill_gaps: bool,
    max_buckets: int,
    sample_count: int,
    skipped: int,
    out_of_range: int,
) -> RollupReport:
    if fill_gaps and len(indices) > max_buckets:
        raise ValueError("rollup would exceed max_buckets")
    selected = indices if fill_gaps else sorted(grouped)
    buckets = tuple(
        _summarise(origin + index * window_s, window_s, grouped.get(index, []))
        for index in selected
    )
    return RollupReport(
        buckets=buckets,
        window_s=window_s,
        sample_count=sample_count,
        skipped_records=skipped,
        out_of_range=out_of_range,
        gap_count=sum(1 for bucket in buckets if bucket.is_gap),
    )


def _summarise(start_s: float, window_s: int, values: list[float]) -> WindowBucket:
    start = datetime.fromtimestamp(start_s, tz=timezone.utc)
    end = datetime.fromtimestamp(start_s + window_s, tz=timezone.utc)
    if not values:
        return WindowBucket(start, end, 0, 0.0, None, None, None, None)
    ordered = sorted(values)
    return WindowBucket(
        start=start,
        end=end,
        count=len(ordered),
        total=math.fsum(ordered),
        minimum=ordered[0],
        maximum=ordered[-1],
        p50=_percentile(ordered, 0.50),
        p95=_percentile(ordered, 0.95),
    )


def _percentile(sorted_values: list[float], fraction: float) -> float:
    """Linearly interpolated percentile of non-empty ``sorted_values``."""
    position = (len(sorted_values) - 1) * fraction
    lower = math.floor(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * weight
