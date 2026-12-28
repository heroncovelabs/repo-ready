"""Window rollup (variant d28c-125): fixed and tumbling UTC metric windows.

Samples are ``(timestamp, value)`` pairs given either as :class:`Sample`
instances or as mappings with ``timestamp`` and ``value`` keys.  Timestamps
may be timezone-aware :class:`~datetime.datetime` objects (converted to UTC)
or finite POSIX seconds; naive datetimes are rejected because their zone is
ambiguous.  Values must be finite real numbers; booleans are rejected.

:func:`rollup_fixed` summarizes one explicit half-open window
``[start, end)``.  :func:`rollup_tumbling` splits time into consecutive
equal-width windows aligned to an origin (the Unix epoch by default) and,
unless disabled, fills buckets without samples with empty
:class:`WindowStats` so the series has no gaps.  Output is always ordered by
window start, independent of input order.

Percentiles use linear interpolation between closest ranks, matching the
default method of ``numpy.percentile``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
DEFAULT_MAX_BUCKETS = 10_000

__all__ = [
    "DEFAULT_MAX_BUCKETS",
    "EPOCH",
    "Sample",
    "WindowStats",
    "parse_sample",
    "percentile",
    "rollup_fixed",
    "rollup_tumbling",
]


@dataclass(frozen=True)
class Sample:
    """A single metric observation at a UTC instant."""

    timestamp: datetime
    value: float


@dataclass(frozen=True)
class WindowStats:
    """Summary of the samples falling in the half-open window ``[start, end)``.

    Statistic fields are ``None`` when the window is empty (a filled gap).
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


def parse_sample(record: Sample | Mapping[str, object]) -> Sample:
    """Validate ``record`` and return it as a normalized UTC :class:`Sample`."""
    if isinstance(record, Sample):
        raw_timestamp: object = record.timestamp
        raw_value: object = record.value
    elif isinstance(record, Mapping):
        missing = [key for key in ("timestamp", "value") if key not in record]
        if missing:
            raise ValueError(f"record is missing field(s): {', '.join(missing)}")
        raw_timestamp = record["timestamp"]
        raw_value = record["value"]
    else:
        raise TypeError("record must be a Sample or a mapping")
    return Sample(timestamp=_to_utc(raw_timestamp, "timestamp"), value=_to_value(raw_value))


def percentile(values: Sequence[float], q: float) -> float:
    """Return the ``q``-th percentile (0-100) of ``values`` by linear interpolation."""
    if not values:
        raise ValueError("percentile of an empty sequence is undefined")
    if isinstance(q, bool) or not isinstance(q, (int, float)) or not 0 <= q <= 100:
        raise ValueError("q must be a number between 0 and 100")
    ordered = sorted(values)
    rank = (len(ordered) - 1) * q / 100
    lower = math.floor(rank)
    upper = math.ceil(rank)
    fraction = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def rollup_fixed(
    records: Iterable[Sample | Mapping[str, object]],
    start: datetime,
    end: datetime,
) -> WindowStats:
    """Summarize the records whose timestamp lies in ``[start, end)``."""
    window_start = _to_utc(start, "start")
    window_end = _to_utc(end, "end")
    if window_end <= window_start:
        raise ValueError("end must be after start")
    values = [
        sample.value
        for sample in _parse_all(records)
        if window_start <= sample.timestamp < window_end
    ]
    return _summarize(window_start, window_end, values)


def rollup_tumbling(
    records: Iterable[Sample | Mapping[str, object]],
    width: timedelta,
    *,
    origin: datetime = EPOCH,
    start: datetime | None = None,
    end: datetime | None = None,
    fill_gaps: bool = True,
    max_buckets: int = DEFAULT_MAX_BUCKETS,
) -> list[WindowStats]:
    """Roll records up into consecutive ``width``-wide windows aligned to ``origin``.

    The covered range is ``[start, end)`` snapped outward to window
    boundaries; samples outside it are ignored.  When ``start`` or ``end`` is
    omitted it defaults to the earliest or latest sample.  With
    ``fill_gaps`` every window in the range is returned, including empty
    ones; otherwise only windows containing samples are.  Raises
    ``ValueError`` if the range would exceed ``max_buckets`` windows.
    """
    if not isinstance(width, timedelta):
        raise TypeError("width must be a timedelta")
    if width <= timedelta(0):
        raise ValueError("width must be positive")
    if isinstance(max_buckets, bool) or not isinstance(max_buckets, int):
        raise TypeError("max_buckets must be an int")
    if max_buckets < 1:
        raise ValueError("max_buckets must be at least 1")
    anchor = _to_utc(origin, "origin")
    range_start = None if start is None else _to_utc(start, "start")
    range_end = None if end is None else _to_utc(end, "end")
    if range_start is not None and range_end is not None and range_end <= range_start:
        raise ValueError("end must be after start")

    samples = _parse_all(records)
    if range_start is not None:
        samples = [sample for sample in samples if sample.timestamp >= range_start]
    if range_end is not None:
        samples = [sample for sample in samples if sample.timestamp < range_end]

    buckets: dict[int, list[float]] = {}
    for sample in samples:
        buckets.setdefault((sample.timestamp - anchor) // width, []).append(sample.value)

    if range_start is not None:
        first = (range_start - anchor) // width
    elif buckets:
        first = min(buckets)
    else:
        return []
    if range_end is not None:
        last = -((anchor - range_end) // width) - 1
    elif buckets:
        last = max(buckets)
    else:
        return []

    if fill_gaps:
        indexes: Iterable[int] = range(first, last + 1)
        bucket_count = last - first + 1
    else:
        indexes = sorted(buckets)
        bucket_count = len(buckets)
    if bucket_count > max_buckets:
        raise ValueError(f"rollup would produce {bucket_count} windows, above max_buckets={max_buckets}")

    return [
        _summarize(anchor + width * index, anchor + width * (index + 1), buckets.get(index, []))
        for index in indexes
    ]


def _parse_all(records: Iterable[Sample | Mapping[str, object]]) -> list[Sample]:
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of samples")
    samples = []
    for index, record in enumerate(records):
        try:
            samples.append(parse_sample(record))
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from exc
    return samples


def _summarize(start: datetime, end: datetime, values: list[float]) -> WindowStats:
    if not values:
        return WindowStats(start, end, 0, 0.0, None, None, None, None, None)
    total = math.fsum(values)
    return WindowStats(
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


def _to_utc(raw: object, field: str) -> datetime:
    if isinstance(raw, datetime):
        if raw.tzinfo is None or raw.utcoffset() is None:
            raise ValueError(f"{field} must be timezone-aware")
        return raw.astimezone(timezone.utc)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise TypeError(f"{field} must be a datetime or POSIX seconds")
    if not math.isfinite(raw):
        raise ValueError(f"{field} must be finite")
    try:
        return EPOCH + timedelta(seconds=raw)
    except OverflowError as exc:
        raise ValueError(f"{field} is out of range") from exc


def _to_value(raw: object) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise TypeError("value must be a real number")
    if not math.isfinite(raw):
        raise ValueError("value must be finite")
    return float(raw)
