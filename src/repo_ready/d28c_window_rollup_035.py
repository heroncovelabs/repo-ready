"""Roll metric samples up into UTC time windows with gap filling (variant d28c-035).

Pure standard library.  Samples are mappings with:

- ``timestamp``: a timezone-aware :class:`~datetime.datetime` or POSIX epoch
  seconds (``int`` or ``float``), required;
- ``value``: a finite ``int`` or ``float`` (``bool`` is rejected), required.

Two window layouts are supported, both made of contiguous, non-overlapping
half-open ``[start, end)`` buckets of ``width_s`` seconds:

- :func:`rollup_tumbling` aligns buckets to ``origin`` (the Unix epoch by
  default) and covers every bucket from the first to the last sample;
- :func:`rollup_fixed` covers exactly the range ``[start, end)``, aligned to
  ``start``; samples outside the range are ignored.

Buckets without samples are filled in with ``count == 0`` and ``None``
statistics, so the output never has holes.  Percentiles use the nearest-rank
method, so ``p50`` and ``p95`` are always observed values.  Buckets are
returned in chronological order regardless of input order.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

__all__ = [
    "DEFAULT_MAX_BUCKETS",
    "EPOCH",
    "WindowBucket",
    "percentile",
    "rollup_fixed",
    "rollup_tumbling",
]

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)

#: Upper bound on the number of buckets one rollup may produce.
DEFAULT_MAX_BUCKETS = 10_000


@dataclass(frozen=True)
class WindowBucket:
    """Statistics for one ``[start, end)`` window; empty windows hold ``None``."""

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
        """Whether the window was filled in because it has no samples."""
        return self.count == 0


def percentile(values: Iterable[float], pct: float) -> float:
    """Return the nearest-rank ``pct`` percentile (0 < pct <= 100) of ``values``."""
    if isinstance(pct, bool) or not isinstance(pct, (int, float)) or not 0 < pct <= 100:
        raise ValueError(f"pct must be a number in (0, 100], got {pct!r}")
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile of an empty sequence is undefined")
    rank = math.ceil(pct / 100 * len(ordered))
    return ordered[rank - 1]


def rollup_tumbling(
    records: Iterable[Mapping[str, object]],
    *,
    width_s: int,
    origin: datetime = EPOCH,
    max_buckets: int = DEFAULT_MAX_BUCKETS,
) -> list[WindowBucket]:
    """Roll ``records`` into ``width_s`` buckets aligned to ``origin``.

    The buckets span from the one holding the earliest sample to the one
    holding the latest; empty input yields an empty list.
    """
    width = _width(width_s)
    origin = _aware(origin, "origin")
    _check_max_buckets(max_buckets)
    samples = _parse_records(records)
    if not samples:
        return []
    first = min(ts for ts, _ in samples)
    last = max(ts for ts, _ in samples)
    start = origin + width * ((first - origin) // width)
    end = origin + width * ((last - origin) // width + 1)
    return _rollup(samples, start, end, width, max_buckets)


def rollup_fixed(
    records: Iterable[Mapping[str, object]],
    *,
    width_s: int,
    start: datetime,
    end: datetime,
    max_buckets: int = DEFAULT_MAX_BUCKETS,
) -> list[WindowBucket]:
    """Roll ``records`` into ``width_s`` buckets covering exactly ``[start, end)``.

    The range must be a whole number of buckets.  Samples outside it are
    ignored, so empty input yields a list of gap buckets.
    """
    width = _width(width_s)
    start = _aware(start, "start")
    end = _aware(end, "end")
    _check_max_buckets(max_buckets)
    if end <= start:
        raise ValueError("end must be after start")
    if (end - start) % width:
        raise ValueError("end - start must be a whole multiple of width_s")
    samples = [(ts, value) for ts, value in _parse_records(records) if start <= ts < end]
    return _rollup(samples, start, end, width, max_buckets)


def _rollup(
    samples: list[tuple[datetime, float]],
    start: datetime,
    end: datetime,
    width: timedelta,
    max_buckets: int,
) -> list[WindowBucket]:
    bucket_count = (end - start) // width
    if bucket_count > max_buckets:
        raise ValueError(f"rollup needs {bucket_count} buckets, more than max_buckets={max_buckets}")
    grouped: list[list[float]] = [[] for _ in range(bucket_count)]
    for ts, value in samples:
        grouped[(ts - start) // width].append(value)
    return [
        _summarize(start + width * index, start + width * (index + 1), values)
        for index, values in enumerate(grouped)
    ]


def _summarize(start: datetime, end: datetime, values: list[float]) -> WindowBucket:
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


def _parse_records(records: Iterable[Mapping[str, object]]) -> list[tuple[datetime, float]]:
    samples = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record {index} must be a mapping, got {type(record).__name__}")
        if "timestamp" not in record or "value" not in record:
            raise ValueError(f"record {index} must have 'timestamp' and 'value'")
        samples.append((_timestamp(record["timestamp"], index), _value(record["value"], index)))
    return samples


def _timestamp(raw: object, index: int) -> datetime:
    if isinstance(raw, datetime):
        return _aware(raw, f"record {index} timestamp")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
        raise ValueError(f"record {index} timestamp must be an aware datetime or epoch seconds")
    try:
        return datetime.fromtimestamp(raw, tz=UTC)
    except (OverflowError, OSError, ValueError) as exc:
        raise ValueError(f"record {index} timestamp {raw!r} is out of range") from exc


def _value(raw: object, index: int) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
        raise ValueError(f"record {index} value must be a finite number, got {raw!r}")
    return float(raw)


def _aware(moment: object, name: str) -> datetime:
    if not isinstance(moment, datetime) or moment.utcoffset() is None:
        raise ValueError(f"{name} must be a timezone-aware datetime")
    return moment.astimezone(UTC)


def _width(width_s: object) -> timedelta:
    if isinstance(width_s, bool) or not isinstance(width_s, int) or width_s <= 0:
        raise ValueError(f"width_s must be a positive integer, got {width_s!r}")
    return timedelta(seconds=width_s)


def _check_max_buckets(max_buckets: object) -> None:
    if isinstance(max_buckets, bool) or not isinstance(max_buckets, int) or max_buckets <= 0:
        raise ValueError(f"max_buckets must be a positive integer, got {max_buckets!r}")
