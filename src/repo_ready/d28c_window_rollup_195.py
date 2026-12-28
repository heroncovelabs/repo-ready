"""Roll metric samples up into fixed or tumbling UTC time windows.

Pure standard library.  Records are mappings with:

- ``timestamp``: an aware :class:`~datetime.datetime`, an ISO-8601 string with
  a UTC offset (``Z`` allowed), or Unix epoch seconds as ``int`` or ``float``;
- ``value``: a finite ``int`` or ``float`` (``bool`` is rejected).

Windows are half-open ``[start, end)`` intervals of ``width_seconds``:

- :func:`rollup_tumbling` aligns windows to the Unix epoch and spans from the
  window of the earliest sample to the window of the latest one;
- :func:`rollup_fixed` lays windows from an explicit ``start`` up to ``end``
  and ignores samples outside that range.

Windows without samples are emitted as gap buckets (``count == 0`` and
``None`` statistics) unless ``fill_gaps`` is false.  Percentiles use the
nearest-rank method, so ``p50`` and ``p95`` are always observed values.
Buckets are ordered by start time and do not depend on record order.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "WindowBucket",
    "nearest_rank_percentile",
    "rollup_fixed",
    "rollup_tumbling",
]

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_MICROSECOND = timedelta(microseconds=1)


@dataclass(frozen=True)
class WindowBucket:
    """Statistics for one ``[start, end)`` window; times are UTC."""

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
        """Whether the window was filled in because it had no samples."""
        return self.count == 0


def nearest_rank_percentile(values: Sequence[float], q: float) -> float:
    """Return the nearest-rank ``q``-th percentile (``0 < q <= 100``) of ``values``."""
    if not values:
        raise ValueError("cannot take a percentile of no values")
    if isinstance(q, bool) or not isinstance(q, (int, float)) or not 0 < q <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {q!r}")
    ordered = sorted(values)
    rank = math.ceil(q / 100 * len(ordered))
    return ordered[rank - 1]


def _parse_timestamp(value: object, field: str) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            raise ValueError(f"{field} is not a valid ISO-8601 timestamp: {value!r}") from None
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return datetime.fromtimestamp(value, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            raise ValueError(f"{field} is not a valid epoch timestamp: {value!r}") from None
    else:
        raise ValueError(f"{field} must be a datetime, ISO string or epoch seconds, got {value!r}")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field} must include a UTC offset: {value!r}")
    return parsed.astimezone(timezone.utc)


def _parse_value(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number, got {value!r}")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{field} is too large: {value!r}") from None
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite, got {value!r}")
    return number


def _parse_records(records: Iterable[Mapping[str, object]]) -> list[tuple[datetime, float]]:
    samples = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record {index} must be a mapping, got {record!r}")
        for key in ("timestamp", "value"):
            if key not in record:
                raise ValueError(f"record {index} is missing {key!r}")
        samples.append(
            (
                _parse_timestamp(record["timestamp"], f"record {index} timestamp"),
                _parse_value(record["value"], f"record {index} value"),
            )
        )
    return samples


def _parse_width(width_seconds: object) -> timedelta:
    if isinstance(width_seconds, bool) or not isinstance(width_seconds, int) or width_seconds <= 0:
        raise ValueError(f"width_seconds must be a positive integer, got {width_seconds!r}")
    return timedelta(seconds=width_seconds)


def _summarize(start: datetime, width: timedelta, values: list[float]) -> WindowBucket:
    if not values:
        return WindowBucket(start, start + width, 0, 0.0, None, None, None, None, None)
    total = math.fsum(values)
    return WindowBucket(
        start=start,
        end=start + width,
        count=len(values),
        total=total,
        minimum=min(values),
        maximum=max(values),
        mean=total / len(values),
        p50=nearest_rank_percentile(values, 50),
        p95=nearest_rank_percentile(values, 95),
    )


def _rollup(
    samples: list[tuple[datetime, float]],
    origin: datetime,
    width: timedelta,
    first: int,
    last: int,
    fill_gaps: bool,
) -> list[WindowBucket]:
    """Bucket samples into windows ``first..last`` counted from ``origin``."""
    width_us = width // _MICROSECOND
    grouped: dict[int, list[float]] = {}
    for timestamp, value in samples:
        index = ((timestamp - origin) // _MICROSECOND) // width_us
        if first <= index <= last:
            grouped.setdefault(index, []).append(value)
    indexes = range(first, last + 1) if fill_gaps else sorted(grouped)
    return [_summarize(origin + index * width, width, grouped.get(index, [])) for index in indexes]


def rollup_tumbling(
    records: Iterable[Mapping[str, object]],
    *,
    width_seconds: int,
    fill_gaps: bool = True,
) -> list[WindowBucket]:
    """Roll records up into epoch-aligned windows covering every sample."""
    width = _parse_width(width_seconds)
    samples = _parse_records(records)
    if not samples:
        return []
    width_us = width // _MICROSECOND
    indexes = [((timestamp - _EPOCH) // _MICROSECOND) // width_us for timestamp, _ in samples]
    return _rollup(samples, _EPOCH, width, min(indexes), max(indexes), fill_gaps)


def rollup_fixed(
    records: Iterable[Mapping[str, object]],
    *,
    start: datetime | str | int | float,
    end: datetime | str | int | float,
    width_seconds: int,
    fill_gaps: bool = True,
) -> list[WindowBucket]:
    """Roll records up into windows laid from ``start`` to ``end``.

    ``end - start`` must be a positive multiple of ``width_seconds``; samples
    outside ``[start, end)`` are ignored.
    """
    width = _parse_width(width_seconds)
    origin = _parse_timestamp(start, "start")
    stop = _parse_timestamp(end, "end")
    span = stop - origin
    if span <= timedelta(0) or span % width:
        raise ValueError(f"end - start must be a positive multiple of {width_seconds}s, got {span}")
    samples = _parse_records(records)
    return _rollup(samples, origin, width, 0, span // width - 1, fill_gaps)
