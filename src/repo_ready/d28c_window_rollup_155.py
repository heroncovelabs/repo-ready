"""Fixed and tumbling UTC time-window metric rollups (variant d28c-155).

Pure standard library.  :func:`rollup_windows` groups metric samples into
consecutive, non-overlapping windows of one fixed ``width``.  The windows are
anchored at ``origin`` (default: the UTC epoch), so the window boundaries are
deterministic and independent of the order of the input.

Each sample is a :class:`MetricSample` or a mapping with exactly the keys:

- ``timestamp``: a timezone-aware :class:`datetime` or an ISO-8601 string
  carrying a UTC offset; it is converted to UTC;
- ``value``: a finite ``int`` or ``float`` (``bool`` is rejected).

Samples are assigned to the window ``[start, start + width)`` that contains
their timestamp.  Windows without samples are kept as gap buckets
(``count == 0`` and no statistics) unless ``fill_gaps=False``.  Every
non-empty bucket reports ``count``, ``total``, ``minimum``, ``maximum``,
``mean``, ``p50`` and ``p95``; percentiles use the nearest-rank method.

Buckets are returned in ascending ``start`` order.  Invalid input raises
:class:`TypeError` for a wrong type and :class:`ValueError` for a wrong value.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from typing import Any

__all__ = [
    "MAX_WINDOWS",
    "MetricSample",
    "MetricSummary",
    "WindowBucket",
    "percentile",
    "rollup_windows",
    "summarize",
]

UTC = timezone.utc
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
ONE_MICROSECOND = timedelta(microseconds=1)
MAX_WINDOWS = 1_000_000
_RECORD_KEYS = frozenset({"timestamp", "value"})


@dataclass(frozen=True)
class MetricSample:
    """One metric observation at a UTC instant."""

    timestamp: datetime
    value: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", _coerce_timestamp(self.timestamp, "timestamp"))
        object.__setattr__(self, "value", _coerce_value(self.value, "value"))


@dataclass(frozen=True)
class MetricSummary:
    """Summary statistics of a non-empty list of values."""

    count: int
    total: float
    minimum: float
    maximum: float
    mean: float
    p50: float
    p95: float


@dataclass(frozen=True)
class WindowBucket:
    """One window ``[start, end)`` of a rollup; statistics are None when empty."""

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
        """True for a window that received no samples."""
        return self.count == 0


def percentile(values: Iterable[float], pct: float) -> float:
    """Return the nearest-rank ``pct`` percentile (0 < pct <= 100) of ``values``."""
    _check_pct(pct)
    ordered = _sorted_values(values)
    if not ordered:
        raise ValueError("percentile of an empty sequence is undefined")
    return _nearest_rank(ordered, pct)


def summarize(values: Iterable[float]) -> MetricSummary:
    """Summarize a non-empty iterable of values.

    Raises :class:`ValueError` when the values are empty or their sum overflows.
    """
    ordered = _sorted_values(values)
    if not ordered:
        raise ValueError("cannot summarize an empty sequence")
    try:
        total = math.fsum(ordered)
    except OverflowError:
        raise ValueError("sum of values overflows a float") from None
    if not math.isfinite(total):
        raise ValueError("sum of values overflows a float")
    return MetricSummary(
        count=len(ordered),
        total=total,
        minimum=ordered[0],
        maximum=ordered[-1],
        mean=total / len(ordered),
        p50=_nearest_rank(ordered, 50),
        p95=_nearest_rank(ordered, 95),
    )


def rollup_windows(
    samples: Iterable[MetricSample | Mapping[str, Any]],
    *,
    width: timedelta,
    origin: datetime | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    fill_gaps: bool = True,
) -> list[WindowBucket]:
    """Roll samples up into consecutive windows of ``width``.

    ``origin`` anchors the window grid (default: the UTC epoch).  ``start``
    (inclusive) and ``end`` (exclusive) restrict the range; samples outside it
    are ignored, and when given they also decide the windows that are produced.
    Without both bounds the range runs from the earliest to the latest sample.
    With ``fill_gaps`` every window in the range is returned, including empty
    ones; otherwise only windows with samples are returned.

    Returns ``[]`` when there are no samples and no explicit range.
    """
    window_us = _check_width(width)
    origin_dt = EPOCH if origin is None else _coerce_timestamp(origin, "origin")
    origin_us = _to_us(origin_dt)
    start_dt = None if start is None else _coerce_timestamp(start, "start")
    end_dt = None if end is None else _coerce_timestamp(end, "end")
    if start_dt is not None and end_dt is not None and start_dt >= end_dt:
        raise ValueError("start must be before end")
    if not isinstance(fill_gaps, bool):
        raise TypeError("fill_gaps must be a bool")

    records = [_coerce_sample(item, index) for index, item in enumerate(_iterate(samples))]
    if start_dt is not None:
        records = [r for r in records if r.timestamp >= start_dt]
    if end_dt is not None:
        records = [r for r in records if r.timestamp < end_dt]

    if start_dt is not None:
        first = _window_index(_to_us(start_dt), origin_us, window_us)
    elif records:
        first = _window_index(min(_to_us(r.timestamp) for r in records), origin_us, window_us)
    else:
        return []

    if end_dt is not None:
        last = _window_index(_to_us(end_dt) - 1, origin_us, window_us)
    elif records:
        last = _window_index(max(_to_us(r.timestamp) for r in records), origin_us, window_us)
    else:
        return []

    if last < first:
        return []
    span = last - first + 1
    if span > MAX_WINDOWS:
        raise ValueError(f"rollup would create {span} windows, above the limit of {MAX_WINDOWS}")

    grouped: dict[int, list[float]] = {}
    for record in records:
        index = _window_index(_to_us(record.timestamp), origin_us, window_us)
        grouped.setdefault(index, []).append(record.value)

    buckets: list[WindowBucket] = []
    for index in range(first, last + 1):
        values = grouped.get(index)
        if values is None and not fill_gaps:
            continue
        window_start = _from_us(origin_us + index * window_us)
        window_end = _from_us(origin_us + (index + 1) * window_us)
        if values is None:
            buckets.append(
                WindowBucket(window_start, window_end, 0, 0.0, None, None, None, None, None)
            )
            continue
        summary = summarize(values)
        buckets.append(
            WindowBucket(
                start=window_start,
                end=window_end,
                count=summary.count,
                total=summary.total,
                minimum=summary.minimum,
                maximum=summary.maximum,
                mean=summary.mean,
                p50=summary.p50,
                p95=summary.p95,
            )
        )
    return buckets


# --- validation helpers -------------------------------------------------------


def _iterate(samples: Any) -> Iterable[Any]:
    if isinstance(samples, (str, bytes, bytearray, Mapping)):
        raise TypeError("samples must be an iterable of records, not a string or mapping")
    if not isinstance(samples, Iterable):
        raise TypeError("samples must be an iterable of records")
    return samples


def _coerce_sample(item: Any, index: int) -> MetricSample:
    if isinstance(item, MetricSample):
        return item
    if not isinstance(item, Mapping):
        raise TypeError(f"sample {index} must be a MetricSample or a mapping")
    unknown = set(item.keys()) - _RECORD_KEYS
    if unknown:
        raise ValueError(f"sample {index} has unknown keys: {sorted(map(str, unknown))}")
    missing = _RECORD_KEYS - set(item.keys())
    if missing:
        raise ValueError(f"sample {index} is missing keys: {sorted(missing)}")
    try:
        return MetricSample(timestamp=item["timestamp"], value=item["value"])
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"sample {index}: {exc}") from None


def _coerce_timestamp(value: Any, name: str) -> datetime:
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            raise ValueError(f"{name} is not an ISO-8601 timestamp: {value!r}") from None
    elif isinstance(value, datetime):
        parsed = value
    else:
        raise TypeError(f"{name} must be a datetime or ISO-8601 string")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    try:
        return parsed.astimezone(UTC)
    except OverflowError:
        raise ValueError(f"{name} is outside the supported datetime range") from None


def _coerce_value(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} is too large to be a finite float") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _check_width(width: Any) -> int:
    if not isinstance(width, timedelta):
        raise TypeError("width must be a timedelta")
    if width <= timedelta(0):
        raise ValueError("width must be positive")
    return width // ONE_MICROSECOND


def _check_pct(pct: Any) -> None:
    if isinstance(pct, bool) or not isinstance(pct, (int, float)):
        raise TypeError("pct must be an int or float")
    if not math.isfinite(pct) or not 0 < pct <= 100:
        raise ValueError("pct must be in (0, 100]")


def _sorted_values(values: Iterable[Any]) -> list[float]:
    if isinstance(values, (str, bytes, bytearray, Mapping)) or not isinstance(values, Iterable):
        raise TypeError("values must be an iterable of numbers")
    return sorted(_coerce_value(v, "value") for v in values)


def _nearest_rank(ordered: list[float], pct: float) -> float:
    rank = math.ceil(Fraction(pct) * len(ordered) / 100)
    return ordered[max(rank, 1) - 1]


def _to_us(moment: datetime) -> int:
    return (moment - EPOCH) // ONE_MICROSECOND


def _from_us(microseconds: int) -> datetime:
    try:
        return EPOCH + timedelta(microseconds=microseconds)
    except OverflowError:
        raise ValueError("window boundary is outside the supported datetime range") from None


def _window_index(moment_us: int, origin_us: int, window_us: int) -> int:
    return (moment_us - origin_us) // window_us
