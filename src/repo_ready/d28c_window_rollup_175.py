"""Roll timestamped metric samples up into fixed or tumbling UTC windows.

Pure standard library.  :func:`window_rollup` takes samples, either
:class:`MetricSample` instances or mappings with exactly the keys
``timestamp`` and ``value``, and returns one :class:`WindowRollup` per
window in ascending ``window_start`` order.

- ``timestamp``: a timezone-aware :class:`datetime` or an ISO 8601 string
  that carries a UTC offset (``Z`` is accepted).  Naive values are rejected.
- ``value``: a finite ``int`` or ``float``; ``bool``, ``NaN`` and infinities
  are rejected.

Windows have a fixed ``width_seconds`` and do not overlap:

- ``kind="fixed"``: buckets are aligned to the UTC epoch.  ``anchor`` must
  not be given.
- ``kind="tumbling"``: buckets are aligned to ``anchor`` (UTC epoch when
  omitted).

A sample belongs to the bucket ``[start, start + width)`` that contains its
timestamp.  ``start`` and ``end`` optionally bound the rollup to the half-open
range ``[start, end)``; samples outside it are ignored.  When ``fill_gaps`` is
true, every bucket between the first and last covered bucket is emitted, empty
buckets carry ``count=0`` and ``None`` summaries.  Percentiles use the
nearest-rank method, so they are always an observed sample value.

Invalid input raises :class:`TypeError` for a wrong type and
:class:`ValueError` for a wrong value.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

__all__ = [
    "DEFAULT_MAX_WINDOWS",
    "MetricSample",
    "WindowRollup",
    "WindowKind",
    "window_rollup",
]

WindowKind = Literal["fixed", "tumbling"]

DEFAULT_MAX_WINDOWS = 100_000

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_ONE_MICROSECOND = timedelta(microseconds=1)
_RECORD_KEYS = frozenset({"timestamp", "value"})
_KINDS = ("fixed", "tumbling")


def _to_utc_microseconds(value: Any, field: str) -> int:
    """Return ``value`` as integer microseconds since the UTC epoch."""
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"{field} is not an ISO 8601 timestamp: {value!r}") from exc
    elif isinstance(value, datetime):
        parsed = value
    else:
        raise TypeError(f"{field} must be a datetime or ISO 8601 string, not {type(value).__name__}")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware (UTC offset required)")
    try:
        utc = parsed.astimezone(timezone.utc)
        return (utc - _EPOCH) // _ONE_MICROSECOND
    except OverflowError as exc:
        raise ValueError(f"{field} is outside the representable datetime range") from exc


def _to_finite_float(value: Any, field: str) -> float:
    """Return ``value`` as a finite float, rejecting bool and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be an int or float, not {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{field} is too large to be represented as a float") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite, got {value!r}")
    return number


@dataclass(frozen=True)
class MetricSample:
    """One validated metric observation.

    ``timestamp`` is normalised to a UTC :class:`datetime` and ``value`` to a
    finite ``float``.  Validation runs on construction.
    """

    timestamp: datetime
    value: float

    def __post_init__(self) -> None:
        micros = _to_utc_microseconds(self.timestamp, "timestamp")
        object.__setattr__(self, "timestamp", _EPOCH + micros * _ONE_MICROSECOND)
        object.__setattr__(self, "value", _to_finite_float(self.value, "value"))


@dataclass(frozen=True)
class WindowRollup:
    """Summary of one window.

    ``window_start`` is inclusive and ``window_end`` exclusive.  Empty windows
    (only produced with gap filling) have ``count=0``, ``total=0.0`` and
    ``None`` for the minimum, maximum and percentiles.
    """

    window_start: datetime
    window_end: datetime
    count: int
    total: float
    minimum: float | None
    maximum: float | None
    p50: float | None
    p95: float | None


def _nearest_rank(sorted_values: list[float], percent: int) -> float:
    rank = math.ceil(percent / 100 * len(sorted_values))
    return sorted_values[max(rank, 1) - 1]


def _parse_record(record: Any, index: int) -> MetricSample:
    if isinstance(record, MetricSample):
        return record
    if not isinstance(record, Mapping):
        raise TypeError(f"samples[{index}] must be a MetricSample or mapping, not {type(record).__name__}")
    keys = set(record.keys())
    if keys != _RECORD_KEYS:
        missing = sorted(_RECORD_KEYS - keys)
        unknown = sorted(str(k) for k in keys - _RECORD_KEYS)
        raise ValueError(f"samples[{index}] must have exactly the keys timestamp and value; missing={missing}, unknown={unknown}")
    return MetricSample(timestamp=record["timestamp"], value=record["value"])


def _check_optional_datetime(value: Any, field: str) -> int | None:
    if value is None:
        return None
    return _to_utc_microseconds(value, field)


def _check_bool(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{field} must be a bool, not {type(value).__name__}")
    return value


def _check_positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an int, not {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{field} must be positive, got {value}")
    return value


def _us_to_datetime(micros: int, field: str) -> datetime:
    try:
        return _EPOCH + micros * _ONE_MICROSECOND
    except OverflowError as exc:
        raise ValueError(f"{field} is outside the representable datetime range") from exc


def _summarise(start_us: int, end_us: int, values: list[float]) -> WindowRollup:
    window_start = _us_to_datetime(start_us, "window_start")
    window_end = _us_to_datetime(end_us, "window_end")
    if not values:
        return WindowRollup(window_start, window_end, 0, 0.0, None, None, None, None)
    ordered = sorted(values)
    try:
        total = math.fsum(ordered)
    except OverflowError:
        total = math.inf
    if not math.isfinite(total):
        raise ValueError("sum of values in a window overflows the float range")
    return WindowRollup(
        window_start=window_start,
        window_end=window_end,
        count=len(ordered),
        total=total,
        minimum=ordered[0],
        maximum=ordered[-1],
        p50=_nearest_rank(ordered, 50),
        p95=_nearest_rank(ordered, 95),
    )


def window_rollup(
    samples: Iterable[MetricSample | Mapping[str, Any]],
    *,
    width_seconds: int,
    kind: WindowKind = "fixed",
    anchor: datetime | str | None = None,
    start: datetime | str | None = None,
    end: datetime | str | None = None,
    fill_gaps: bool = True,
    max_windows: int = DEFAULT_MAX_WINDOWS,
) -> list[WindowRollup]:
    """Roll ``samples`` up into non-overlapping UTC windows.

    Args:
        samples: an iterable of :class:`MetricSample` or ``{"timestamp", "value"}``
            mappings.  Every record is validated, even those outside the range.
        width_seconds: window width in whole seconds, a positive ``int``.
        kind: ``"fixed"`` (epoch-aligned) or ``"tumbling"`` (anchor-aligned).
        anchor: alignment origin for ``"tumbling"``; must be omitted for ``"fixed"``.
        start: inclusive lower bound of the range, or ``None`` to start at the
            first sample's window.
        end: exclusive upper bound of the range, or ``None`` to end after the
            last sample's window.
        fill_gaps: emit empty windows between covered windows.
        max_windows: upper limit on the number of windows emitted, guarding
            against huge gap-filled ranges.

    Returns:
        Window rollups in ascending ``window_start`` order.  Empty input with no
        explicit range gives ``[]``.

    Raises:
        TypeError: for a wrong argument or record type.
        ValueError: for a malformed value, an invalid range or option, or too
            many windows.
    """
    if isinstance(samples, (str, bytes, bytearray)) or not isinstance(samples, Iterable):
        raise TypeError(f"samples must be an iterable of records, not {type(samples).__name__}")
    width = _check_positive_int(width_seconds, "width_seconds")
    if not isinstance(kind, str) or kind not in _KINDS:
        raise ValueError(f"kind must be one of {_KINDS}, got {kind!r}")
    if kind == "fixed" and anchor is not None:
        raise ValueError("anchor is only allowed with kind='tumbling'")
    anchor_us = 0 if anchor is None else _to_utc_microseconds(anchor, "anchor")
    fill = _check_bool(fill_gaps, "fill_gaps")
    limit = _check_positive_int(max_windows, "max_windows")
    start_us = _check_optional_datetime(start, "start")
    end_us = _check_optional_datetime(end, "end")
    if start_us is not None and end_us is not None and start_us >= end_us:
        raise ValueError("start must be before end")

    records = [_parse_record(rec, i) for i, rec in enumerate(samples)]
    points: list[tuple[int, float]] = []
    for sample in records:
        ts = _to_utc_microseconds(sample.timestamp, "timestamp")
        if start_us is not None and ts < start_us:
            continue
        if end_us is not None and ts >= end_us:
            continue
        points.append((ts, sample.value))

    if not points and (start_us is None or end_us is None):
        return []

    width_us = width * 1_000_000
    lo = start_us if start_us is not None else min(ts for ts, _ in points)
    hi = end_us if end_us is not None else max(ts for ts, _ in points) + 1
    first = (lo - anchor_us) // width_us
    last = (hi - 1 - anchor_us) // width_us

    if fill:
        if last - first + 1 > limit:
            raise ValueError(f"rollup would produce {last - first + 1} windows, above max_windows={limit}")
        buckets: dict[int, list[float]] = {idx: [] for idx in range(first, last + 1)}
    else:
        buckets = {}

    for ts, value in points:
        idx = (ts - anchor_us) // width_us
        buckets.setdefault(idx, []).append(value)
        if not fill and len(buckets) > limit:
            raise ValueError(f"rollup would produce more than max_windows={limit} windows")

    result: list[WindowRollup] = []
    for idx in sorted(buckets):
        w_start = anchor_us + idx * width_us
        result.append(_summarise(w_start, w_start + width_us, buckets[idx]))
    return result
