"""UTC time-window rollups of metric samples (variant d28c-045).

Inputs
------
:class:`MetricSample` is one observation: a timezone-aware ``datetime`` and a
finite real ``value``.  Naive datetimes, booleans, strings, NaN and infinities
are rejected.

Windows
-------
Both modes produce contiguous, non-overlapping, half-open windows
``[window_start, window_end)`` of equal ``width``:

* ``"fixed"``    -- windows are aligned to the Unix epoch (UTC), so a 1 hour
  width yields boundaries at whole UTC hours.
* ``"tumbling"`` -- windows are anchored at ``origin`` (or, when absent, at the
  range start / earliest sample).

Samples outside an explicit ``[start, end)`` range are ignored.  When
``fill_gaps`` is true every window in the covered range is emitted, with
``count == 0`` and ``None`` statistics for empty windows.

Summaries
---------
``p50``/``p95`` use the nearest-rank method on the sorted window values: the
q-th percentile of ``n`` values is the value at 1-based rank
``max(1, ceil(q * n / 100))``.  Output is ordered by ``window_start``
ascending; results do not depend on input order.

Only the Python standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "MAX_BUCKETS",
    "MODES",
    "MetricSample",
    "WindowSummary",
    "percentile",
    "window_rollup",
]

MODES: frozenset[str] = frozenset({"fixed", "tumbling"})
"""Supported window alignment modes."""

MAX_BUCKETS: int = 100_000
"""Upper bound on the number of windows one rollup may emit (guards gap filling)."""

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_ONE_MICRO = timedelta(microseconds=1)


def _check_aware(name: str, value: object) -> None:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")


def _micros(value: datetime) -> int:
    """Exact integer microseconds since the Unix epoch (UTC)."""
    return (value - _EPOCH) // _ONE_MICRO


def _check_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to represent as a float") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


@dataclass(frozen=True)
class MetricSample:
    """One validated observation."""

    timestamp: datetime
    value: float

    def __post_init__(self) -> None:
        _check_aware("timestamp", self.timestamp)
        object.__setattr__(self, "value", _check_number("value", self.value))


@dataclass(frozen=True)
class WindowSummary:
    """Rollup of one window ``[window_start, window_end)``.

    Statistics are ``None`` when ``count`` is zero.  ``sum`` is ``0.0`` for an
    empty window.  ``is_gap`` marks windows filled in without any sample.
    """

    window_start: datetime
    window_end: datetime
    count: int
    sum: float
    min: float | None
    max: float | None
    mean: float | None
    p50: float | None
    p95: float | None
    is_gap: bool


def percentile(values: Iterable[float], q: float) -> float:
    """Nearest-rank percentile ``q`` (0..100) of ``values``.

    Raises ``ValueError`` for an empty sequence or an out-of-range ``q``, and
    ``TypeError`` for non-numeric entries or a non-numeric ``q``.
    """
    if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, Iterable):
        raise TypeError("values must be an iterable of numbers")
    checked = sorted(_check_number("value", v) for v in values)
    qv = _check_number("q", q)
    if not 0.0 <= qv <= 100.0:
        raise ValueError("q must be within 0..100")
    if not checked:
        raise ValueError("cannot take a percentile of no values")
    rank = max(1, math.ceil(qv * len(checked) / 100.0))
    return checked[min(rank, len(checked)) - 1]


def _check_optional_datetime(name: str, value: object) -> datetime | None:
    if value is None:
        return None
    _check_aware(name, value)
    return value


def _from_micros(us: int) -> datetime:
    try:
        return _EPOCH + timedelta(microseconds=us)
    except OverflowError as exc:
        raise ValueError("window boundary is outside the datetime range") from exc


def window_rollup(
    samples: Iterable[MetricSample],
    width: timedelta,
    *,
    mode: str = "fixed",
    origin: datetime | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    fill_gaps: bool = True,
) -> tuple[WindowSummary, ...]:
    """Roll ``samples`` up into UTC windows of ``width``.

    Parameters
    ----------
    samples:
        Iterable of :class:`MetricSample`; every record is validated.
    width:
        Positive ``timedelta`` of at least one microsecond.
    mode:
        ``"fixed"`` (epoch-aligned) or ``"tumbling"`` (anchored).
    origin:
        Anchor for ``"tumbling"`` only; must be ``None`` for ``"fixed"``.
    start, end:
        Optional timezone-aware bounds ``[start, end)``.  ``end`` must be later
        than ``start``.
    fill_gaps:
        When true, emit empty windows between the first and last covered window.

    Raises ``TypeError`` for wrong argument or record types and ``ValueError``
    for wrong values (naive datetimes, non-finite values, bad widths, too many
    windows, ...).
    """
    if isinstance(samples, (str, bytes, Mapping)) or not isinstance(samples, Iterable):
        raise TypeError("samples must be an iterable of MetricSample")
    records = tuple(samples)
    for record in records:
        if not isinstance(record, MetricSample):
            raise TypeError(
                f"every sample must be a MetricSample, got {type(record).__name__}"
            )
        _check_aware("timestamp", record.timestamp)
        _check_number("value", record.value)

    if not isinstance(width, timedelta):
        raise TypeError(f"width must be a timedelta, got {type(width).__name__}")
    width_us = width // _ONE_MICRO
    if width_us <= 0:
        raise ValueError("width must be a positive duration of at least 1 microsecond")

    if not isinstance(mode, str):
        raise TypeError(f"mode must be a str, got {type(mode).__name__}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {sorted(MODES)}, got {mode!r}")
    if not isinstance(fill_gaps, bool):
        raise TypeError("fill_gaps must be a bool")

    origin = _check_optional_datetime("origin", origin)
    start = _check_optional_datetime("start", start)
    end = _check_optional_datetime("end", end)
    if origin is not None and mode == "fixed":
        raise ValueError("origin is only valid for mode='tumbling'")
    if start is not None and end is not None and end <= start:
        raise ValueError("end must be later than start")

    start_us = None if start is None else _micros(start)
    end_us = None if end is None else _micros(end)
    inside: list[tuple[int, float]] = []
    for r in records:
        us = _micros(r.timestamp)
        if (start_us is None or us >= start_us) and (end_us is None or us < end_us):
            inside.append((us, r.value))
    inside.sort()
    kept = [us for us, _ in inside]

    if mode == "fixed":
        anchor = 0
    elif origin is not None:
        anchor = _micros(origin)
    elif start_us is not None:
        anchor = start_us
    elif kept:
        anchor = kept[0]
    else:
        return ()

    def bucket_of(us: int) -> int:
        return (us - anchor) // width_us

    # Bucket index bounds of the covered range.
    lo = bucket_of(start_us) if start_us is not None else (
        bucket_of(kept[0]) if kept else None
    )
    if end_us is not None:
        hi = -((anchor - end_us) // width_us) - 1  # ceil((end-anchor)/w) - 1
    else:
        hi = bucket_of(kept[-1]) if kept else None
    if lo is None or hi is None or lo > hi:
        return ()
    if hi - lo + 1 > MAX_BUCKETS:
        raise ValueError(f"rollup would emit more than {MAX_BUCKETS} windows")

    grouped: dict[int, list[float]] = {}
    for us, value in inside:
        grouped.setdefault(bucket_of(us), []).append(value)

    indices = range(lo, hi + 1) if fill_gaps else sorted(grouped)
    out: list[WindowSummary] = []
    for idx in indices:
        w_start = _from_micros(anchor + idx * width_us)
        w_end = _from_micros(anchor + (idx + 1) * width_us)
        vals = grouped.get(idx, [])
        if not vals:
            out.append(
                WindowSummary(
                    window_start=w_start,
                    window_end=w_end,
                    count=0,
                    sum=0.0,
                    min=None,
                    max=None,
                    mean=None,
                    p50=None,
                    p95=None,
                    is_gap=True,
                )
            )
            continue
        total = math.fsum(vals)
        out.append(
            WindowSummary(
                window_start=w_start,
                window_end=w_end,
                count=len(vals),
                sum=total,
                min=min(vals),
                max=max(vals),
                mean=total / len(vals),
                p50=percentile(vals, 50),
                p95=percentile(vals, 95),
                is_gap=False,
            )
        )
    return tuple(out)
