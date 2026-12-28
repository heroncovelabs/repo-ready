"""Fixed and tumbling UTC time-window metric rollups (variant d28c-065).

Samples are bucketed into consecutive, non-overlapping windows of
``window_seconds`` width.  A window includes its start and excludes its end.

* ``mode="fixed"`` anchors window boundaries to the Unix epoch (1970-01-01
  UTC) unless an explicit ``origin`` is given.
* ``mode="tumbling"`` anchors window boundaries to ``origin`` when given,
  otherwise to the earliest sample timestamp.

With ``fill_gaps=True`` (the default) every window between the first and the
last populated window is emitted, and empty windows carry ``count == 0`` and
``None`` for the value statistics.  Output is always sorted by window start.

Percentiles use the nearest-rank method, which always returns an observed
value.  Only the standard library is used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable, Sequence

__all__ = [
    "MAX_WINDOWS",
    "MODES",
    "Sample",
    "WindowSummary",
    "percentile",
    "window_rollup",
]

MODES = ("fixed", "tumbling")
MAX_WINDOWS = 100_000

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_MICROSECOND = timedelta(microseconds=1)


def _utc(value: object, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, got {type(value).__name__}")
    if value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return value.astimezone(timezone.utc)


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is out of range") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


@dataclass(frozen=True)
class Sample:
    """One metric observation; ``timestamp`` is normalised to UTC."""

    timestamp: datetime
    value: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", _utc(self.timestamp, "timestamp"))
        object.__setattr__(self, "value", _finite(self.value, "value"))


@dataclass(frozen=True)
class WindowSummary:
    """Aggregate of one window. Empty windows have ``count == 0``."""

    window_start: datetime
    window_end: datetime
    count: int
    total: float
    minimum: float | None
    maximum: float | None
    p50: float | None
    p95: float | None


def percentile(values: Sequence[float], pct: float) -> float:
    """Return the nearest-rank ``pct`` percentile of ``values``.

    ``pct`` must be in ``(0, 100]``; ``values`` must be non-empty and finite.
    """
    if isinstance(pct, bool) or not isinstance(pct, (int, float)):
        raise TypeError(f"pct must be a real number, got {type(pct).__name__}")
    if not 0 < pct <= 100:
        raise ValueError(f"pct must be in (0, 100], got {pct!r}")
    if not values:
        raise ValueError("percentile of an empty sequence is undefined")
    ordered = sorted(_finite(v, "value") for v in values)
    rank = max(1, math.ceil(pct * len(ordered) / 100))
    return ordered[rank - 1]


def _summarise(start: datetime, end: datetime, values: list[float]) -> WindowSummary:
    if not values:
        return WindowSummary(start, end, 0, 0.0, None, None, None, None)
    return WindowSummary(
        start,
        end,
        len(values),
        math.fsum(values),
        min(values),
        max(values),
        percentile(values, 50),
        percentile(values, 95),
    )


def window_rollup(
    samples: Iterable[Sample],
    window_seconds: int,
    *,
    mode: str = "fixed",
    origin: datetime | None = None,
    fill_gaps: bool = True,
) -> list[WindowSummary]:
    """Roll ``samples`` up into consecutive windows of ``window_seconds``.

    Raises ``TypeError`` for wrong argument or record types and ``ValueError``
    for non-positive widths, unknown modes, naive datetimes, or gap filling
    that would exceed :data:`MAX_WINDOWS` windows.
    """
    if isinstance(window_seconds, bool) or not isinstance(window_seconds, int):
        raise TypeError(
            f"window_seconds must be an int, got {type(window_seconds).__name__}"
        )
    if window_seconds <= 0:
        raise ValueError(f"window_seconds must be positive, got {window_seconds}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if not isinstance(fill_gaps, bool):
        raise TypeError(f"fill_gaps must be a bool, got {type(fill_gaps).__name__}")

    items = list(samples)
    for item in items:
        if not isinstance(item, Sample):
            raise TypeError(f"samples must contain Sample, got {type(item).__name__}")
    if origin is not None:
        origin = _utc(origin, "origin")
    if not items:
        return []
    if origin is None:
        origin = _EPOCH if mode == "fixed" else min(s.timestamp for s in items)

    width = timedelta(seconds=window_seconds)
    width_us = window_seconds * 1_000_000
    buckets: dict[int, list[float]] = {}
    for sample in items:
        offset_us = (sample.timestamp - origin) // _MICROSECOND
        buckets.setdefault(offset_us // width_us, []).append(sample.value)

    low, high = min(buckets), max(buckets)
    if fill_gaps:
        if high - low + 1 > MAX_WINDOWS:
            raise ValueError(
                f"rollup would produce {high - low + 1} windows; limit is {MAX_WINDOWS}"
            )
        indexes: list[int] = list(range(low, high + 1))
    else:
        indexes = sorted(buckets)

    rollups: list[WindowSummary] = []
    for index in indexes:
        start = origin + index * width
        rollups.append(_summarise(start, start + width, buckets.get(index, [])))
    return rollups
