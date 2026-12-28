"""Fixed and tumbling UTC time-window metric rollups (variant d28c-015).

Pure standard library.  :func:`rollup_windows` groups :class:`MetricSample`
records (or mappings with ``timestamp`` and ``value`` keys) into consecutive
UTC windows of ``width_seconds`` and summarises each window with count, sum,
min, max, mean and nearest-rank p50/p95.

Two window layouts are supported:

- ``"fixed"``: window boundaries sit on multiples of the width counted from
  the Unix epoch, so every run with the same width shares the same grid.
- ``"tumbling"``: windows are consecutive, non-overlapping slices starting at
  ``anchor`` (default: the earliest sample).

With ``fill_gaps=True`` (the default) every window between the first and the
last populated window is emitted, empty ones with ``count == 0`` and no
summary values, so a time series has no silent holes.

Output is sorted by window start.  Invalid input raises ``TypeError`` for the
wrong type and ``ValueError`` for a wrong value; nothing is silently skipped.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

__all__ = [
    "MAX_WINDOWS",
    "WINDOW_KINDS",
    "MetricSample",
    "WindowRollup",
    "percentile",
    "rollup_windows",
]

WindowKind = Literal["fixed", "tumbling"]
WINDOW_KINDS: tuple[str, ...] = ("fixed", "tumbling")
MAX_WINDOWS = 1_000_000
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_RECORD_KEYS = frozenset({"timestamp", "value"})


@dataclass(frozen=True)
class MetricSample:
    """One metric observation; ``timestamp`` must be timezone-aware."""

    timestamp: datetime
    value: float


@dataclass(frozen=True)
class WindowRollup:
    """Summary of one window ``[start, end)``.

    Summary fields are ``None`` for a gap-filled window with no samples.
    """

    start: datetime
    end: datetime
    count: int
    total: float | None
    minimum: float | None
    maximum: float | None
    mean: float | None
    p50: float | None
    p95: float | None
    filled: bool


def _check_timestamp(value: Any, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{field} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    return value.astimezone(timezone.utc)


def _check_value(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"value must be a number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError("value is out of float range") from exc
    if not math.isfinite(number):
        raise ValueError("value must be finite")
    return number


def _coerce_sample(record: Any, index: int) -> MetricSample:
    if isinstance(record, MetricSample):
        return MetricSample(
            timestamp=_check_timestamp(record.timestamp, f"sample[{index}].timestamp"),
            value=_check_value(record.value),
        )
    if isinstance(record, Mapping):
        keys = set(record.keys())
        if not all(isinstance(k, str) for k in keys):
            raise TypeError(f"sample[{index}] has non-string keys")
        missing = _RECORD_KEYS - keys
        if missing:
            raise ValueError(f"sample[{index}] is missing {sorted(missing)}")
        unknown = keys - _RECORD_KEYS
        if unknown:
            raise ValueError(f"sample[{index}] has unknown keys {sorted(unknown)}")
        timestamp = record["timestamp"]
        if isinstance(timestamp, str):
            try:
                timestamp = datetime.fromisoformat(timestamp)
            except ValueError as exc:
                raise ValueError(f"sample[{index}].timestamp is not ISO 8601") from exc
        return MetricSample(
            timestamp=_check_timestamp(timestamp, f"sample[{index}].timestamp"),
            value=_check_value(record["value"]),
        )
    raise TypeError(
        f"sample[{index}] must be a MetricSample or mapping, "
        f"got {type(record).__name__}"
    )


def _check_width(width_seconds: Any) -> timedelta:
    if isinstance(width_seconds, bool) or not isinstance(width_seconds, int):
        raise TypeError("width_seconds must be an int")
    if width_seconds <= 0:
        raise ValueError("width_seconds must be positive")
    return timedelta(seconds=width_seconds)


def percentile(values: Iterable[Any], pct: Any) -> float:
    """Nearest-rank percentile of finite numbers; ``pct`` is in ``[0, 100]``."""
    if isinstance(pct, bool) or not isinstance(pct, (int, float)):
        raise TypeError("pct must be a number")
    if not 0 <= pct <= 100 or not math.isfinite(pct):
        raise ValueError("pct must be within [0, 100]")
    if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, Iterable):
        raise TypeError("values must be an iterable of numbers")
    ordered = sorted(_check_value(v) for v in values)
    if not ordered:
        raise ValueError("cannot take a percentile of no values")
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def _summarise(
    start: datetime, end: datetime, values: list[float] | None
) -> WindowRollup:
    if not values:
        return WindowRollup(start, end, 0, None, None, None, None, None, None, True)
    try:
        total = math.fsum(values)
    except OverflowError as exc:
        raise ValueError("window sum is out of float range") from exc
    if not math.isfinite(total):
        raise ValueError("window sum is out of float range")
    ordered = sorted(values)
    return WindowRollup(
        start=start,
        end=end,
        count=len(values),
        total=total,
        minimum=ordered[0],
        maximum=ordered[-1],
        mean=total / len(values),
        p50=ordered[max(1, math.ceil(0.5 * len(ordered))) - 1],
        p95=ordered[max(1, math.ceil(0.95 * len(ordered))) - 1],
        filled=False,
    )


def rollup_windows(
    samples: Iterable[MetricSample | Mapping[str, Any]],
    width_seconds: int,
    *,
    kind: WindowKind = "fixed",
    anchor: datetime | None = None,
    fill_gaps: bool = True,
) -> list[WindowRollup]:
    """Roll ``samples`` up into UTC windows of ``width_seconds``.

    ``kind`` selects the layout (see module docstring); ``anchor`` is only
    used by ``"tumbling"`` and defaults to the earliest sample.  Returns ``[]``
    for no samples.  Raises ``ValueError`` if more than :data:`MAX_WINDOWS`
    windows would be produced.
    """
    width = _check_width(width_seconds)
    if not isinstance(kind, str) or kind not in WINDOW_KINDS:
        raise ValueError(f"kind must be one of {WINDOW_KINDS}")
    if not isinstance(fill_gaps, bool):
        raise TypeError("fill_gaps must be a bool")
    if anchor is not None and kind != "tumbling":
        raise ValueError("anchor is only valid for kind='tumbling'")
    if anchor is not None:
        anchor = _check_timestamp(anchor, "anchor")
    if isinstance(samples, (str, bytes, Mapping)) or not isinstance(samples, Iterable):
        raise TypeError("samples must be an iterable of samples")

    records = [_coerce_sample(r, i) for i, r in enumerate(samples)]
    if not records:
        return []

    if kind == "fixed":
        origin = _EPOCH
    else:
        origin = anchor if anchor is not None else min(r.timestamp for r in records)

    buckets: dict[int, list[float]] = {}
    for record in records:
        index = (record.timestamp - origin) // width
        buckets.setdefault(index, []).append(record.value)

    first, last = min(buckets), max(buckets)
    indices: list[int] = list(range(first, last + 1)) if fill_gaps else sorted(buckets)
    if len(indices) > MAX_WINDOWS:
        raise ValueError(f"would produce more than {MAX_WINDOWS} windows")

    rollups: list[WindowRollup] = []
    for index in indices:
        start = origin + width * index
        rollups.append(_summarise(start, start + width, buckets.get(index)))
    return rollups
