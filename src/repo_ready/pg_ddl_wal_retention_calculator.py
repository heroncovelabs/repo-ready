"""Estimate PostgreSQL WAL disk usage and checkpoint cadence for steady writes.

Inputs
------
:class:`WalSettings` holds the server settings that govern checkpoints and
WAL retention (``checkpoint_timeout``, ``max_wal_size``, ``min_wal_size``,
``checkpoint_completion_target``, ``wal_segment_size``, ``wal_keep_size``
and ``checkpoint_warning``).  The workload is a single steady OLTP WAL write
rate in bytes per second.

Model
-----
PostgreSQL requests a WAL-triggered checkpoint once the WAL written since the
last checkpoint reaches ``max_wal_size / (1 + checkpoint_completion_target)``,
truncated to whole segments (minimum one).  With a steady write rate::

    trigger_bytes      = segments(max_wal_size) // (1 + target) * segment
    seconds_to_trigger = trigger_bytes / write_rate
    interval           = min(checkpoint_timeout, seconds_to_trigger)
    wal_per_checkpoint = write_rate * interval

WAL from the previous checkpoint's redo point must stay on disk until the
next checkpoint finishes, so retained WAL swings between
``target * wal_per_checkpoint`` (just after a checkpoint completes) and
``(1 + target) * wal_per_checkpoint`` (just before it completes).  Both bounds
are rounded up to whole segments plus the segment being written, and are
never below ``min_wal_size`` (recycled segments) or ``wal_keep_size``.

All arithmetic uses :class:`decimal.Decimal`; floats are rejected so results
are exact and deterministic.  Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Literal

__all__ = [
    "MIB",
    "WalRetentionEstimate",
    "WalSettings",
    "estimate_wal_retention",
    "render_wal_retention_markdown",
]

MIB = 1024 * 1024
_MIN_SEGMENT = MIB
_MAX_SEGMENT = 1024 * MIB
_MIN_TIMEOUT_S = 30
_MAX_TIMEOUT_S = 86400
_HUNDREDTHS = Decimal("0.01")
_SECONDS_PER_HOUR = Decimal(3600)

Trigger = Literal["time", "wal"]


def _to_decimal(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"{name} must be finite")
    if number < 0:
        raise ValueError(f"{name} must not be negative")
    return number


def _check_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must not be negative")
    return value


def _ceil_segments(nbytes: Decimal, segment: int) -> int:
    """Round ``nbytes`` up to a whole number of segments, in bytes."""
    count = (nbytes / segment).to_integral_value(rounding=ROUND_CEILING)
    return int(count) * segment


def _hundredths(value: Decimal) -> Decimal:
    return value.quantize(_HUNDREDTHS, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class WalSettings:
    """Checkpoint and WAL retention settings, defaulting to PostgreSQL's.

    Sizes are in bytes and durations in seconds.  ``checkpoint_completion_target``
    accepts ``Decimal``, ``int`` or numeric ``str`` and is normalized to
    ``Decimal``.  Raises ``TypeError`` for floats, bools or other types and
    ``ValueError`` for values PostgreSQL would reject or that are inconsistent.
    """

    checkpoint_timeout_s: int = 300
    max_wal_size_bytes: int = 1024 * MIB
    min_wal_size_bytes: int = 80 * MIB
    checkpoint_completion_target: Decimal = Decimal("0.9")
    wal_segment_size_bytes: int = 16 * MIB
    wal_keep_size_bytes: int = 0
    checkpoint_warning_s: int = 30

    def __post_init__(self) -> None:
        for name in (
            "checkpoint_timeout_s",
            "max_wal_size_bytes",
            "min_wal_size_bytes",
            "wal_segment_size_bytes",
            "wal_keep_size_bytes",
            "checkpoint_warning_s",
        ):
            _check_int(name, getattr(self, name))
        segment = self.wal_segment_size_bytes
        if not _MIN_SEGMENT <= segment <= _MAX_SEGMENT or segment & (segment - 1):
            raise ValueError("wal_segment_size_bytes must be a power of two between 1 MiB and 1 GiB")
        if not _MIN_TIMEOUT_S <= self.checkpoint_timeout_s <= _MAX_TIMEOUT_S:
            raise ValueError(
                f"checkpoint_timeout_s must be between {_MIN_TIMEOUT_S} and {_MAX_TIMEOUT_S}"
            )
        if self.min_wal_size_bytes < 2 * segment:
            raise ValueError("min_wal_size_bytes must be at least two WAL segments")
        if self.max_wal_size_bytes < 2 * segment:
            raise ValueError("max_wal_size_bytes must be at least two WAL segments")
        if self.min_wal_size_bytes > self.max_wal_size_bytes:
            raise ValueError("min_wal_size_bytes must not exceed max_wal_size_bytes")
        target = _to_decimal("checkpoint_completion_target", self.checkpoint_completion_target)
        if target > 1:
            raise ValueError("checkpoint_completion_target must be between 0 and 1")
        object.__setattr__(self, "checkpoint_completion_target", target)


@dataclass(frozen=True)
class WalRetentionEstimate:
    """Checkpoint cadence and WAL disk usage bounds for one steady write rate.

    Byte counts are exact integers; durations and rates are rounded half-up
    to hundredths.  ``seconds_to_wal_trigger`` is ``None`` when nothing is
    written, since the WAL trigger is then never reached.
    """

    write_rate_bytes_per_s: Decimal
    wal_trigger_bytes: int
    seconds_to_wal_trigger: Decimal | None
    checkpoint_interval_s: Decimal
    trigger: Trigger
    checkpoints_per_hour: Decimal
    wal_per_checkpoint_bytes: int
    wal_bytes_per_hour: int
    min_wal_on_disk_bytes: int
    peak_wal_on_disk_bytes: int
    max_time_driven_write_rate_bytes_per_s: Decimal
    frequent_checkpoint_warning: bool
    exceeds_max_wal_size: bool


def estimate_wal_retention(
    write_rate_bytes_per_s: object, settings: WalSettings | None = None
) -> WalRetentionEstimate:
    """Estimate checkpoint cadence and WAL disk usage for a steady write rate.

    ``write_rate_bytes_per_s`` accepts ``Decimal``, ``int`` or numeric ``str``.
    Raises ``TypeError`` for floats or other types and ``ValueError`` for
    negative or non-finite rates.
    """
    rate = _to_decimal("write_rate_bytes_per_s", write_rate_bytes_per_s)
    settings = settings if settings is not None else WalSettings()
    segment = settings.wal_segment_size_bytes
    target = settings.checkpoint_completion_target
    timeout = Decimal(settings.checkpoint_timeout_s)

    # At least two max_wal_size segments and a target <= 1 keep this >= 1 segment.
    max_segments = settings.max_wal_size_bytes // segment
    trigger_segments = (Decimal(max_segments) / (1 + target)).to_integral_value(rounding=ROUND_FLOOR)
    wal_trigger_bytes = int(trigger_segments) * segment

    seconds_to_trigger = Decimal(wal_trigger_bytes) / rate if rate > 0 else None
    if seconds_to_trigger is not None and seconds_to_trigger < timeout:
        interval, trigger = seconds_to_trigger, "wal"
    else:
        interval, trigger = timeout, "time"
    wal_per_checkpoint = rate * interval

    floor_bytes = _ceil_segments(Decimal(settings.min_wal_size_bytes), segment)
    if settings.wal_keep_size_bytes:
        keep_bytes = _ceil_segments(Decimal(settings.wal_keep_size_bytes), segment) + segment
        floor_bytes = max(floor_bytes, keep_bytes)
    low = _ceil_segments(target * wal_per_checkpoint, segment) + segment
    peak = _ceil_segments((1 + target) * wal_per_checkpoint, segment) + segment

    return WalRetentionEstimate(
        write_rate_bytes_per_s=rate,
        wal_trigger_bytes=wal_trigger_bytes,
        seconds_to_wal_trigger=None if seconds_to_trigger is None else _hundredths(seconds_to_trigger),
        checkpoint_interval_s=_hundredths(interval),
        trigger=trigger,
        checkpoints_per_hour=_hundredths(_SECONDS_PER_HOUR / interval),
        wal_per_checkpoint_bytes=int(wal_per_checkpoint.to_integral_value(rounding=ROUND_CEILING)),
        wal_bytes_per_hour=int((rate * _SECONDS_PER_HOUR).to_integral_value(rounding=ROUND_CEILING)),
        min_wal_on_disk_bytes=max(low, floor_bytes),
        peak_wal_on_disk_bytes=max(peak, floor_bytes),
        max_time_driven_write_rate_bytes_per_s=_hundredths(Decimal(wal_trigger_bytes) / timeout),
        frequent_checkpoint_warning=trigger == "wal" and interval < settings.checkpoint_warning_s,
        exceeds_max_wal_size=max(peak, floor_bytes) > settings.max_wal_size_bytes,
    )


def _mib(nbytes: int) -> str:
    return f"{_hundredths(Decimal(nbytes) / MIB)} MiB"


def render_wal_retention_markdown(estimate: WalRetentionEstimate) -> str:
    """Render an estimate as a Markdown table for a public repo or private repo report."""
    rows = [
        ("Write rate", f"{_hundredths(estimate.write_rate_bytes_per_s)} B/s"),
        ("Checkpoint trigger", estimate.trigger),
        ("Checkpoint interval", f"{estimate.checkpoint_interval_s} s"),
        ("Checkpoints per hour", str(estimate.checkpoints_per_hour)),
        ("WAL per checkpoint", _mib(estimate.wal_per_checkpoint_bytes)),
        ("WAL per hour", _mib(estimate.wal_bytes_per_hour)),
        ("WAL on disk (min)", _mib(estimate.min_wal_on_disk_bytes)),
        ("WAL on disk (peak)", _mib(estimate.peak_wal_on_disk_bytes)),
        ("Max time-driven write rate", f"{estimate.max_time_driven_write_rate_bytes_per_s} B/s"),
    ]
    lines = ["## WAL retention estimate", "", "| Metric | Value |", "| --- | --- |"]
    lines.extend(f"| {name} | {value} |" for name, value in rows)
    warnings = []
    if estimate.frequent_checkpoint_warning:
        warnings.append("- Checkpoints occur more often than checkpoint_warning; consider raising max_wal_size.")
    if estimate.exceeds_max_wal_size:
        warnings.append(
            "- Peak WAL on disk exceeds max_wal_size; review wal_keep_size and checkpoint_completion_target."
        )
    if warnings:
        lines.extend(["", "### Warnings", "", *warnings])
    lines.extend(["", "_The Ormas team_", ""])
    return "\n".join(lines)
