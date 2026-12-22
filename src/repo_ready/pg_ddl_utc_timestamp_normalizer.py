"""Normalize ISO-8601 UTC timestamps to exact integer-millisecond precision.

Pure standard library.  PostgreSQL DDL dumps and migration logs render
timestamps with anything from zero to many fractional digits; converting
them through floating-point seconds or Julian-day fractions can drift by a
millisecond.  This module keeps every step in integer arithmetic so that the
same instant taken from a public repo and from its private repo mirror always
normalizes to the same value for Graded comparisons.

Accepted input (surrounding whitespace is ignored)::

    YYYY-MM-DD(T|t| )HH:MM:SS[(.|,)fraction](Z|z|+00|+0000|+00:00|-00...)

- years ``0001`` through ``9999``; calendar dates are validated, including
  leap years;
- hours ``00``-``23``, minutes and seconds ``00``-``59`` (no leap seconds);
- any number of fractional digits, rounded half-up to whole milliseconds,
  with the carry propagated through seconds, days, months and years;
- an explicit UTC designator is required; non-zero offsets are rejected.

The canonical form is ``YYYY-MM-DDTHH:MM:SS.mmmZ`` and the integer form is
milliseconds since ``1970-01-01T00:00:00.000Z``.  Invalid input raises
:class:`TimestampError`.
"""

from __future__ import annotations

import re
from datetime import date

__all__ = [
    "MAX_EPOCH_MS",
    "MIN_EPOCH_MS",
    "TimestampError",
    "format_utc_timestamp_ms",
    "normalize_utc_timestamp",
    "parse_utc_timestamp_ms",
]

_MS_PER_SECOND = 1_000
_MS_PER_DAY = 86_400 * _MS_PER_SECOND
_UNIX_EPOCH_ORDINAL = date(1970, 1, 1).toordinal()

#: Earliest representable instant, ``0001-01-01T00:00:00.000Z``.
MIN_EPOCH_MS = (date.min.toordinal() - _UNIX_EPOCH_ORDINAL) * _MS_PER_DAY
#: Latest representable instant, ``9999-12-31T23:59:59.999Z``.
MAX_EPOCH_MS = (date.max.toordinal() - _UNIX_EPOCH_ORDINAL + 1) * _MS_PER_DAY - 1

_TIMESTAMP_RE = re.compile(
    r"(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})"
    r"[Tt ]"
    r"(?P<hour>\d{2}):(?P<minute>\d{2}):(?P<second>\d{2})"
    r"(?:[.,](?P<fraction>\d+))?"
    r"(?P<zone>[Zz]|[+-]\d{2}(?::?\d{2})?)",
    re.ASCII,
)


class TimestampError(ValueError):
    """Raised when a value is not a valid ISO-8601 UTC timestamp."""


def _fraction_to_ms(fraction: str) -> int:
    """Round a fractional-second digit string half-up to whole milliseconds."""
    padded = fraction.ljust(3, "0")
    millis = int(padded[:3])
    if len(padded) > 3 and padded[3] >= "5":
        millis += 1
    return millis


def parse_utc_timestamp_ms(text: str) -> int:
    """Return the milliseconds since the Unix epoch for an ISO-8601 UTC string."""
    if not isinstance(text, str):
        raise TimestampError(f"timestamp must be a string, got {type(text).__name__}")
    match = _TIMESTAMP_RE.fullmatch(text.strip())
    if match is None:
        raise TimestampError(f"not an ISO-8601 UTC timestamp: {text!r}")

    zone = match["zone"]
    if zone not in ("Z", "z") and any(ch not in "+-:0" for ch in zone):
        raise TimestampError(f"timestamp is not in UTC (offset {zone}): {text!r}")

    try:
        day = date(int(match["year"]), int(match["month"]), int(match["day"]))
    except ValueError as exc:
        raise TimestampError(f"invalid calendar date in {text!r}: {exc}") from None

    hour, minute, second = (int(match[name]) for name in ("hour", "minute", "second"))
    if hour > 23 or minute > 59 or second > 59:
        raise TimestampError(f"invalid time of day in {text!r}")

    seconds_of_day = hour * 3_600 + minute * 60 + second
    epoch_ms = (
        (day.toordinal() - _UNIX_EPOCH_ORDINAL) * _MS_PER_DAY
        + seconds_of_day * _MS_PER_SECOND
        + _fraction_to_ms(match["fraction"] or "")
    )
    if epoch_ms > MAX_EPOCH_MS:
        raise TimestampError(f"timestamp rounds past 9999-12-31: {text!r}")
    return epoch_ms


def format_utc_timestamp_ms(epoch_ms: int) -> str:
    """Render epoch milliseconds as canonical ``YYYY-MM-DDTHH:MM:SS.mmmZ``."""
    if isinstance(epoch_ms, bool) or not isinstance(epoch_ms, int):
        raise TimestampError(f"epoch_ms must be an int, got {type(epoch_ms).__name__}")
    if not MIN_EPOCH_MS <= epoch_ms <= MAX_EPOCH_MS:
        raise TimestampError(f"epoch_ms out of range: {epoch_ms}")

    days, ms_of_day = divmod(epoch_ms, _MS_PER_DAY)
    day = date.fromordinal(days + _UNIX_EPOCH_ORDINAL)
    seconds_of_day, millis = divmod(ms_of_day, _MS_PER_SECOND)
    hour, rest = divmod(seconds_of_day, 3_600)
    minute, second = divmod(rest, 60)
    return (
        f"{day.year:04d}-{day.month:02d}-{day.day:02d}"
        f"T{hour:02d}:{minute:02d}:{second:02d}.{millis:03d}Z"
    )


def normalize_utc_timestamp(text: str) -> str:
    """Return the canonical millisecond form of an ISO-8601 UTC timestamp."""
    return format_utc_timestamp_ms(parse_utc_timestamp_ms(text))
