"""Parse RFC 3339 timestamps and normalize them to canonical UTC strings.

The canonical form is ``YYYY-MM-DDTHH:MM:SS[.f]Z`` where the optional
fraction holds at most six digits (microseconds) with trailing zeros
removed. Fractions finer than a microsecond are truncated, never rounded,
so the output is stable for a given input.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

__all__ = [
    "RFC3339Error",
    "format_utc",
    "normalize_rfc3339",
    "parse_rfc3339",
]

_RFC3339_RE = re.compile(
    r"""
    (?P<year>[0-9]{4})-(?P<month>[0-9]{2})-(?P<day>[0-9]{2})
    [Tt ]
    (?P<hour>[0-9]{2}):(?P<minute>[0-9]{2}):(?P<second>[0-9]{2})
    (?:\.(?P<fraction>[0-9]+))?
    (?P<offset>[Zz]|(?P<sign>[+-])(?P<off_hour>[0-9]{2}):(?P<off_minute>[0-9]{2}))
    """,
    re.VERBOSE | re.ASCII,
)


class RFC3339Error(ValueError):
    """Raised when a value is not a valid, representable RFC 3339 timestamp."""


def parse_rfc3339(value: str) -> datetime:
    """Parse an RFC 3339 timestamp into an aware ``datetime`` in UTC.

    Accepts ``T``, ``t`` or a single space as the date/time separator and
    ``Z``, ``z`` or a numeric ``+HH:MM``/``-HH:MM`` offset. ``-00:00``
    (unknown local offset) is treated as UTC. Leap seconds (``:60``) are
    rejected because ``datetime`` cannot represent them.
    """
    if not isinstance(value, str):
        raise TypeError(f"timestamp must be a str, got {type(value).__name__}")

    match = _RFC3339_RE.fullmatch(value)
    if match is None:
        raise RFC3339Error(f"not an RFC 3339 timestamp: {value!r}")

    second = int(match["second"])
    if second == 60:
        raise RFC3339Error(f"leap seconds are not supported: {value!r}")

    offset = timedelta(0)
    if match["sign"] is not None:
        off_hour = int(match["off_hour"])
        off_minute = int(match["off_minute"])
        if off_hour > 23 or off_minute > 59:
            raise RFC3339Error(f"invalid UTC offset in {value!r}")
        offset = timedelta(hours=off_hour, minutes=off_minute)
        if match["sign"] == "-":
            offset = -offset

    fraction = match["fraction"] or ""
    microsecond = int(fraction[:6].ljust(6, "0"))

    try:
        local = datetime(
            int(match["year"]),
            int(match["month"]),
            int(match["day"]),
            int(match["hour"]),
            int(match["minute"]),
            second,
            microsecond,
            tzinfo=timezone(offset),
        )
    except ValueError as exc:
        raise RFC3339Error(f"invalid date or time in {value!r}: {exc}") from exc

    try:
        return local.astimezone(timezone.utc)
    except OverflowError as exc:
        raise RFC3339Error(f"timestamp out of range in UTC: {value!r}") from exc


def format_utc(moment: datetime) -> str:
    """Format an aware ``datetime`` as a canonical UTC ``Z``-suffixed string."""
    if not isinstance(moment, datetime):
        raise TypeError(f"moment must be a datetime, got {type(moment).__name__}")
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise RFC3339Error("cannot format a naive datetime as UTC")

    try:
        utc = moment.astimezone(timezone.utc)
    except OverflowError as exc:
        raise RFC3339Error("datetime out of range in UTC") from exc

    text = f"{utc.year:04d}-{utc.month:02d}-{utc.day:02d}T{utc:%H:%M:%S}"
    if utc.microsecond:
        text += "." + f"{utc.microsecond:06d}".rstrip("0")
    return text + "Z"


def normalize_rfc3339(value: str) -> str:
    """Normalize an RFC 3339 timestamp to its canonical UTC ``Z`` form."""
    return format_utc(parse_rfc3339(value))
