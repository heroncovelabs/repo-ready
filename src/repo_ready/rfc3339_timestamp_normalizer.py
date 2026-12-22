"""Normalize RFC 3339 timestamps with arbitrary offsets to canonical UTC.

Pure standard library.  :func:`normalize_rfc3339_timestamp` accepts the
``date-time`` production of RFC 3339 section 5.6::

    YYYY-MM-DDTHH:MM:SS[.fraction](Z | +HH:MM | -HH:MM)

and returns the same instant as ``YYYY-MM-DDTHH:MM:SS[.fraction]Z``.

Canonical form
--------------
* The date and time are shifted by the offset into UTC; ``-00:00``
  ("offset unknown") denotes UTC as well.
* The ``T`` separator and ``Z`` suffix are always upper case.
* The fraction keeps every significant digit given (no rounding or
  truncation) with trailing zeros removed; an all-zero fraction is dropped.
* A leap second (``:60``) is kept when it falls on the last minute of a
  month in UTC, as RFC 3339 appendix D requires.

Accepted variations
-------------------
Per RFC 3339 section 5.6, ``t``/``z`` may be lower case and the date and
time may be separated by a single space instead of ``T``.

Anything else raises :class:`Rfc3339TimestampError` (a :class:`ValueError`):
missing offsets, out-of-range fields, impossible dates, non-ASCII digits,
surrounding whitespace, and instants that fall outside years 0001-9999 after
conversion to UTC.  Non-string input raises :class:`TypeError`.
"""

from __future__ import annotations

import calendar
import re
from datetime import datetime, timedelta, timezone

__all__ = ["Rfc3339TimestampError", "normalize_rfc3339_timestamp"]

_RFC3339_PATTERN = re.compile(
    r"(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})"
    r"[Tt ]"
    r"(?P<hour>\d{2}):(?P<minute>\d{2}):(?P<second>\d{2})"
    r"(?:\.(?P<fraction>\d+))?"
    r"(?:(?P<zulu>[Zz])|(?P<sign>[+-])(?P<offset_hour>\d{2}):(?P<offset_minute>\d{2}))",
    re.ASCII,
)

_LEAP_SECOND = 60


class Rfc3339TimestampError(ValueError):
    """Raised when a value is not a valid, representable RFC 3339 timestamp."""


def normalize_rfc3339_timestamp(value: str) -> str:
    """Return ``value`` as a canonical UTC RFC 3339 string ending in ``Z``.

    Raises :class:`TypeError` for non-string input and
    :class:`Rfc3339TimestampError` for malformed or out-of-range timestamps.
    """
    if not isinstance(value, str):
        raise TypeError(f"timestamp must be a str, got {type(value).__name__}")

    match = _RFC3339_PATTERN.fullmatch(value)
    if match is None:
        raise Rfc3339TimestampError(f"not an RFC 3339 timestamp: {value!r}")

    second = int(match["second"])
    if second > _LEAP_SECOND:
        raise Rfc3339TimestampError(f"second out of range in {value!r}")
    is_leap_second = second == _LEAP_SECOND

    offset = _parse_offset(match, value)
    try:
        local = datetime(
            int(match["year"]),
            int(match["month"]),
            int(match["day"]),
            int(match["hour"]),
            int(match["minute"]),
            59 if is_leap_second else second,
            tzinfo=offset,
        )
    except ValueError as exc:
        raise Rfc3339TimestampError(f"invalid date or time in {value!r}: {exc}") from exc

    try:
        utc = local.astimezone(timezone.utc)
    except OverflowError as exc:
        raise Rfc3339TimestampError(f"{value!r} is outside the representable UTC range") from exc

    if is_leap_second and not _is_month_end_last_minute(utc):
        raise Rfc3339TimestampError(
            f"leap second in {value!r} does not fall on the last minute of a month in UTC"
        )

    fraction = (match["fraction"] or "").rstrip("0")
    return (
        f"{utc.year:04d}-{utc.month:02d}-{utc.day:02d}"
        f"T{utc.hour:02d}:{utc.minute:02d}:{_LEAP_SECOND if is_leap_second else utc.second:02d}"
        f"{'.' + fraction if fraction else ''}Z"
    )


def _parse_offset(match: re.Match[str], value: str) -> timezone:
    if match["zulu"]:
        return timezone.utc
    offset_hour = int(match["offset_hour"])
    offset_minute = int(match["offset_minute"])
    if offset_hour > 23 or offset_minute > 59:
        raise Rfc3339TimestampError(f"offset out of range in {value!r}")
    delta = timedelta(hours=offset_hour, minutes=offset_minute)
    return timezone(-delta if match["sign"] == "-" else delta)


def _is_month_end_last_minute(moment: datetime) -> bool:
    last_day = calendar.monthrange(moment.year, moment.month)[1]
    return moment.day == last_day and moment.hour == 23 and moment.minute == 59
