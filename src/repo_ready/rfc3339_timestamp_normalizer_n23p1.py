"""Normalize RFC 3339 timestamps to canonical UTC ``Z``-suffix strings.

``normalize_rfc3339`` accepts an RFC 3339 ``date-time`` with any numeric offset
(or ``Z``) and returns the same instant as ``YYYY-MM-DDTHH:MM:SS[.f]Z``::

    >>> normalize_rfc3339("2024-03-01T01:30:00.500+02:00")
    '2024-02-29T23:30:00.5Z'

Canonical form and accepted input:

* ``T`` and ``Z`` may be lower case on input and are upper case on output.  A
  space in place of ``T``, surrounding whitespace and non-ASCII digits are
  rejected.
* Fractional seconds of any length are kept exactly (never rounded); trailing
  zeros are dropped, along with the point if nothing remains.
* ``-00:00`` (unknown local offset) is treated as UTC.
* A leap second (``:60``) is accepted only where it falls on 23:59:60 UTC on
  the last day of a month.  No table of announced leap seconds is consulted.
* The local year and the UTC year must both lie in 0001-9999, so year 0000 is
  rejected.

Invalid values raise without echoing the input into the error message.
"""

from __future__ import annotations

import calendar
import re
from datetime import datetime, timedelta

_TIMESTAMP = re.compile(
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})"
    r"[Tt]([0-9]{2}):([0-9]{2}):([0-9]{2})"
    r"(?:\.([0-9]+))?"
    r"(?:[Zz]|([+-])([0-9]{2}):([0-9]{2}))"
)


def normalize_rfc3339(value: str) -> str:
    """Return ``value`` converted to a canonical UTC ``Z``-suffix timestamp.

    Raises ``TypeError`` if ``value`` is not a string, and ``ValueError`` if it
    is not a valid RFC 3339 timestamp or its UTC year is outside 0001-9999.
    """
    if not isinstance(value, str):
        raise TypeError("timestamp must be a string")
    match = _TIMESTAMP.fullmatch(value)
    if match is None:
        raise ValueError("timestamp is not in RFC 3339 date-time format")

    year, month, day, hour, minute, second = (int(part) for part in match.groups()[:6])
    fraction = (match[7] or "").rstrip("0")
    if second > 60:
        raise ValueError("timestamp has an out-of-range date or time field")

    offset = timedelta()
    if match[8]:
        offset_hours, offset_minutes = int(match[9]), int(match[10])
        if offset_hours > 23 or offset_minutes > 59:
            raise ValueError("timestamp has an out-of-range offset")
        offset = timedelta(hours=offset_hours, minutes=offset_minutes)
        if match[8] == "-":
            offset = -offset

    # Offsets are whole minutes, so seconds (including a leap second, which
    # datetime cannot represent) pass through the conversion unchanged.
    try:
        local = datetime(year, month, day, hour, minute)
    except ValueError:
        raise ValueError("timestamp has an out-of-range date or time field") from None
    try:
        utc = local - offset
    except OverflowError:
        raise ValueError("timestamp is outside years 0001-9999 in UTC") from None

    if second == 60 and not (
        (utc.hour, utc.minute) == (23, 59)
        and utc.day == calendar.monthrange(utc.year, utc.month)[1]
    ):
        raise ValueError("timestamp has a misplaced leap second")

    suffix = f".{fraction}" if fraction else ""
    return (
        f"{utc.year:04d}-{utc.month:02d}-{utc.day:02d}"
        f"T{utc.hour:02d}:{utc.minute:02d}:{second:02d}{suffix}Z"
    )
