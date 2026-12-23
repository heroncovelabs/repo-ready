"""Parse HTTP ``Retry-After`` header values into a delay relative to a UTC clock.

RFC 7231 section 7.1.3 allows two forms for the header value:

* ``delay-seconds`` - a non-negative decimal integer number of seconds, e.g.
  ``120``.
* ``HTTP-date`` - an absolute point in time in the IMF-fixdate form, e.g.
  ``Sun, 06 Nov 1994 08:49:37 GMT``.

:func:`parse_retry_after` turns either form into a :class:`datetime.timedelta`
measured from an explicit ``now`` clock value, so the result never depends on
the wall clock of the machine running the code.  An HTTP-date that is at or
before ``now`` yields a zero delay.

Malformed input is rejected with :class:`ValueError`; the message quotes only
the fixed reason, never the header value.  Weekday and month names are matched
against fixed English tables, so parsing does not depend on the locale.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

_DELTA_SECONDS_RE = re.compile(r"\A[0-9]+\Z")
_IMF_FIXDATE_RE = re.compile(
    r"\A(?P<weekday>[A-Za-z]{3}), (?P<day>[0-9]{2}) (?P<month>[A-Za-z]{3}) "
    r"(?P<year>[0-9]{4}) (?P<hour>[0-9]{2}):(?P<minute>[0-9]{2}):"
    r"(?P<second>[0-9]{2}) GMT\Z"
)
_WEEKDAYS = frozenset({"Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"})
_MONTHS = {
    "Jan": 1,
    "Feb": 2,
    "Mar": 3,
    "Apr": 4,
    "May": 5,
    "Jun": 6,
    "Jul": 7,
    "Aug": 8,
    "Sep": 9,
    "Oct": 10,
    "Nov": 11,
    "Dec": 12,
}


def _require_utc_clock(now: datetime) -> datetime:
    """Return ``now`` as an aware UTC datetime, rejecting naive values."""
    if not isinstance(now, datetime):
        raise TypeError("now must be a datetime.datetime")
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    return now.astimezone(timezone.utc)


def _parse_delta_seconds(value: str) -> timedelta:
    """Parse the ``delay-seconds`` form of the header."""
    if not _DELTA_SECONDS_RE.match(value):
        raise ValueError("delay-seconds must be a non-negative integer")
    return timedelta(seconds=int(value))


def _parse_http_date(value: str) -> datetime:
    """Parse an IMF-fixdate HTTP-date into an aware UTC datetime."""
    match = _IMF_FIXDATE_RE.match(value)
    if match is None:
        raise ValueError("Retry-After value is neither delay-seconds nor an HTTP-date")
    if match.group("weekday") not in _WEEKDAYS:
        raise ValueError("HTTP-date has an unknown weekday name")
    month = _MONTHS.get(match.group("month"))
    if month is None:
        raise ValueError("HTTP-date has an unknown month name")
    try:
        return datetime(
            int(match.group("year")),
            month,
            int(match.group("day")),
            int(match.group("hour")),
            int(match.group("minute")),
            int(match.group("second")),
            tzinfo=timezone.utc,
        )
    except ValueError:
        raise ValueError("HTTP-date has out-of-range date or time fields") from None


def parse_retry_after(value: str, now: datetime) -> timedelta:
    """Return how long to wait, as a non-negative delay from ``now``.

    ``value`` may be a ``delay-seconds`` integer, returned as that many seconds,
    or an IMF-fixdate HTTP-date, returned as the time remaining until that
    instant.  An HTTP-date at or before ``now`` gives ``timedelta(0)``.
    Surrounding spaces and tabs are ignored.

    ``now`` must be a timezone-aware datetime; it is converted to UTC before
    use, so the same instant always gives the same delay.

    Raises:
        TypeError: if ``value`` is not a string or ``now`` is not a datetime.
        ValueError: if ``now`` is naive, or ``value`` is empty, is neither a
            valid delay-seconds integer nor a valid IMF-fixdate HTTP-date.
    """
    if not isinstance(value, str):
        raise TypeError("value must be a str")
    clock = _require_utc_clock(now)

    text = value.strip(" \t")
    if not text:
        raise ValueError("Retry-After value is empty")

    if text[0] in "0123456789":
        return _parse_delta_seconds(text)

    retry_at = _parse_http_date(text)
    remaining = retry_at - clock
    return remaining if remaining > timedelta(0) else timedelta(0)
