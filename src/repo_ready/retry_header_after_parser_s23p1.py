"""Parse HTTP ``Retry-After`` header values against an explicit UTC clock.

:func:`parse_retry_after` accepts both forms of RFC 7231 section 7.1.3:

* delta-seconds, one or more ASCII digits;
* HTTP-date (section 7.1.1.1) as IMF-fixdate, obsolete RFC 850 date or
  ANSI C ``asctime()`` date.

The caller supplies the current time, so the result never depends on the
system clock or locale.  Error messages never include the header value.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

DELTA_SECONDS = "delta-seconds"
HTTP_DATE = "http-date"

_OPTIONAL_WHITESPACE = " \t"
_MONTHS = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)
_DAY_NAMES = (
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
)

_SHORT_DAY = "(?P<weekday>" + "|".join(name[:3] for name in _DAY_NAMES) + ")"
_LONG_DAY = "(?P<weekday>" + "|".join(_DAY_NAMES) + ")"
_MONTH = "(?P<month>" + "|".join(_MONTHS) + ")"
_TIME = r"(?P<hour>[0-9]{2}):(?P<minute>[0-9]{2}):(?P<second>[0-9]{2})"

_DELTA_RE = re.compile(r"[0-9]+")
_DATE_RES = (
    # IMF-fixdate: Sun, 06 Nov 1994 08:49:37 GMT
    re.compile(
        rf"{_SHORT_DAY}, (?P<day>[0-9]{{2}}) {_MONTH} "
        rf"(?P<year>[0-9]{{4}}) {_TIME} GMT"
    ),
    # RFC 850: Sunday, 06-Nov-94 08:49:37 GMT
    re.compile(
        rf"{_LONG_DAY}, (?P<day>[0-9]{{2}})-{_MONTH}-"
        rf"(?P<year>[0-9]{{2}}) {_TIME} GMT"
    ),
    # asctime: Sun Nov  6 08:49:37 1994
    re.compile(
        rf"{_SHORT_DAY} {_MONTH} (?P<day>[0-9]{{2}}| [0-9]) "
        rf"{_TIME} (?P<year>[0-9]{{4}})"
    ),
)


@dataclass(frozen=True)
class RetryAfter:
    """A parsed ``Retry-After`` value.

    ``kind`` is :data:`DELTA_SECONDS` or :data:`HTTP_DATE`.  ``delay_seconds``
    is the non-negative number of whole seconds to wait from the supplied
    clock.  ``retry_at`` is the UTC instant named by the header; for an
    HTTP-date in the past it is earlier than the clock.
    """

    kind: str
    delay_seconds: int
    retry_at: datetime


def parse_retry_after(value: str, now: datetime) -> RetryAfter:
    """Parse a ``Retry-After`` header value relative to ``now``.

    Spaces and tabs around the value are ignored.  HTTP-dates are case
    sensitive and their day name must agree with the date.  A two-digit
    RFC 850 year that would be more than 50 years after ``now`` is read as
    the most recent past year with the same last two digits.  A leap second
    (``:60``) means the first instant of the following minute.

    The delay for an HTTP-date is rounded up to a whole second, so a caller
    never retries early, and is zero when the date is not in the future.

    Args:
        value: The header field value, without the ``Retry-After:`` name.
        now: The current time as a timezone-aware datetime with zero UTC
            offset.

    Raises:
        TypeError: if ``value`` is not a string or ``now`` is not a datetime.
        ValueError: if ``now`` is not UTC, ``value`` is neither delta-seconds
            nor a valid HTTP-date, or the retry time is out of the range
            supported by :class:`~datetime.datetime`.
    """
    if not isinstance(value, str):
        raise TypeError("value must be a str")
    if not isinstance(now, datetime):
        raise TypeError("now must be a datetime")
    if now.utcoffset() != timedelta(0):
        raise ValueError("now must be a timezone-aware UTC datetime")
    clock = now.astimezone(timezone.utc)

    text = value.strip(_OPTIONAL_WHITESPACE)
    if _DELTA_RE.fullmatch(text):
        return _from_delta(text, clock)

    for pattern in _DATE_RES:
        match = pattern.fullmatch(text)
        if match is not None:
            retry_at = _from_date(match, clock)
            # Floor division of the negated difference rounds the delay up.
            delay = -((clock - retry_at) // timedelta(seconds=1))
            return RetryAfter(HTTP_DATE, max(delay, 0), retry_at)

    raise ValueError("Retry-After is neither delta-seconds nor an HTTP-date")


def _from_delta(digits: str, now: datetime) -> RetryAfter:
    """Build the result for a delta-seconds value made of ASCII digits."""
    significant = digits.lstrip("0") or "0"
    try:
        # int() rejects extremely long strings with its own ValueError.
        seconds = int(significant)
        retry_at = now + timedelta(seconds=seconds)
    except (OverflowError, ValueError):
        raise ValueError("Retry-After delay is out of range") from None
    return RetryAfter(DELTA_SECONDS, seconds, retry_at)


def _from_date(match: re.Match[str], now: datetime) -> datetime:
    """Convert a matched HTTP-date into a UTC datetime."""
    month = _MONTHS.index(match["month"]) + 1
    day = int(match["day"])
    hour = int(match["hour"])
    minute = int(match["minute"])
    second = int(match["second"])
    year = int(match["year"])
    if len(match["year"]) == 2:
        year = _expand_year(year, (month, day, hour, minute, second), now)

    leap = 1 if second == 60 else 0
    try:
        written = datetime(
            year, month, day, hour, minute, second - leap, tzinfo=timezone.utc
        )
        retry_at = written + timedelta(seconds=leap)
    except (OverflowError, ValueError):
        raise ValueError("Retry-After HTTP-date is out of range") from None

    if _DAY_NAMES[written.weekday()][:3] != match["weekday"][:3]:
        raise ValueError("Retry-After day name does not match the date")
    return retry_at


def _expand_year(
    short_year: int, rest: tuple[int, int, int, int, int], now: datetime
) -> int:
    """Return the latest matching year not more than 50 years after ``now``.

    ``rest`` is ``(month, day, hour, minute, second)``.  Tuples are compared
    so that dates which do not exist in some century need not be built.
    """
    limit = (
        now.year + 50,
        now.month,
        now.day,
        now.hour,
        now.minute,
        now.second,
    )
    year = (now.year // 100 + 1) * 100 + short_year
    while (year, *rest) > limit:
        year -= 100
    return year
