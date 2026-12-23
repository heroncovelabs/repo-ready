"""Parse HTTP ``Retry-After`` header values against an explicit UTC clock.

RFC 7231 section 7.1.3 allows two forms of the header:

* ``delay-seconds``: a non-negative decimal integer of ASCII digits, meaning
  "wait this many seconds from now".
* ``HTTP-date``: an absolute instant.  All three formats that recipients must
  accept are supported: IMF-fixdate (``Sun, 06 Nov 1994 08:49:37 GMT``), the
  obsolete RFC 850 form (``Sunday, 06-Nov-94 08:49:37 GMT``) and the asctime
  form (``Sun Nov  6 08:49:37 1994``).

Nothing reads the system clock: the caller passes ``now`` explicitly, and the
result depends only on the header value and that instant.  ``now`` must be a
timezone-aware datetime; it is converted to UTC.  Two-digit RFC 850 years are
expanded as RFC 7231 prescribes: the nearest year whose last two digits match
and that is not more than 50 years in the future of ``now``.

Parsing is strict: surrounding spaces and tabs are trimmed, but anything else
that does not match the grammar (signs, fractions, non-ASCII digits, unknown
day or month names, impossible dates) is rejected with ``ValueError``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

UTC = timezone.utc

_DELTA_SECONDS_RE = re.compile(r"[0-9]+", re.ASCII)
_IMF_FIXDATE_RE = re.compile(
    r"(?P<wday>[A-Za-z]{3}), (?P<day>[0-9]{2}) (?P<mon>[A-Za-z]{3}) "
    r"(?P<year>[0-9]{4}) (?P<hour>[0-9]{2}):(?P<minute>[0-9]{2}):"
    r"(?P<second>[0-9]{2}) GMT",
    re.ASCII,
)
_RFC850_RE = re.compile(
    r"(?P<wday>[A-Za-z]+), (?P<day>[0-9]{2})-(?P<mon>[A-Za-z]{3})-"
    r"(?P<year>[0-9]{2}) (?P<hour>[0-9]{2}):(?P<minute>[0-9]{2}):"
    r"(?P<second>[0-9]{2}) GMT",
    re.ASCII,
)
_ASCTIME_RE = re.compile(
    r"(?P<wday>[A-Za-z]{3}) (?P<mon>[A-Za-z]{3}) (?P<day> [0-9]|[0-9]{2}) "
    r"(?P<hour>[0-9]{2}):(?P<minute>[0-9]{2}):(?P<second>[0-9]{2}) "
    r"(?P<year>[0-9]{4})",
    re.ASCII,
)

_SHORT_DAYS = frozenset({"Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"})
_LONG_DAYS = frozenset(
    {"Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"}
)
_MONTHS: dict[str, int] = {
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
_MAX_TWO_DIGIT_YEAR_FUTURE = 50


@dataclass(frozen=True)
class RetryAfter:
    """The instant a client may retry, plus the wait measured from ``now``.

    ``retry_at`` is always timezone-aware UTC.  ``delay_seconds`` is the
    non-negative number of whole seconds from ``now`` until ``retry_at``
    (rounded up); a date in the past yields ``0``.
    """

    retry_at: datetime
    delay_seconds: int


def _require_clock(now: datetime) -> datetime:
    """Validate the explicit clock and return it expressed in UTC."""
    if not isinstance(now, datetime):
        raise TypeError("now must be a datetime")
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    return now.astimezone(UTC)


def _expand_two_digit_year(two_digits: int, now_year: int) -> int:
    """Map a two-digit RFC 850 year onto the nearest matching year, RFC 7231 style."""
    candidate = now_year - now_year % 100 + two_digits
    if candidate > now_year + _MAX_TWO_DIGIT_YEAR_FUTURE:
        candidate -= 100
    return candidate


def _utc(
    year: int, month: int, day: int, hour: int, minute: int, second: int
) -> datetime:
    """Build a UTC datetime, reporting impossible calendar values as ValueError."""
    try:
        return datetime(year, month, day, hour, minute, second, tzinfo=UTC)
    except ValueError as exc:
        raise ValueError(f"invalid HTTP-date: {exc}") from None


def _parse_http_date(text: str, now: datetime) -> datetime:
    """Parse any of the three RFC 7231 HTTP-date formats into a UTC datetime."""
    match = _IMF_FIXDATE_RE.fullmatch(text)
    if match is not None:
        if match["wday"] not in _SHORT_DAYS:
            raise ValueError("invalid HTTP-date: unknown day name")
        return _utc(
            int(match["year"]),
            _month_number(match["mon"]),
            int(match["day"]),
            int(match["hour"]),
            int(match["minute"]),
            int(match["second"]),
        )

    match = _RFC850_RE.fullmatch(text)
    if match is not None:
        if match["wday"] not in _LONG_DAYS:
            raise ValueError("invalid HTTP-date: unknown day name")
        return _utc(
            _expand_two_digit_year(int(match["year"]), now.year),
            _month_number(match["mon"]),
            int(match["day"]),
            int(match["hour"]),
            int(match["minute"]),
            int(match["second"]),
        )

    match = _ASCTIME_RE.fullmatch(text)
    if match is not None:
        if match["wday"] not in _SHORT_DAYS:
            raise ValueError("invalid HTTP-date: unknown day name")
        return _utc(
            int(match["year"]),
            _month_number(match["mon"]),
            int(match["day"]),
            int(match["hour"]),
            int(match["minute"]),
            int(match["second"]),
        )

    raise ValueError("malformed Retry-After value: not delay-seconds or HTTP-date")


def _month_number(name: str) -> int:
    """Return the month number for a three-letter English month name."""
    try:
        return _MONTHS[name]
    except KeyError:
        raise ValueError("invalid HTTP-date: unknown month name") from None


def parse_retry_after(value: str, now: datetime) -> RetryAfter:
    """Parse a ``Retry-After`` header value relative to the explicit clock ``now``.

    Args:
        value: the raw header value.  Leading and trailing spaces/tabs are
            ignored.  May be delta-seconds (``"120"``) or an HTTP-date.
        now: the current instant.  Must be timezone-aware; it is converted to
            UTC, and no system clock is consulted.

    Returns:
        A :class:`RetryAfter` whose ``retry_at`` is the UTC instant to retry
        at and whose ``delay_seconds`` is the wait from ``now`` (never
        negative; dates at or before ``now`` give ``0``).

    Raises:
        TypeError: if ``value`` is not a str or ``now`` is not a datetime.
        ValueError: if ``value`` is empty, malformed, names an unknown day or
            month, names an impossible date, or lies beyond the representable
            datetime range; or if ``now`` is naive.
    """
    if not isinstance(value, str):
        raise TypeError("value must be a str")
    clock = _require_clock(now)

    text = value.strip(" \t")
    if not text:
        raise ValueError("Retry-After value is empty")

    if _DELTA_SECONDS_RE.fullmatch(text):
        seconds = int(text)
        try:
            retry_at = clock + timedelta(seconds=seconds)
        except OverflowError:
            raise ValueError("Retry-After delay is out of range") from None
        return RetryAfter(retry_at=retry_at, delay_seconds=seconds)

    retry_at = _parse_http_date(text, clock)
    delay = math.ceil((retry_at - clock).total_seconds())
    return RetryAfter(retry_at=retry_at, delay_seconds=max(0, delay))
