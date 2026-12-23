"""Parse HTTP ``Retry-After`` header values into whole seconds to wait.

``parse_retry_after`` accepts both forms defined by RFC 7231 section 7.1.3:

* **delta-seconds** -- a non-negative decimal integer such as ``"120"``, which
  is returned unchanged.
* **HTTP-date** -- one of the three RFC 7231 date formats (IMF-fixdate,
  obsolete RFC 850 and asctime).  The date is compared against an explicit
  ``now`` clock, which must be a timezone-aware UTC ``datetime``; the clock is
  never read implicitly, so identical input always yields identical output.

Dates in the past yield ``0``.  Fractional remainders are rounded up so a
client never retries before the server's requested time.  Malformed input
raises :class:`RetryAfterError`, a ``ValueError`` subclass.  Only the standard
library is used.
"""

from __future__ import annotations

import math
import re
from datetime import datetime, timedelta, timezone

__all__ = ["RetryAfterError", "parse_retry_after"]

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
_SHORT_DAYS = r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)"
_LONG_DAYS = r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
_MONTH_NAMES = "|".join(_MONTHS)
_TIME = r"(?P<hour>[0-9]{2}):(?P<minute>[0-9]{2}):(?P<second>[0-9]{2})"
# RFC 7231 allows a recipient to treat a two-digit year that lies more than
# 50 years in the future as the most recent past year with the same digits.
_TWO_DIGIT_YEAR_WINDOW = 50

_DELTA_SECONDS_RE = re.compile(r"[0-9]+")
_IMF_FIXDATE_RE = re.compile(
    rf"{_SHORT_DAYS}, (?P<day>[0-9]{{2}}) (?P<month>{_MONTH_NAMES}) "
    rf"(?P<year>[0-9]{{4}}) {_TIME} GMT"
)
_RFC850_RE = re.compile(
    rf"{_LONG_DAYS}, (?P<day>[0-9]{{2}})-(?P<month>{_MONTH_NAMES})-"
    rf"(?P<year>[0-9]{{2}}) {_TIME} GMT"
)
_ASCTIME_RE = re.compile(
    rf"{_SHORT_DAYS} (?P<month>{_MONTH_NAMES}) (?P<day>[ 0-9][0-9]) "
    rf"{_TIME} (?P<year>[0-9]{{4}})"
)


class RetryAfterError(ValueError):
    """Raised when a Retry-After value or the clock is malformed."""


def parse_retry_after(value: str, now: datetime) -> int:
    """Return the number of whole seconds to wait for a Retry-After value.

    ``value`` is a delta-seconds integer or an HTTP-date; surrounding spaces
    and tabs are ignored.  ``now`` is the explicit UTC clock used to resolve
    HTTP-dates and must be timezone-aware with a zero UTC offset.

    Raises ``TypeError`` for non-string values or a non-datetime clock, and
    :class:`RetryAfterError` for an empty, malformed or out-of-range value, or
    a clock that is naive or not in UTC.
    """
    if not isinstance(value, str):
        raise TypeError(f"Retry-After value must be str, not {type(value).__name__}")
    if not isinstance(now, datetime):
        raise TypeError(f"now must be datetime, not {type(now).__name__}")
    if now.utcoffset() != timedelta(0):
        raise RetryAfterError("now must be a timezone-aware UTC datetime")

    text = value.strip(" \t")
    if not text:
        raise RetryAfterError("empty Retry-After value")
    if _DELTA_SECONDS_RE.fullmatch(text):
        return int(text)

    when = _parse_http_date(text, now)
    remaining = math.ceil((when - now).total_seconds())
    return max(0, remaining)


def _parse_http_date(text: str, now: datetime) -> datetime:
    match = _IMF_FIXDATE_RE.fullmatch(text)
    if match:
        return _build_date(
            int(match["year"]), match["month"], int(match["day"]), match
        )

    match = _RFC850_RE.fullmatch(text)
    if match:
        year = _expand_two_digit_year(int(match["year"]), now.year)
        return _build_date(year, match["month"], int(match["day"]), match)

    match = _ASCTIME_RE.fullmatch(text)
    if match:
        return _build_date(
            int(match["year"]), match["month"], int(match["day"]), match
        )

    raise RetryAfterError(f"invalid Retry-After value: {text!r}")


def _expand_two_digit_year(short_year: int, now_year: int) -> int:
    century = now_year - now_year % 100
    year = century + short_year
    if year > now_year + _TWO_DIGIT_YEAR_WINDOW:
        year -= 100
    return year


def _build_date(year: int, month: str, day: int, match: re.Match[str]) -> datetime:
    try:
        return datetime(
            year,
            _MONTHS[month],
            day,
            int(match["hour"]),
            int(match["minute"]),
            int(match["second"]),
            tzinfo=timezone.utc,
        )
    except ValueError as exc:
        raise RetryAfterError(f"invalid HTTP-date: {exc}") from exc
