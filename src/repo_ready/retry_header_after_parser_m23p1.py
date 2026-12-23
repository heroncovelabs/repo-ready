"""Parse HTTP ``Retry-After`` header values relative to an explicit UTC clock.

RFC 7231 section 7.1.3 defines ``Retry-After`` as either a non-negative
integer number of seconds (``delta-seconds``) or an ``HTTP-date``. Section
7.1.1.1 requires recipients to accept all three HTTP-date formats:

* IMF-fixdate: ``Sun, 06 Nov 1994 08:49:37 GMT``
* obsolete RFC 850: ``Sunday, 06-Nov-94 08:49:37 GMT``
* ANSI C asctime(): ``Sun Nov  6 08:49:37 1994``

Parsing never consults the system clock or locale: the caller supplies
``now`` as a timezone-aware UTC datetime, so results are fully deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "RetryAfter",
    "RetryAfterError",
    "parse_http_date",
    "parse_retry_after",
]

_SHORT_DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_LONG_DAYS = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)
_MONTHS = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)

# re.ASCII keeps \d from matching non-ASCII digits such as "١٢".
_TIME = r"(?P<hour>\d{2}):(?P<minute>\d{2}):(?P<second>\d{2})"
_IMF_FIXDATE = re.compile(
    r"(?P<wday>[A-Za-z]{3}), (?P<day>\d{2}) (?P<month>[A-Za-z]{3}) "
    r"(?P<year>\d{4}) " + _TIME + r" GMT",
    re.ASCII,
)
_RFC850_DATE = re.compile(
    r"(?P<wday>[A-Za-z]{6,9}), (?P<day>\d{2})-(?P<month>[A-Za-z]{3})-"
    r"(?P<year>\d{2}) " + _TIME + r" GMT",
    re.ASCII,
)
_ASCTIME_DATE = re.compile(
    r"(?P<wday>[A-Za-z]{3}) (?P<month>[A-Za-z]{3}) (?P<day>[ \d]\d) "
    + _TIME
    + r" (?P<year>\d{4})",
    re.ASCII,
)
_DELTA_SECONDS = re.compile(r"\d+", re.ASCII)


class RetryAfterError(ValueError):
    """Raised when a ``Retry-After`` value or clock is invalid."""


@dataclass(frozen=True)
class RetryAfter:
    """Resolved ``Retry-After`` value.

    ``delay_seconds`` is never negative: dates in the past resolve to ``0``
    and ``retry_at`` is then clamped to ``now``.
    """

    delay_seconds: int
    retry_at: datetime
    is_http_date: bool


def _require_utc(now: datetime) -> datetime:
    if not isinstance(now, datetime):
        raise TypeError(f"now must be a datetime, got {type(now).__name__}")
    offset = now.utcoffset()
    if offset is None:
        raise RetryAfterError("now must be timezone-aware (UTC)")
    if offset != timedelta(0):
        raise RetryAfterError("now must be in UTC")
    return now.astimezone(timezone.utc)


def _resolve_two_digit_year(year: int, now: datetime) -> int:
    # RFC 7231 7.1.1.1: a two-digit year more than 50 years in the future is
    # the most recent past year with the same last two digits.
    candidate = now.year - now.year % 100 + year
    if candidate > now.year + 50:
        candidate -= 100
    return candidate


def _build_date(match: re.Match[str], year: int, valid_days: tuple[str, ...]) -> datetime:
    month_name = match["month"]
    if month_name not in _MONTHS:
        raise RetryAfterError(f"unknown month name: {month_name!r}")
    hour, minute, second = int(match["hour"]), int(match["minute"]), int(match["second"])
    # The HTTP-date grammar permits second == 60 for leap seconds.
    leap = second == 60
    if leap:
        second = 59
    try:
        value = datetime(
            year,
            _MONTHS.index(month_name) + 1,
            int(match["day"]),
            hour,
            minute,
            second,
            tzinfo=timezone.utc,
        )
    except ValueError as exc:
        raise RetryAfterError(f"invalid calendar date or time: {exc}") from None
    weekday = match["wday"]
    if weekday not in valid_days:
        raise RetryAfterError(f"unknown day name: {weekday!r}")
    if valid_days.index(weekday) != value.weekday():
        raise RetryAfterError(
            f"day name {weekday!r} does not match date {value.date().isoformat()}"
        )
    return value + timedelta(seconds=1) if leap else value


def parse_http_date(value: str, now: datetime) -> datetime:
    """Parse an RFC 7231 HTTP-date into an aware UTC datetime.

    ``now`` is only used to resolve two-digit RFC 850 years.
    """
    if not isinstance(value, str):
        raise TypeError(f"value must be a str, got {type(value).__name__}")
    now = _require_utc(now)
    text = value.strip()
    match = _IMF_FIXDATE.fullmatch(text)
    if match:
        return _build_date(match, int(match["year"]), _SHORT_DAYS)
    match = _RFC850_DATE.fullmatch(text)
    if match:
        year = _resolve_two_digit_year(int(match["year"]), now)
        return _build_date(match, year, _LONG_DAYS)
    match = _ASCTIME_DATE.fullmatch(text)
    if match:
        return _build_date(match, int(match["year"]), _SHORT_DAYS)
    raise RetryAfterError(f"not a valid HTTP-date: {value!r}")


def parse_retry_after(value: str, now: datetime) -> RetryAfter:
    """Parse a ``Retry-After`` header value relative to ``now`` (UTC).

    Surrounding whitespace is ignored. Raises :class:`TypeError` for non-str
    values or a non-datetime clock, and :class:`RetryAfterError` for empty,
    malformed, or out-of-range values and for naive or non-UTC clocks.
    """
    if not isinstance(value, str):
        raise TypeError(f"value must be a str, got {type(value).__name__}")
    now = _require_utc(now)
    text = value.strip()
    if not text:
        raise RetryAfterError("Retry-After value is empty")

    if _DELTA_SECONDS.fullmatch(text):
        delay = int(text)
        try:
            retry_at = now + timedelta(seconds=delay)
        except OverflowError:
            raise RetryAfterError(f"delta-seconds out of range: {text}") from None
        return RetryAfter(delay_seconds=delay, retry_at=retry_at, is_http_date=False)

    if text[0] in "+-" and _DELTA_SECONDS.fullmatch(text[1:]):
        raise RetryAfterError(f"delta-seconds must be an unsigned integer: {value!r}")

    target = parse_http_date(text, now)
    if target <= now:
        return RetryAfter(delay_seconds=0, retry_at=now, is_http_date=True)
    remaining = target - now
    # Round partial seconds up so callers never retry too early.
    delay = remaining.days * 86400 + remaining.seconds + (1 if remaining.microseconds else 0)
    return RetryAfter(delay_seconds=delay, retry_at=target, is_http_date=True)
