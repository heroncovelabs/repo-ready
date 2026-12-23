"""Parse HTTP ``Retry-After`` header values relative to an explicit UTC clock.

RFC 7231 section 7.1.3 allows two forms::

    Retry-After = HTTP-date / delay-seconds

``delay-seconds`` is ``1*DIGIT``. ``HTTP-date`` (section 7.1.1.1) has a
preferred form (IMF-fixdate) and two obsolete forms (RFC 850 and ANSI C
``asctime``) that recipients must still accept. Parsing never consults the
system clock or locale, so results depend only on the inputs.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Literal

__all__ = [
    "RetryAfter",
    "RetryAfterError",
    "parse_http_date",
    "parse_retry_after",
    "retry_after_seconds",
]

_DAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_LONG_DAY_NAMES = (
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
_DELAY_SECONDS = re.compile(r"\d+", re.ASCII)


class RetryAfterError(ValueError):
    """Raised when a Retry-After value or the reference clock is invalid."""


@dataclass(frozen=True)
class RetryAfter:
    """A parsed Retry-After value resolved against a reference clock.

    ``delay_seconds`` is never negative: dates in the past resolve to ``0``.
    """

    kind: Literal["delay", "date"]
    delay_seconds: int
    retry_at: datetime


def _require_utc(now: datetime) -> datetime:
    if not isinstance(now, datetime):
        raise RetryAfterError(f"now must be a datetime, got {type(now).__name__}")
    offset = now.utcoffset()
    if offset is None:
        raise RetryAfterError("now must be timezone-aware (UTC)")
    if offset != timedelta(0):
        raise RetryAfterError(f"now must be in UTC, got offset {offset}")
    return now.astimezone(timezone.utc)


def _resolve_two_digit_year(year: int, now: datetime) -> int:
    # RFC 7231: a two-digit year that appears more than 50 years in the
    # future is interpreted as the most recent past year with those digits.
    candidate = now.year - now.year % 100 + year
    if candidate > now.year + 50:
        candidate -= 100
    return candidate


def parse_http_date(value: str, now: datetime) -> datetime:
    """Parse an RFC 7231 HTTP-date into an aware UTC datetime.

    ``now`` is only used to resolve two-digit RFC 850 years. Day and month
    names are case-sensitive and the weekday must match the calendar date.
    """
    if not isinstance(value, str):
        raise RetryAfterError(f"HTTP-date must be a str, got {type(value).__name__}")
    now = _require_utc(now)

    match = _IMF_FIXDATE.fullmatch(value)
    day_names: tuple[str, ...] = _DAY_NAMES
    if match is None:
        match = _RFC850_DATE.fullmatch(value)
        day_names = _LONG_DAY_NAMES
    if match is None:
        match = _ASCTIME_DATE.fullmatch(value)
        day_names = _DAY_NAMES
    if match is None:
        raise RetryAfterError(f"not a valid HTTP-date: {value!r}")

    wday = match.group("wday")
    month_name = match.group("month")
    if wday not in day_names:
        raise RetryAfterError(f"invalid day name {wday!r} in HTTP-date {value!r}")
    if month_name not in _MONTHS:
        raise RetryAfterError(f"invalid month {month_name!r} in HTTP-date {value!r}")

    raw_year = match.group("year")
    year = int(raw_year)
    if len(raw_year) == 2:
        year = _resolve_two_digit_year(year, now)

    try:
        parsed = datetime(
            year,
            _MONTHS.index(month_name) + 1,
            int(match.group("day")),
            int(match.group("hour")),
            int(match.group("minute")),
            int(match.group("second")),
            tzinfo=timezone.utc,
        )
    except ValueError as exc:
        raise RetryAfterError(f"invalid calendar value in HTTP-date {value!r}: {exc}") from exc

    if day_names[parsed.weekday()] != wday:
        raise RetryAfterError(
            f"day name {wday!r} does not match date in HTTP-date {value!r}"
        )
    return parsed


def parse_retry_after(value: str, now: datetime) -> RetryAfter:
    """Parse a Retry-After header value relative to the UTC clock ``now``.

    Surrounding optional whitespace (spaces and tabs) is ignored. Delays are
    returned unchanged; HTTP-dates are converted to a delay rounded up to the
    next whole second and clamped at zero for dates already in the past.
    """
    if not isinstance(value, str):
        raise RetryAfterError(f"Retry-After must be a str, got {type(value).__name__}")
    now = _require_utc(now)
    text = value.strip(" \t")
    if not text:
        raise RetryAfterError("Retry-After value is empty")

    if _DELAY_SECONDS.fullmatch(text):
        delay = int(text)
        try:
            retry_at = now + timedelta(seconds=delay)
        except OverflowError as exc:
            raise RetryAfterError(f"Retry-After delay is too large: {text}") from exc
        return RetryAfter(kind="delay", delay_seconds=delay, retry_at=retry_at)

    if text[0].isdigit() or text[0] in "+-":
        raise RetryAfterError(f"Retry-After delay must be non-negative digits: {value!r}")

    retry_at = parse_http_date(text, now)
    remaining = (retry_at - now).total_seconds()
    delay = max(0, math.ceil(remaining))
    return RetryAfter(kind="date", delay_seconds=delay, retry_at=retry_at)


def retry_after_seconds(value: str, now: datetime) -> int:
    """Return the non-negative number of seconds to wait for ``value``."""
    return parse_retry_after(value, now).delay_seconds
