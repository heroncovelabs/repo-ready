"""Deterministic parsing of HTTP ``Retry-After`` header values.

RFC 7231 section 7.1.3 allows two forms::

    Retry-After = HTTP-date / delay-seconds

``delay-seconds`` is one or more ASCII digits.  ``HTTP-date`` (section 7.1.1.1)
is normally an IMF-fixdate, but recipients must also accept the obsolete
RFC 850 and ANSI C ``asctime()`` formats; all three are supported here.

Parsing never consults the system clock or locale: callers pass the current
instant explicitly as a timezone-aware UTC :class:`~datetime.datetime`.  Dates
in the past yield a delay of zero, and fractional delays round up so a client
never retries before the server-requested instant.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Literal

RetryAfterKind = Literal["delay-seconds", "http-date"]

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
_MONTH_NAMES = (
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

_DAY = "|".join(_DAY_NAMES)
_LONG_DAY = "|".join(_LONG_DAY_NAMES)
_MONTH = "|".join(_MONTH_NAMES)
_TIME = r"(?P<hour>[0-9]{2}):(?P<minute>[0-9]{2}):(?P<second>[0-9]{2})"

_DELAY_SECONDS_RE = re.compile(r"[0-9]+")
_IMF_FIXDATE_RE = re.compile(
    rf"(?P<weekday>{_DAY}), (?P<day>[0-9]{{2}}) (?P<month>{_MONTH}) "
    rf"(?P<year>[0-9]{{4}}) {_TIME} GMT"
)
_RFC850_DATE_RE = re.compile(
    rf"(?P<weekday>{_LONG_DAY}), (?P<day>[0-9]{{2}})-(?P<month>{_MONTH})-"
    rf"(?P<year>[0-9]{{2}}) {_TIME} GMT"
)
_ASCTIME_DATE_RE = re.compile(
    rf"(?P<weekday>{_DAY}) (?P<month>{_MONTH}) (?P<day>[0-9]{{2}}| [0-9]) "
    rf"{_TIME} (?P<year>[0-9]{{4}})"
)
_OWS = " \t"


class RetryAfterError(ValueError):
    """Raised when a ``Retry-After`` value or clock is invalid."""


@dataclass(frozen=True)
class RetryAfter:
    """A parsed ``Retry-After`` value resolved against an explicit clock.

    ``retry_at`` is the absolute UTC instant named by the header (for
    ``delay-seconds`` it is ``now + delay``).  ``delay_seconds`` is the
    non-negative whole number of seconds to wait from ``now``.
    """

    kind: RetryAfterKind
    delay_seconds: int
    retry_at: datetime


def parse_retry_after(value: str, now: datetime) -> RetryAfter:
    """Parse a ``Retry-After`` header ``value`` relative to ``now``.

    ``now`` must be a timezone-aware datetime with a zero UTC offset.
    Surrounding optional whitespace (spaces and tabs) is ignored; everything
    else, including month and weekday names, is matched case-sensitively as
    RFC 7231 requires.

    Raises :class:`TypeError` for non-``str``/non-``datetime`` arguments and
    :class:`RetryAfterError` for malformed values, impossible dates, weekday
    mismatches, non-UTC clocks, or delays beyond the supported date range.
    """
    if not isinstance(value, str):
        raise TypeError(f"Retry-After value must be str, got {type(value).__name__}")
    now = _require_utc(now)

    text = value.strip(_OWS)
    if not text:
        raise RetryAfterError("Retry-After value is empty")

    if _DELAY_SECONDS_RE.fullmatch(text):
        delay = int(text)
        try:
            retry_at = now + timedelta(seconds=delay)
        except OverflowError:
            raise RetryAfterError(f"Retry-After delay is out of range: {text}") from None
        return RetryAfter(kind="delay-seconds", delay_seconds=delay, retry_at=retry_at)

    retry_at = parse_http_date(text, now=now)
    remaining = (retry_at - now).total_seconds()
    delay = max(0, math.ceil(remaining))
    return RetryAfter(kind="http-date", delay_seconds=delay, retry_at=retry_at)


def parse_http_date(value: str, now: datetime) -> datetime:
    """Parse an RFC 7231 ``HTTP-date`` into an aware UTC datetime.

    ``now`` is only consulted to resolve the two-digit year of the obsolete
    RFC 850 format: a year that would be more than 50 years after ``now`` is
    taken to be in the previous century (RFC 7231 section 7.1.1.1).
    """
    if not isinstance(value, str):
        raise TypeError(f"HTTP-date must be str, got {type(value).__name__}")
    now = _require_utc(now)

    match = _IMF_FIXDATE_RE.fullmatch(value)
    if match is not None:
        return _build_date(match, int(match["year"]), _DAY_NAMES, value)

    match = _RFC850_DATE_RE.fullmatch(value)
    if match is not None:
        year = _resolve_two_digit_year(int(match["year"]), now)
        return _build_date(match, year, _LONG_DAY_NAMES, value)

    match = _ASCTIME_DATE_RE.fullmatch(value)
    if match is not None:
        return _build_date(match, int(match["year"]), _DAY_NAMES, value)

    raise RetryAfterError(f"Retry-After value is neither delay-seconds nor HTTP-date: {value!r}")


def _require_utc(now: datetime) -> datetime:
    if not isinstance(now, datetime):
        raise TypeError(f"now must be datetime, got {type(now).__name__}")
    offset = now.utcoffset()
    if offset is None:
        raise RetryAfterError("now must be timezone-aware (UTC)")
    if offset != timedelta(0):
        raise RetryAfterError(f"now must be in UTC, got offset {offset}")
    return now.astimezone(timezone.utc)


def _resolve_two_digit_year(two_digit_year: int, now: datetime) -> int:
    year = now.year - now.year % 100 + two_digit_year
    if year > now.year + 50:
        year -= 100
    return year


def _build_date(
    match: re.Match[str], year: int, day_names: tuple[str, ...], value: str
) -> datetime:
    try:
        parsed = datetime(
            year,
            _MONTH_NAMES.index(match["month"]) + 1,
            int(match["day"]),
            int(match["hour"]),
            int(match["minute"]),
            int(match["second"]),
            tzinfo=timezone.utc,
        )
    except ValueError:
        raise RetryAfterError(f"HTTP-date is not a valid calendar date: {value!r}") from None
    if day_names[parsed.weekday()] != match["weekday"]:
        raise RetryAfterError(f"HTTP-date weekday does not match its date: {value!r}")
    return parsed
