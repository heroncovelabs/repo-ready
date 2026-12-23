"""Parse HTTP ``Retry-After`` headers relative to an explicit UTC clock."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

__all__ = ["RetryAfterError", "parse_retry_after", "retry_after_seconds"]

_DELTA_RE = re.compile(r"[0-9]+")
_DATE_RE = re.compile(
    r"(Mon|Tue|Wed|Thu|Fri|Sat|Sun), ([0-9]{2}) "
    r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) ([0-9]{4}) "
    r"([0-9]{2}):([0-9]{2}):([0-9]{2}) GMT"
)
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun",
           "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


class RetryAfterError(ValueError):
    """Raised when a Retry-After value or clock is invalid."""


def _check_now(now: datetime) -> datetime:
    if not isinstance(now, datetime):
        raise RetryAfterError("now must be a datetime")
    if now.tzinfo is None or now.utcoffset() != timedelta(0):
        raise RetryAfterError("now must be timezone-aware and in UTC")
    return now


def parse_retry_after(value: str, now: datetime) -> timedelta:
    """Return the non-negative wait as a timedelta.

    ``value`` is either delta-seconds (ASCII digits only) or an IMF-fixdate
    HTTP-date (``Sun, 06 Nov 1994 08:49:37 GMT``). Dates in the past yield
    a zero delay. ``now`` must be a timezone-aware UTC datetime.
    """
    now = _check_now(now)
    if not isinstance(value, str):
        raise RetryAfterError("Retry-After value must be a string")
    text = value.strip(" \t")
    if not text:
        raise RetryAfterError("empty Retry-After value")
    if _DELTA_RE.fullmatch(text):
        try:
            return timedelta(seconds=int(text))
        except OverflowError as exc:
            raise RetryAfterError(f"delta-seconds too large: {value!r}") from exc
    match = _DATE_RE.fullmatch(text)
    if match is None:
        raise RetryAfterError(f"invalid Retry-After value: {value!r}")
    dow, day, mon, year, hh, mm, ss = match.groups()
    try:
        target = datetime(int(year), _MONTHS.index(mon) + 1, int(day),
                          int(hh), int(mm), int(ss), tzinfo=timezone.utc)
    except ValueError as exc:
        raise RetryAfterError(f"invalid HTTP-date: {value!r}") from exc
    if _DAYS[target.weekday()] != dow:
        raise RetryAfterError(f"weekday does not match date: {value!r}")
    return max(target - now, timedelta(0))


def retry_after_seconds(value: str, now: datetime) -> int:
    """Like :func:`parse_retry_after` but returns whole seconds, rounded up."""
    delta = parse_retry_after(value, now)
    seconds, rest = divmod(delta, timedelta(seconds=1))
    return seconds + (1 if rest else 0)
