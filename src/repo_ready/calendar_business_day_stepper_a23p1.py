"""Deterministic business-day arithmetic over ISO-8601 calendar dates.

A business day is any day that is neither a Saturday/Sunday nor a member of
the explicit ``holidays`` collection supplied by the caller.  No locale or
system calendar is consulted, so results depend only on the inputs.

Dates are passed as ``YYYY-MM-DD`` strings and returned in the same format.
Stepping starts from the day *after* ``start`` (or the day before, when
stepping backwards) and counts only business days; ``start`` itself is never
counted, even when it is a business day.  A step count of ``0`` returns
``start`` unchanged, whether or not it is a business day.
"""

from __future__ import annotations

import datetime as _dt
import re
from collections.abc import Iterable

__all__ = [
    "BusinessDayError",
    "add_business_days",
    "is_business_day",
    "normalize_holidays",
    "parse_iso_date",
    "step_business_days",
    "subtract_business_days",
]

_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_WEEKEND_WEEKDAYS = frozenset({5, 6})  # Saturday, Sunday


class BusinessDayError(ValueError):
    """Raised for malformed dates, holidays or step counts."""


def parse_iso_date(value: str) -> _dt.date:
    """Parse a strict ``YYYY-MM-DD`` string into a :class:`datetime.date`.

    Raises :class:`BusinessDayError` for non-strings, wrong shapes and
    impossible calendar dates such as ``2026-02-30``.
    """
    if not isinstance(value, str):
        raise BusinessDayError(f"date must be a string, got {type(value).__name__}")
    if _ISO_DATE_RE.fullmatch(value) is None:
        raise BusinessDayError(f"date must be in YYYY-MM-DD form: {value!r}")
    try:
        return _dt.date.fromisoformat(value)
    except ValueError as exc:
        raise BusinessDayError(f"invalid calendar date: {value!r}") from exc


def normalize_holidays(holidays: Iterable[str] | None) -> frozenset[_dt.date]:
    """Convert an iterable of ISO date strings into a frozen set of dates.

    ``None`` means no holidays.  Duplicates are collapsed.  A bare string is
    rejected, since iterating it would silently treat each character as input.
    """
    if holidays is None:
        return frozenset()
    if isinstance(holidays, str):
        raise BusinessDayError("holidays must be an iterable of dates, not a string")
    return frozenset(parse_iso_date(item) for item in holidays)


def is_business_day(day: str, holidays: Iterable[str] | None = None) -> bool:
    """Return ``True`` when ``day`` is a weekday that is not a holiday."""
    parsed = parse_iso_date(day)
    return _is_business(parsed, normalize_holidays(holidays))


def step_business_days(
    start: str,
    days: int,
    holidays: Iterable[str] | None = None,
) -> str:
    """Move ``days`` business days from ``start`` and return the ISO date.

    Positive ``days`` move forward, negative ``days`` move backward, and ``0``
    returns ``start`` unchanged.  Weekends and ``holidays`` are skipped.
    """
    if isinstance(days, bool) or not isinstance(days, int):
        raise BusinessDayError(f"days must be an integer, got {type(days).__name__}")

    current = parse_iso_date(start)
    holiday_set = normalize_holidays(holidays)
    if days == 0:
        return current.isoformat()

    step = _dt.timedelta(days=1 if days > 0 else -1)
    remaining = abs(days)
    while remaining:
        current += step
        if _is_business(current, holiday_set):
            remaining -= 1
    return current.isoformat()


def add_business_days(
    start: str,
    days: int,
    holidays: Iterable[str] | None = None,
) -> str:
    """Add ``days`` business days to ``start``; ``days`` must be >= 0."""
    _require_non_negative(days)
    return step_business_days(start, days, holidays)


def subtract_business_days(
    start: str,
    days: int,
    holidays: Iterable[str] | None = None,
) -> str:
    """Subtract ``days`` business days from ``start``; ``days`` must be >= 0."""
    _require_non_negative(days)
    return step_business_days(start, -days, holidays)


def _is_business(day: _dt.date, holidays: frozenset[_dt.date]) -> bool:
    return day.weekday() not in _WEEKEND_WEEKDAYS and day not in holidays


def _require_non_negative(days: int) -> None:
    if isinstance(days, bool) or not isinstance(days, int):
        raise BusinessDayError(f"days must be an integer, got {type(days).__name__}")
    if days < 0:
        raise BusinessDayError(f"days must be non-negative, got {days}")
