"""Step forward or backward by business days over ISO ``YYYY-MM-DD`` dates.

Saturdays, Sundays and an explicit set of holiday dates are skipped. A step
count of zero returns the start date unchanged, even when it falls on a
non-business day; any other count moves one business day at a time, so the
start date itself is never counted.
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import FrozenSet, Iterable

_ISO_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_SATURDAY = 5
_ONE_DAY = timedelta(days=1)


def parse_iso_date(value: str) -> date:
    """Parse a strict ``YYYY-MM-DD`` string into a :class:`datetime.date`."""
    if not isinstance(value, str):
        raise ValueError(f"date must be a string, got {type(value).__name__}")
    if not _ISO_DATE_RE.fullmatch(value):
        raise ValueError(f"date must use YYYY-MM-DD format: {value!r}")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"invalid calendar date: {value!r}") from exc


def parse_holidays(holidays: Iterable[str]) -> FrozenSet[date]:
    """Parse an iterable of ISO date strings into a set of holiday dates."""
    if isinstance(holidays, (str, bytes)):
        raise ValueError("holidays must be an iterable of date strings, not a single string")
    try:
        items = list(holidays)
    except TypeError as exc:
        raise ValueError("holidays must be an iterable of date strings") from exc
    return frozenset(parse_iso_date(item) for item in items)


def _is_business_day(day: date, holidays: FrozenSet[date]) -> bool:
    return day.weekday() < _SATURDAY and day not in holidays


def is_business_day(day: str, holidays: Iterable[str] = ()) -> bool:
    """Return True if ``day`` is a weekday that is not one of ``holidays``."""
    return _is_business_day(parse_iso_date(day), parse_holidays(holidays))


def add_business_days(start: str, days: int, holidays: Iterable[str] = ()) -> str:
    """Return the ISO date ``days`` business days after ``start``.

    Negative ``days`` steps backward. Raises ValueError for malformed input
    or when the result would fall outside the supported date range.
    """
    if isinstance(days, bool) or not isinstance(days, int):
        raise ValueError(f"days must be an integer, got {type(days).__name__}")
    current = parse_iso_date(start)
    holiday_dates = parse_holidays(holidays)
    step = _ONE_DAY if days > 0 else -_ONE_DAY
    remaining = abs(days)
    while remaining:
        try:
            current += step
        except OverflowError as exc:
            raise ValueError("result is outside the supported date range") from exc
        if _is_business_day(current, holiday_dates):
            remaining -= 1
    return current.isoformat()


def subtract_business_days(start: str, days: int, holidays: Iterable[str] = ()) -> str:
    """Return the ISO date ``days`` business days before ``start``."""
    if isinstance(days, bool) or not isinstance(days, int):
        raise ValueError(f"days must be an integer, got {type(days).__name__}")
    return add_business_days(start, -days, holidays)
