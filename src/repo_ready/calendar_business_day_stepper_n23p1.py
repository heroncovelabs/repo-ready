"""Add or subtract business days from ISO dates.

Pure standard library.  Weekends (Saturday, Sunday) and an explicit set of
holiday ISO dates are skipped.  Invalid input raises :class:`ValueError`
(or :class:`TypeError` for wrong types).
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date, timedelta

__all__ = ["is_business_day", "parse_iso_date", "parse_holidays", "step_business_days"]


def parse_iso_date(value: str) -> date:
    """Parse a strict ``YYYY-MM-DD`` string."""
    if not isinstance(value, str):
        raise TypeError("date must be a string")
    if len(value) != 10 or value[4] != "-" or value[7] != "-":
        raise ValueError(f"invalid ISO date: {value!r}")
    if not (value[:4] + value[5:7] + value[8:]).isascii() or not (
        value[:4] + value[5:7] + value[8:]
    ).isdigit():
        raise ValueError(f"invalid ISO date: {value!r}")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"invalid ISO date: {value!r}") from exc


def parse_holidays(holidays: Iterable[str] | None) -> frozenset[date]:
    """Parse an iterable of ISO date strings into a frozenset of dates."""
    if holidays is None:
        return frozenset()
    if isinstance(holidays, (str, bytes)):
        raise TypeError("holidays must be an iterable of ISO date strings")
    return frozenset(parse_iso_date(h) for h in holidays)


def is_business_day(value: str, holidays: Iterable[str] | None = None) -> bool:
    """Return True if the date is neither a weekend nor a holiday."""
    day = parse_iso_date(value)
    return _is_business(day, parse_holidays(holidays))


def _is_business(day: date, holidays: frozenset[date]) -> bool:
    return day.weekday() < 5 and day not in holidays


def step_business_days(
    start: str, days: int, holidays: Iterable[str] | None = None
) -> str:
    """Move ``start`` by ``days`` business days (negative subtracts).

    The start date need not be a business day; zero returns it unchanged.
    """
    if isinstance(days, bool) or not isinstance(days, int):
        raise TypeError("days must be an int")
    current = parse_iso_date(start)
    skip = parse_holidays(holidays)
    direction = 1 if days > 0 else -1
    remaining = abs(days)
    try:
        while remaining:
            current += timedelta(days=direction)
            if _is_business(current, skip):
                remaining -= 1
    except OverflowError as exc:
        raise ValueError("resulting date is out of range") from exc
    return current.isoformat()
