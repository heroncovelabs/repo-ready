"""Add or subtract business days from ISO dates.

Business days exclude Saturdays, Sundays and an explicit set of holiday
dates. Pure standard library. Dates are strict ``YYYY-MM-DD`` strings.
Invalid input raises ``ValueError`` (bad dates/holidays) or ``TypeError``
(wrong types).
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Iterable

__all__ = ["is_business_day", "parse_iso_date", "step_business_days"]

_ISO_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")


def parse_iso_date(value: object) -> date:
    """Parse a strict ``YYYY-MM-DD`` string into a ``date``."""
    if not isinstance(value, str):
        raise TypeError("date must be a string in YYYY-MM-DD format")
    if _ISO_RE.match(value) is None:
        raise ValueError(f"invalid ISO date: {value!r}")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"invalid ISO date: {value!r}") from exc


def _parse_holidays(holidays: Iterable[str] | None) -> frozenset[date]:
    if holidays is None:
        return frozenset()
    if isinstance(holidays, (str, bytes)):
        raise TypeError("holidays must be an iterable of ISO date strings")
    return frozenset(parse_iso_date(item) for item in holidays)


def is_business_day(value: str, holidays: Iterable[str] | None = None) -> bool:
    """Return True if ``value`` is a weekday and not a listed holiday."""
    day = parse_iso_date(value)
    return day.weekday() < 5 and day not in _parse_holidays(holidays)


def step_business_days(
    start: str, days: int, holidays: Iterable[str] | None = None
) -> str:
    """Return the ISO date ``days`` business days from ``start``.

    Positive ``days`` moves forward, negative moves backward, zero returns
    ``start`` unchanged (normalised). ``start`` may itself be a non-business
    day; stepping counts only business days landed on.
    """
    if isinstance(days, bool) or not isinstance(days, int):
        raise TypeError("days must be an int")
    current = parse_iso_date(start)
    blocked = _parse_holidays(holidays)
    direction = 1 if days > 0 else -1
    remaining = abs(days)
    try:
        while remaining:
            current += timedelta(days=direction)
            if current.weekday() < 5 and current not in blocked:
                remaining -= 1
    except OverflowError as exc:
        raise ValueError("result date is out of range") from exc
    return current.isoformat()
