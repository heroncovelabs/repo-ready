"""Step forward or backward over business days on ISO ``YYYY-MM-DD`` dates.

A business day is any Monday to Friday that is not listed in the explicit
``holidays`` collection.  ``add_business_days`` moves ``days`` business days
away from ``start`` (backwards when ``days`` is negative) and
``subtract_business_days`` is its mirror image.  The start date itself is
never counted, so stepping one business day from a Saturday lands on the
following Monday, and stepping zero days returns ``start`` unchanged even if
it is not a business day.

Dates must be strings in the exact ``YYYY-MM-DD`` form; anything else raises
``TypeError`` (wrong type) or ``ValueError`` (malformed or impossible date,
or a result outside the supported calendar range).  Only the standard
library is used and results are fully deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import date, timedelta

__all__ = [
    "add_business_days",
    "is_business_day",
    "parse_iso_date",
    "subtract_business_days",
]

_ISO_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_SATURDAY = 5
_ONE_DAY = timedelta(days=1)


def parse_iso_date(value: str) -> date:
    """Parse a strict ``YYYY-MM-DD`` string into a :class:`datetime.date`."""
    if not isinstance(value, str):
        raise TypeError(f"date must be a str, got {type(value).__name__}")
    if not _ISO_DATE_RE.fullmatch(value):
        raise ValueError(f"date must use the YYYY-MM-DD format: {value!r}")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"invalid calendar date: {value!r}") from exc


def _parse_holidays(holidays: Iterable[str]) -> frozenset[date]:
    if isinstance(holidays, (str, bytes)):
        raise TypeError("holidays must be an iterable of date strings, not a single string")
    try:
        items = list(holidays)
    except TypeError as exc:
        raise TypeError(
            f"holidays must be an iterable of date strings, got {type(holidays).__name__}"
        ) from exc
    return frozenset(parse_iso_date(item) for item in items)


def _validate_days(days: int) -> None:
    if isinstance(days, bool) or not isinstance(days, int):
        raise TypeError(f"days must be an int, got {type(days).__name__}")


def _is_business(day: date, holidays: frozenset[date]) -> bool:
    return day.weekday() < _SATURDAY and day not in holidays


def is_business_day(day: str, holidays: Iterable[str] = ()) -> bool:
    """Return whether ``day`` is a weekday that is not one of ``holidays``."""
    return _is_business(parse_iso_date(day), _parse_holidays(holidays))


def add_business_days(start: str, days: int, holidays: Iterable[str] = ()) -> str:
    """Return the ISO date ``days`` business days after ``start``.

    Negative ``days`` step backwards.  The start date is not counted.
    """
    current = parse_iso_date(start)
    _validate_days(days)
    holiday_set = _parse_holidays(holidays)

    step = _ONE_DAY if days > 0 else -_ONE_DAY
    remaining = abs(days)
    while remaining:
        try:
            current += step
        except OverflowError as exc:
            raise ValueError(
                f"stepping {days} business days from {start!r} leaves the supported date range"
            ) from exc
        if _is_business(current, holiday_set):
            remaining -= 1
    return current.isoformat()


def subtract_business_days(start: str, days: int, holidays: Iterable[str] = ()) -> str:
    """Return the ISO date ``days`` business days before ``start``.

    Negative ``days`` step forwards.  The start date is not counted.
    """
    _validate_days(days)
    return add_business_days(start, -days, holidays)
