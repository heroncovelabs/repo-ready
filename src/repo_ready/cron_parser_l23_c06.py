"""Strict 5-field cron parser with deterministic UTC fire-time iteration.

Fields, in order: minute (0-59), hour (0-23), day-of-month (1-31),
month (1-12, or jan-dec), day-of-week (0-7, or sun-sat; 0 and 7 are Sunday).

Supported syntax per comma-separated list element:
    *            all values in the field range
    N            a single value
    N-M          an inclusive range (N must not exceed M)
    */S, N-M/S, N/S  a step S >= 1 applied across the range (N/S runs N..max)

Day matching follows the standard cron union rule: when both day-of-month and
day-of-week are restricted (neither starts with ``*``), a day matches if either
field matches; otherwise both fields must match.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, Iterator, List, Optional, Sequence, Union

__all__ = [
    "CronParseError",
    "CronField",
    "CronExpression",
    "parse_cron",
    "parse_field",
    "to_utc",
    "iter_fire_times",
    "next_fire_times",
]

MONTH_NAMES: Dict[str, int] = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
DOW_NAMES: Dict[str, int] = {
    "sun": 0, "mon": 1, "tue": 2, "wed": 3, "thu": 4, "fri": 5, "sat": 6,
}

# Search horizon (in years) used when an expression never fires again.
SEARCH_YEARS = 400

_DIGITS = re.compile(r"[0-9]+")


class CronParseError(ValueError):
    """Structured parse error: which field, the offending token, and why."""

    def __init__(self, field: str, token: str, reason: str) -> None:
        self.field = field
        self.token = token
        self.reason = reason
        super().__init__(f"invalid {field} {token!r}: {reason}")


@dataclass(frozen=True)
class CronField:
    """One parsed field: the set of allowed values and whether it began with ``*``."""

    name: str
    values: frozenset
    is_wildcard: bool


@dataclass(frozen=True)
class CronExpression:
    minute: CronField
    hour: CronField
    day_of_month: CronField
    month: CronField
    day_of_week: CronField


def _parse_value(
    field: str, item: str, text: str, lo: int, hi: int, names: Optional[Dict[str, int]]
) -> int:
    if names is not None and text.lower() in names:
        return names[text.lower()]
    if not _DIGITS.fullmatch(text):
        raise CronParseError(field, item, f"expected a number{' or name' if names else ''}")
    value = int(text)
    if value < lo or value > hi:
        raise CronParseError(field, item, f"value {value} outside allowed range {lo}-{hi}")
    return value


def parse_field(
    name: str,
    text: str,
    lo: int,
    hi: int,
    names: Optional[Dict[str, int]] = None,
) -> CronField:
    """Parse one cron field into the set of matching integer values."""
    if not isinstance(text, str):
        raise CronParseError(name, repr(text), "field must be a string")
    if text == "":
        raise CronParseError(name, text, "field is empty")

    values: set = set()
    for item in text.split(","):
        if item == "":
            raise CronParseError(name, text, "empty list element")
        base, sep, step_text = item.partition("/")
        step = 1
        if sep:
            if not _DIGITS.fullmatch(step_text):
                raise CronParseError(name, item, "step must be a positive integer")
            step = int(step_text)
            if step == 0:
                raise CronParseError(name, item, "step must be at least 1")

        if base == "*":
            start, end = lo, hi
        elif "-" in base:
            parts = base.split("-")
            if len(parts) != 2:
                raise CronParseError(name, item, "range must look like N-M")
            start = _parse_value(name, item, parts[0], lo, hi, names)
            end = _parse_value(name, item, parts[1], lo, hi, names)
            if start > end:
                raise CronParseError(name, item, "range start is after range end")
        else:
            start = _parse_value(name, item, base, lo, hi, names)
            end = hi if sep else start
        values.update(range(start, end + 1, step))

    if name == "day-of-week":
        values = {v % 7 for v in values}
    return CronField(name=name, values=frozenset(values), is_wildcard=text.startswith("*"))


def parse_cron(expr: str) -> CronExpression:
    """Parse a 5-field cron expression. Raises CronParseError on any malformed input."""
    if not isinstance(expr, str):
        raise CronParseError("expression", repr(expr), "expression must be a string")
    parts = expr.split()
    if len(parts) != 5:
        raise CronParseError(
            "expression", expr, f"expected 5 whitespace-separated fields, got {len(parts)}"
        )
    minute, hour, dom, month, dow = parts
    return CronExpression(
        minute=parse_field("minute", minute, 0, 59),
        hour=parse_field("hour", hour, 0, 23),
        day_of_month=parse_field("day-of-month", dom, 1, 31),
        month=parse_field("month", month, 1, 12, MONTH_NAMES),
        day_of_week=parse_field("day-of-week", dow, 0, 7, DOW_NAMES),
    )


def to_utc(moment: datetime) -> datetime:
    """Return a timezone-aware UTC datetime. Naive datetimes are taken to be UTC."""
    if not isinstance(moment, datetime):
        raise TypeError(f"expected datetime, got {type(moment).__name__}")
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _day_matches(expr: CronExpression, day: datetime) -> bool:
    dom_ok = day.day in expr.day_of_month.values
    cron_dow = (day.weekday() + 1) % 7  # Python Monday=0 -> cron Sunday=0
    dow_ok = cron_dow in expr.day_of_week.values
    if expr.day_of_month.is_wildcard or expr.day_of_week.is_wildcard:
        return dom_ok and dow_ok
    return dom_ok or dow_ok


def iter_fire_times(
    expr: Union[str, CronExpression], start: datetime
) -> Iterator[datetime]:
    """Yield UTC fire times strictly after ``start``, in ascending order.

    The iterator ends after SEARCH_YEARS years past ``start``, so impossible
    expressions (for example February 30) yield nothing.
    """
    if isinstance(expr, str):
        expr = parse_cron(expr)
    base = to_utc(start)
    first = base.replace(second=0, microsecond=0) + timedelta(minutes=1)
    hours = sorted(expr.hour.values)
    minutes = sorted(expr.minute.values)
    months = expr.month.values
    day = first.replace(hour=0, minute=0)
    last_year = base.year + SEARCH_YEARS
    while day.year <= last_year:
        if day.month in months and _day_matches(expr, day):
            for hour in hours:
                for minute in minutes:
                    candidate = day.replace(hour=hour, minute=minute)
                    if candidate >= first:
                        yield candidate
        day += timedelta(days=1)


def next_fire_times(
    expr: Union[str, CronExpression], start: datetime, count: int
) -> List[datetime]:
    """Return up to ``count`` UTC fire times strictly after ``start``."""
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError("count must be an integer")
    if count < 0:
        raise ValueError("count must be non-negative")
    if count == 0:
        return []
    out: List[datetime] = []
    for moment in iter_fire_times(expr, start):
        out.append(moment)
        if len(out) >= count:
            break
    return out
