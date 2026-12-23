"""Strict 5-field cron expression parser with deterministic UTC fire-time iteration.

Fields, in order: minute (0-59), hour (0-23), day-of-month (1-31),
month (1-12 or JAN-DEC), day-of-week (0-7 or SUN-SAT; both 0 and 7 mean Sunday).

Each field is a comma-separated list of items. An item is ``*``, ``N``,
``N-M`` or ``*``/``N-M`` optionally followed by ``/STEP`` (``N/STEP`` means
``N-max/STEP``). Steps must be integers >= 1.

When both day-of-month and day-of-week are restricted (do not start with
``*``) a day matches if either field matches (standard cron union semantics).
Otherwise both fields must match.

Only the standard library is used. All datetimes produced are timezone-aware UTC.
Naive datetimes given as input are interpreted as UTC.
"""

from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass
from typing import Any, Iterator, Optional

UTC = _dt.timezone.utc

FIELD_NAMES: tuple[str, ...] = ("minute", "hour", "day_of_month", "month", "day_of_week")

_BOUNDS: dict[str, tuple[int, int]] = {
    "minute": (0, 59),
    "hour": (0, 23),
    "day_of_month": (1, 31),
    "month": (1, 12),
    "day_of_week": (0, 7),
}

_MONTH_NAMES: dict[str, int] = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

_DOW_NAMES: dict[str, int] = {
    "sun": 0, "mon": 1, "tue": 2, "wed": 3, "thu": 4, "fri": 5, "sat": 6,
}

_DIGITS_RE = re.compile(r"[0-9]+")

# Upper bound on days scanned while searching for the next fire time. Covers the
# longest possible gap between matching dates (e.g. Feb 29 on a given weekday).
_MAX_SEARCH_DAYS = 400 * 366


class CronParseError(ValueError):
    """Structured error raised for malformed cron expressions."""

    def __init__(self, field: str, text: str, reason: str) -> None:
        self.field = field
        self.text = text
        self.reason = reason
        super().__init__(f"{field}: {reason} in {text!r}")

    def to_dict(self) -> dict[str, Any]:
        return {"field": self.field, "text": self.text, "reason": self.reason}


@dataclass(frozen=True)
class CronSchedule:
    """Parsed cron schedule. Day-of-week values are 0-6 with Sunday = 0."""

    expression: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_restricted: bool
    dow_restricted: bool

    def matches_day(self, day: _dt.date) -> bool:
        """Return True when the calendar day satisfies month and day rules."""
        if day.month not in self.months:
            return False
        dom_ok = day.day in self.days_of_month
        dow_ok = (day.isoweekday() % 7) in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok


def _parse_value(field: str, token: str, text: str) -> int:
    lowered = token.lower()
    if _DIGITS_RE.fullmatch(token):
        value = int(token)
    elif field == "month" and lowered in _MONTH_NAMES:
        return _MONTH_NAMES[lowered]
    elif field == "day_of_week" and lowered in _DOW_NAMES:
        return _DOW_NAMES[lowered]
    else:
        raise CronParseError(field, text, f"invalid value {token!r}")
    lo, hi = _BOUNDS[field]
    if not lo <= value <= hi:
        raise CronParseError(field, text, f"value {value} outside {lo}-{hi}")
    return value


def _parse_item(field: str, item: str, text: str) -> set[int]:
    if item == "":
        raise CronParseError(field, text, "empty list item")
    base, slash, step_text = item.partition("/")
    if slash:
        if "/" in step_text:
            raise CronParseError(field, text, "multiple step separators")
        if not _DIGITS_RE.fullmatch(step_text):
            raise CronParseError(field, text, f"invalid step {step_text!r}")
        step = int(step_text)
        if step == 0:
            raise CronParseError(field, text, "zero step")
    else:
        step = 1

    lo_bound, hi_bound = _BOUNDS[field]
    if base == "":
        raise CronParseError(field, text, "missing range before step")
    if base == "*":
        lo, hi = lo_bound, hi_bound
    elif "-" in base:
        parts = base.split("-")
        if len(parts) != 2:
            raise CronParseError(field, text, f"malformed range {base!r}")
        lo = _parse_value(field, parts[0], text)
        hi = _parse_value(field, parts[1], text)
        if lo > hi:
            raise CronParseError(field, text, f"descending range {base!r}")
    else:
        lo = _parse_value(field, base, text)
        hi = hi_bound if slash else lo

    return set(range(lo, hi + 1, step))


def _parse_field(field: str, text: str) -> frozenset[int]:
    if text == "":
        raise CronParseError(field, text, "empty field")
    values: set[int] = set()
    for item in text.split(","):
        values |= _parse_item(field, item, text)
    if field == "day_of_week":
        values = {0 if v == 7 else v for v in values}
    return frozenset(values)


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron expression.

    Raises CronParseError for non-string input, a field count other than five,
    unknown names, out-of-range values, descending ranges, zero or malformed steps,
    and empty list items.
    """
    if not isinstance(expression, str):
        raise CronParseError("expression", repr(expression), "expression must be a string")
    parts = expression.split()
    if len(parts) != 5:
        raise CronParseError(
            "expression", expression, f"expected 5 fields, found {len(parts)}"
        )
    minute_t, hour_t, dom_t, month_t, dow_t = parts
    minutes = _parse_field("minute", minute_t)
    hours = _parse_field("hour", hour_t)
    doms = _parse_field("day_of_month", dom_t)
    months = _parse_field("month", month_t)
    dows = _parse_field("day_of_week", dow_t)
    return CronSchedule(
        expression=" ".join(parts),
        minutes=minutes,
        hours=hours,
        days_of_month=doms,
        months=months,
        days_of_week=dows,
        dom_restricted=not dom_t.startswith("*"),
        dow_restricted=not dow_t.startswith("*"),
    )


def _to_utc(value: _dt.datetime, name: str) -> _dt.datetime:
    if not isinstance(value, _dt.datetime):
        raise TypeError(f"{name} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def iter_fire_times(
    schedule: CronSchedule,
    after: _dt.datetime,
    until: Optional[_dt.datetime] = None,
) -> Iterator[_dt.datetime]:
    """Yield UTC fire times strictly after ``after`` (minute resolution), ascending.

    Stops when the next time would exceed ``until`` (inclusive) if given, or when
    no match exists within the search horizon.
    """
    after_utc = _to_utc(after, "after")
    until_utc = _to_utc(until, "until") if until is not None else None
    # Smallest whole minute strictly greater than ``after``.
    floor = after_utc.replace(second=0, microsecond=0)
    candidate = floor.replace(tzinfo=None) + _dt.timedelta(minutes=1)
    day = candidate.date()
    hours = sorted(schedule.hours)
    minutes = sorted(schedule.minutes)
    for _ in range(_MAX_SEARCH_DAYS):
        if schedule.matches_day(day):
            for hour in hours:
                for minute in minutes:
                    moment = _dt.datetime(day.year, day.month, day.day, hour, minute)
                    if moment < candidate:
                        continue
                    aware = moment.replace(tzinfo=UTC)
                    if until_utc is not None and aware > until_utc:
                        return
                    yield aware
        day += _dt.timedelta(days=1)
        if until_utc is not None and day > until_utc.date():
            return


def next_fire_times(
    schedule: CronSchedule, after: _dt.datetime, count: int
) -> list[_dt.datetime]:
    """Return the next ``count`` UTC fire times strictly after ``after``.

    Returns fewer than ``count`` entries only when the schedule can never fire
    again within the search horizon (for example February 31).
    """
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError("count must be an int")
    if count < 0:
        raise ValueError("count must be >= 0")
    if count == 0:
        return []
    result: list[_dt.datetime] = []
    for moment in iter_fire_times(schedule, after):
        result.append(moment)
        if len(result) == count:
            break
    return result
