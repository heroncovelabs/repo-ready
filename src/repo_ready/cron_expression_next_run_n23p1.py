"""Parse standard 5-field cron expressions and compute the next UTC run time.

Fields are ``minute hour day-of-month month day-of-week``.  Each field accepts
``*``, single values, ``a-b`` ranges, ``*/n`` / ``a/n`` / ``a-b/n`` steps and
comma-separated lists of those.  Months (``JAN``-``DEC``) and weekdays
(``SUN``-``SAT``) may be given by name; weekday ``7`` is an alias of ``0``
(Sunday).  As in classic cron, when both day-of-month and day-of-week are
restricted a day matches if *either* field matches.

All datetimes are UTC; naive inputs are treated as UTC and aware inputs are
converted.  Results are timezone-aware, second/microsecond-free and strictly
later than the reference instant.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = ["CronParseError", "CronExpression", "parse_cron", "next_run"]

_MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")
_WEEKDAYS = ("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT")
_MAX_YEARS = 8  # covers Feb 29 gaps (including the 2100 non-leap century)


class CronParseError(ValueError):
    """Raised for malformed cron expressions or unsatisfiable schedules."""


@dataclass(frozen=True)
class CronExpression:
    """A parsed cron expression with each field expanded to sorted values."""

    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days_of_month: tuple[int, ...]
    months: tuple[int, ...]
    days_of_week: tuple[int, ...]  # 0 = Sunday .. 6 = Saturday
    dom_restricted: bool
    dow_restricted: bool

    def day_matches(self, year: int, month: int, day: int) -> bool:
        """Return whether the calendar date satisfies the day fields."""
        weekday = (datetime(year, month, day).weekday() + 1) % 7
        dom_ok = day in self.days_of_month
        dow_ok = weekday in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok


def _parse_value(token: str, names: tuple[str, ...] | None, offset: int, label: str) -> int:
    if names is not None and token.upper() in names:
        return names.index(token.upper()) + offset
    if not token.isascii() or not token.isdigit():
        raise CronParseError(f"invalid {label} value: {token!r}")
    return int(token)


def _parse_field(
    text: str,
    low: int,
    high: int,
    label: str,
    names: tuple[str, ...] | None = None,
    names_offset: int = 0,
) -> tuple[set[int], bool]:
    """Return the expanded values and whether the field is a bare ``*``."""
    if not text:
        raise CronParseError(f"empty {label} field")
    values: set[int] = set()
    star = False
    for part in text.split(","):
        if not part:
            raise CronParseError(f"empty list item in {label} field: {text!r}")
        base, sep, step_text = part.partition("/")
        step = 1
        if sep:
            if not step_text.isascii() or not step_text.isdigit() or int(step_text) < 1:
                raise CronParseError(f"invalid step in {label} field: {part!r}")
            step = int(step_text)
        if base == "*":
            start, end = low, high
            if not sep:
                star = True
        elif "-" in base:
            lo_text, _, hi_text = base.partition("-")
            start = _parse_value(lo_text, names, names_offset, label)
            end = _parse_value(hi_text, names, names_offset, label)
            if start > end:
                raise CronParseError(f"descending range in {label} field: {part!r}")
        else:
            start = _parse_value(base, names, names_offset, label)
            end = high if sep else start
        if start < low or end > high:
            raise CronParseError(f"{label} value out of range {low}-{high}: {part!r}")
        values.update(range(start, end + 1, step))
    return values, star


def parse_cron(expression: str) -> CronExpression:
    """Parse a 5-field cron expression, raising :class:`CronParseError` if invalid."""
    if not isinstance(expression, str):
        raise CronParseError("cron expression must be a string")
    fields = expression.split()
    if len(fields) != 5:
        raise CronParseError(f"expected 5 fields, got {len(fields)}: {expression!r}")
    minutes, _ = _parse_field(fields[0], 0, 59, "minute")
    hours, _ = _parse_field(fields[1], 0, 23, "hour")
    doms, dom_star = _parse_field(fields[2], 1, 31, "day-of-month")
    months, _ = _parse_field(fields[3], 1, 12, "month", _MONTHS, 1)
    dows, dow_star = _parse_field(fields[4], 0, 7, "day-of-week", _WEEKDAYS, 0)
    expr = CronExpression(
        minutes=tuple(sorted(minutes)),
        hours=tuple(sorted(hours)),
        days_of_month=tuple(sorted(doms)),
        months=tuple(sorted(months)),
        days_of_week=tuple(sorted({0 if d == 7 else d for d in dows})),
        dom_restricted=not dom_star,
        dow_restricted=not dow_star,
    )
    # Reject schedules that can never fire (e.g. "0 0 31 2 *").
    if expr.dom_restricted and not expr.dow_restricted:
        longest = {m: 29 if m == 2 else 30 if m in (4, 6, 9, 11) else 31 for m in expr.months}
        if not any(d <= longest[m] for m in expr.months for d in expr.days_of_month):
            raise CronParseError(f"expression can never match: {expression!r}")
    return expr


def _to_utc(moment: datetime) -> datetime:
    if not isinstance(moment, datetime):
        raise TypeError("after must be a datetime")
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _days_in_month(year: int, month: int) -> int:
    if month == 12:
        return 31
    return (datetime(year, month + 1, 1) - datetime(year, month, 1)).days


def next_run(expression: str | CronExpression, after: datetime) -> datetime:
    """Return the first matching UTC minute strictly after ``after``."""
    expr = parse_cron(expression) if isinstance(expression, str) else expression
    start = _to_utc(after).replace(second=0, microsecond=0) + timedelta(minutes=1)
    year, month = start.year, start.month
    for _ in range(_MAX_YEARS * 12 + 1):
        if month in expr.months:
            first_day = start.day if (year, month) == (start.year, start.month) else 1
            for day in range(first_day, _days_in_month(year, month) + 1):
                if not expr.day_matches(year, month, day):
                    continue
                same_day = (year, month, day) == (start.year, start.month, start.day)
                for hour in expr.hours:
                    if same_day and hour < start.hour:
                        continue
                    for minute in expr.minutes:
                        if same_day and hour == start.hour and minute < start.minute:
                            continue
                        return datetime(year, month, day, hour, minute, tzinfo=timezone.utc)
        month += 1
        if month > 12:
            month, year = 1, year + 1
    raise CronParseError("no matching time found within search horizon")
