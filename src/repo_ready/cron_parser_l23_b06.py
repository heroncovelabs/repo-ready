"""Strict 5-field cron expression parser and fire-time iterator.

Expressions have exactly five whitespace-separated fields::

    minute  hour  day-of-month  month  day-of-week
    0-59    0-23  1-31          1-12   0-7 (0 and 7 are Sunday)

Each field is a comma-separated list of items.  An item is ``*``, a single
value, or a range ``a-b``, optionally followed by a step ``/n``.  ``a/n`` is
shorthand for ``a-<max>/n``.  Months accept ``JAN``-``DEC`` and weekdays
``SUN``-``SAT`` (case-insensitive), including inside ranges.

Day matching follows standard (Vixie) cron semantics: when both the
day-of-month and day-of-week fields are restricted (neither starts with
``*``), a day matches if *either* field matches; otherwise both must match.

All iteration happens over UTC datetimes at minute resolution.  Naive inputs
are taken to be UTC; aware inputs are converted.  Results are timezone-aware
UTC datetimes.  Standard library only.
"""

from __future__ import annotations

import calendar
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

FIELD_NAMES = ("minute", "hour", "day_of_month", "month", "day_of_week")

_BOUNDS = {
    "minute": (0, 59),
    "hour": (0, 23),
    "day_of_month": (1, 31),
    "month": (1, 12),
    "day_of_week": (0, 7),
}

_MONTH_NAMES = {
    name: index
    for index, name in enumerate(
        ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"),
        start=1,
    )
}
_DOW_NAMES = {
    name: index for index, name in enumerate(("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"))
}
_NAMES = {"month": _MONTH_NAMES, "day_of_week": _DOW_NAMES}

# The Gregorian calendar repeats every 400 years, so a schedule that does not
# fire within that horizon never fires.
_HORIZON_YEARS = 401


class CronParseError(ValueError):
    """Structured error raised for an invalid cron expression.

    Attributes: ``field`` (one of :data:`FIELD_NAMES`, or ``None`` for
    expression-level errors), ``token`` (the offending text) and ``reason``
    (a short machine-readable code such as ``"zero_step"``).
    """

    def __init__(self, reason: str, message: str, field: str | None = None, token: str | None = None):
        self.reason = reason
        self.field = field
        self.token = token
        where = f" in {field} field" if field else ""
        quoted = f" ({token!r})" if token is not None else ""
        super().__init__(f"{message}{where}{quoted}")

    def to_dict(self) -> dict[str, str | None]:
        return {"reason": self.reason, "field": self.field, "token": self.token, "message": str(self)}


@dataclass(frozen=True)
class CronExpression:
    """A parsed cron expression; value sets are already expanded."""

    source: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]  # 0=Sunday .. 6=Saturday
    dom_restricted: bool
    dow_restricted: bool

    def matches_day(self, day: date) -> bool:
        if day.month not in self.months:
            return False
        dom_ok = day.day in self.days_of_month
        dow_ok = (day.isoweekday() % 7) in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok

    def matches(self, moment: datetime) -> bool:
        moment = to_utc(moment)
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and self.matches_day(moment.date())
        )


def to_utc(moment: datetime) -> datetime:
    """Return ``moment`` as an aware UTC datetime (naive input is UTC)."""
    if not isinstance(moment, datetime):
        raise TypeError("expected a datetime")
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _parse_value(text: str, field: str, token: str) -> int:
    names = _NAMES.get(field)
    if names is not None and text.upper() in names:
        return names[text.upper()]
    if not text.isascii() or not text.isdigit():
        raise CronParseError("malformed_value", "invalid value", field, token)
    value = int(text)
    low, high = _BOUNDS[field]
    if not low <= value <= high:
        raise CronParseError("out_of_range", f"value {value} outside {low}-{high}", field, token)
    return value


def _parse_field(text: str, field: str) -> tuple[frozenset[int], bool]:
    low, high = _BOUNDS[field]
    if text == "":
        raise CronParseError("empty_field", "empty field", field, text)
    values: set[int] = set()
    for item in text.split(","):
        if item == "":
            raise CronParseError("empty_item", "empty list item", field, text)
        base, slash, step_text = item.partition("/")
        step = 1
        if slash:
            if not step_text.isascii() or not step_text.isdigit():
                raise CronParseError("malformed_step", "invalid step", field, item)
            step = int(step_text)
            if step == 0:
                raise CronParseError("zero_step", "step must be positive", field, item)
        if base == "*":
            start, end = low, high
        elif "-" in base:
            left, _, right = base.partition("-")
            if left == "" or right == "":
                raise CronParseError("malformed_range", "incomplete range", field, item)
            start = _parse_value(left, field, item)
            end = _parse_value(right, field, item)
            if start > end:
                raise CronParseError("invalid_range", f"range start {start} exceeds end {end}", field, item)
        elif base == "":
            raise CronParseError("malformed_value", "missing value", field, item)
        else:
            start = _parse_value(base, field, item)
            end = high if slash else start
        values.update(range(start, end + 1, step))
    if field == "day_of_week" and 7 in values:
        values.discard(7)
        values.add(0)
    return frozenset(values), not text.startswith("*")


def parse_cron(expression: str) -> CronExpression:
    """Parse a strict 5-field cron expression or raise :class:`CronParseError`."""
    if not isinstance(expression, str):
        raise CronParseError("not_a_string", "expression must be a string")
    parts = expression.split()
    if len(parts) != 5:
        raise CronParseError(
            "field_count", f"expected 5 fields, got {len(parts)}", token=expression
        )
    parsed = {name: _parse_field(part, name) for name, part in zip(FIELD_NAMES, parts)}
    return CronExpression(
        source=" ".join(parts),
        minutes=parsed["minute"][0],
        hours=parsed["hour"][0],
        days_of_month=parsed["day_of_month"][0],
        months=parsed["month"][0],
        days_of_week=parsed["day_of_week"][0],
        dom_restricted=parsed["day_of_month"][1],
        dow_restricted=parsed["day_of_week"][1],
    )


def _coerce(expression: CronExpression | str) -> CronExpression:
    return parse_cron(expression) if isinstance(expression, str) else expression


def iter_fire_times(
    expression: CronExpression | str, after: datetime, *, inclusive: bool = False
) -> Iterator[datetime]:
    """Yield fire times in ascending order, starting after ``after``.

    With ``inclusive=True`` a fire time equal to ``after`` (truncated to the
    minute) is also yielded.  Iteration stops once no fire time exists within
    a full 400-year Gregorian cycle, so impossible schedules (``0 0 30 2 *``)
    terminate.
    """
    cron = _coerce(expression)
    start = to_utc(after)
    truncated = start.replace(second=0, microsecond=0)
    if inclusive and truncated == start:
        cursor = truncated
    else:
        cursor = truncated + timedelta(minutes=1)
    minutes = sorted(cron.minutes)
    hours = sorted(cron.hours)
    months = sorted(cron.months)
    year = cursor.year
    last_hit_year = year
    while year - last_hit_year <= _HORIZON_YEARS:
        for month in months:
            if (year, month) < (cursor.year, cursor.month):
                continue
            days_in_month = calendar.monthrange(year, month)[1]
            for day in range(1, days_in_month + 1):
                current = date(year, month, day)
                if current < cursor.date() or not cron.matches_day(current):
                    continue
                for hour in hours:
                    for minute in minutes:
                        moment = datetime(year, month, day, hour, minute, tzinfo=timezone.utc)
                        if moment < cursor:
                            continue
                        last_hit_year = year
                        yield moment
        year += 1


def next_fire_times(
    expression: CronExpression | str, after: datetime, count: int, *, inclusive: bool = False
) -> list[datetime]:
    """Return up to ``count`` fire times after ``after`` (fewer if the schedule never fires again)."""
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError("count must be a non-negative integer")
    result: list[datetime] = []
    if count == 0:
        return result
    for moment in iter_fire_times(expression, after, inclusive=inclusive):
        result.append(moment)
        if len(result) >= count:
            break
    return result
