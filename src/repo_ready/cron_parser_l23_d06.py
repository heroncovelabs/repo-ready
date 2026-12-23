"""Strict 5-field cron expression parser and fire-time iterator.

:func:`parse_cron` accepts exactly five whitespace-separated fields::

    minute  hour  day-of-month  month  day-of-week
    0-59    0-23  1-31          1-12   0-7 (0 and 7 are Sunday)

Each field is a comma-separated list of items.  An item is ``*``, a single
value, or an inclusive range ``a-b``, optionally followed by a step ``/n``
(``*/15``, ``1-31/2``, ``5/10`` meaning ``5-max/10``).  Months accept
``jan``..``dec`` and weekdays ``sun``..``sat`` (case-insensitive), also as
range endpoints.  Macros such as ``@daily`` are not part of the strict grammar
and are rejected.

Anything malformed raises :class:`CronParseError`, which carries the field
name, the offending text and a short machine-readable ``code``.

Day matching follows the classic Vixie cron rule: when *both* the
day-of-month and day-of-week fields are restricted (neither starts with
``*``) a day matches if *either* field matches; otherwise both must match.

:func:`iter_fire_times` and :func:`next_fire_times` walk calendar days in UTC,
so month lengths and leap years come straight from the Gregorian calendar.
The iteration is deterministic: identical inputs always give identical
outputs.
"""

from __future__ import annotations

import calendar
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

FIELD_NAMES: tuple[str, ...] = ("minute", "hour", "day_of_month", "month", "day_of_week")

_BOUNDS: dict[str, tuple[int, int]] = {
    "minute": (0, 59),
    "hour": (0, 23),
    "day_of_month": (1, 31),
    "month": (1, 12),
    "day_of_week": (0, 7),
}

MONTH_NAMES: dict[str, int] = {
    name: index
    for index, name in enumerate(
        ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"),
        start=1,
    )
}

WEEKDAY_NAMES: dict[str, int] = {
    name: index for index, name in enumerate(("sun", "mon", "tue", "wed", "thu", "fri", "sat"))
}

_NAMES: dict[str, dict[str, int]] = {"month": MONTH_NAMES, "day_of_week": WEEKDAY_NAMES}

# The Gregorian calendar repeats every 400 years, so a schedule that has not
# fired within that span never will.
_SEARCH_YEARS = 400


class CronParseError(ValueError):
    """Structured error for a cron expression that does not parse.

    ``field`` is one of :data:`FIELD_NAMES` (or ``"expression"`` for
    whole-expression problems), ``value`` is the offending text and ``code``
    is a stable identifier such as ``"zero_step"`` or ``"out_of_range"``.
    """

    def __init__(self, code: str, message: str, *, field: str = "expression", value: str = "") -> None:
        super().__init__(f"{field}: {message}" + (f" ({value!r})" if value else ""))
        self.code = code
        self.field = field
        self.value = value
        self.message = message

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "field": self.field, "value": self.value, "message": self.message}


class CronNeverFiresError(ValueError):
    """Raised when a valid expression can never match a real date."""


@dataclass(frozen=True)
class CronExpression:
    """A parsed cron expression; value sets are sorted tuples."""

    source: str
    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days_of_month: tuple[int, ...]
    months: tuple[int, ...]
    days_of_week: tuple[int, ...]
    dom_restricted: bool
    dow_restricted: bool

    def matches_day(self, day: date) -> bool:
        """Return whether *day* satisfies the month and day fields."""
        if day.month not in self.months:
            return False
        dom_ok = day.day in self.days_of_month
        dow_ok = (day.isoweekday() % 7) in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok

    def matches(self, moment: datetime) -> bool:
        """Return whether *moment* (UTC, minute precision) is a fire time."""
        moment = _to_utc(moment)
        return (
            moment.second == 0
            and moment.microsecond == 0
            and moment.minute in self.minutes
            and moment.hour in self.hours
            and self.matches_day(moment.date())
        )


def _parse_value(token: str, field: str) -> int:
    if not token:
        raise CronParseError("empty_value", "missing value", field=field, value=token)
    names = _NAMES.get(field)
    if names is not None and token.lower() in names:
        return names[token.lower()]
    if not token.isdigit() or not token.isascii():
        raise CronParseError("invalid_value", "not a number or known name", field=field, value=token)
    value = int(token)
    low, high = _BOUNDS[field]
    if not low <= value <= high:
        raise CronParseError(
            "out_of_range", f"value outside {low}-{high}", field=field, value=token
        )
    return value


def _parse_item(item: str, field: str) -> set[int]:
    low, high = _BOUNDS[field]
    if not item:
        raise CronParseError("empty_item", "empty list item", field=field, value=item)
    base, sep, step_text = item.partition("/")
    step = 1
    if sep:
        if not step_text.isdigit() or not step_text.isascii():
            raise CronParseError("invalid_step", "step must be a positive integer", field=field, value=item)
        step = int(step_text)
        if step == 0:
            raise CronParseError("zero_step", "step must be greater than zero", field=field, value=item)
    if base == "*":
        start, end = low, high
    elif "-" in base:
        left, _, right = base.partition("-")
        start = _parse_value(left, field)
        end = _parse_value(right, field)
        if start > end:
            raise CronParseError(
                "invalid_range", "range start is greater than range end", field=field, value=item
            )
    else:
        start = _parse_value(base, field)
        end = high if sep else start
    if step > high - low + 1 and sep:
        raise CronParseError("invalid_step", f"step exceeds field span {low}-{high}", field=field, value=item)
    return set(range(start, end + 1, step))


def _parse_field(text: str, field: str) -> tuple[int, ...]:
    values: set[int] = set()
    for item in text.split(","):
        values |= _parse_item(item, field)
    if field == "day_of_week" and 7 in values:
        values.discard(7)
        values.add(0)
    return tuple(sorted(values))


def parse_cron(expression: str) -> CronExpression:
    """Parse a strict 5-field cron *expression* into a :class:`CronExpression`."""
    if not isinstance(expression, str):
        raise CronParseError("invalid_type", "expression must be a string")
    fields = expression.split()
    if not fields:
        raise CronParseError("empty_expression", "expression is empty", value=expression)
    if fields[0].startswith("@"):
        raise CronParseError("unsupported_macro", "macros are not supported", value=fields[0])
    if len(fields) != 5:
        raise CronParseError(
            "field_count", f"expected 5 fields, got {len(fields)}", value=expression
        )
    parsed = [_parse_field(text, name) for text, name in zip(fields, FIELD_NAMES)]
    return CronExpression(
        source=" ".join(fields),
        minutes=parsed[0],
        hours=parsed[1],
        days_of_month=parsed[2],
        months=parsed[3],
        days_of_week=parsed[4],
        dom_restricted=not fields[2].startswith("*"),
        dow_restricted=not fields[4].startswith("*"),
    )


def _to_utc(moment: datetime) -> datetime:
    if not isinstance(moment, datetime):
        raise TypeError("expected a datetime")
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _coerce(cron: CronExpression | str) -> CronExpression:
    return parse_cron(cron) if isinstance(cron, str) else cron


def iter_fire_times(
    cron: CronExpression | str, start: datetime, *, inclusive: bool = False
) -> Iterator[datetime]:
    """Yield fire times after *start* (or at it when *inclusive*), in order.

    Naive datetimes are taken to be UTC; results are aware UTC datetimes.
    Raises :class:`CronNeverFiresError` if no match exists within 400 years.
    """
    expr = _coerce(cron)
    origin = _to_utc(start)
    threshold = origin if inclusive else origin + timedelta(microseconds=1)
    if threshold.second or threshold.microsecond:
        threshold = threshold.replace(second=0, microsecond=0) + timedelta(minutes=1)
    year, month = threshold.year, threshold.month
    idle_until_year = threshold.year + _SEARCH_YEARS
    first_day = threshold.date()
    while True:
        if year > idle_until_year:
            raise CronNeverFiresError(f"{expr.source!r} never fires")
        if month in expr.months:
            last = calendar.monthrange(year, month)[1]
            begin = first_day.day if (year, month) == (first_day.year, first_day.month) else 1
            for dom in range(begin, last + 1):
                day = date(year, month, dom)
                if not expr.matches_day(day):
                    continue
                for hour in expr.hours:
                    for minute in expr.minutes:
                        moment = datetime(year, month, dom, hour, minute, tzinfo=timezone.utc)
                        if moment < threshold:
                            continue
                        idle_until_year = year + _SEARCH_YEARS
                        yield moment
        month += 1
        if month > 12:
            month = 1
            year += 1
        if year > 9999:
            raise CronNeverFiresError(f"{expr.source!r} has no further fire times")


def next_fire_times(
    cron: CronExpression | str, start: datetime, count: int, *, inclusive: bool = False
) -> list[datetime]:
    """Return the next *count* fire times of *cron* after *start*."""
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError("count must be a non-negative integer")
    result: list[datetime] = []
    if count == 0:
        return result
    for moment in iter_fire_times(cron, start, inclusive=inclusive):
        result.append(moment)
        if len(result) == count:
            break
    return result


def fire_times_between(
    cron: CronExpression | str, start: datetime, end: datetime
) -> list[datetime]:
    """Return every fire time in the half-open interval ``[start, end)``."""
    end_utc = _to_utc(end)
    if end_utc <= _to_utc(start):
        return []
    result: list[datetime] = []
    try:
        for moment in iter_fire_times(cron, start, inclusive=True):
            if moment >= end_utc:
                break
            result.append(moment)
    except CronNeverFiresError:
        pass
    return result
