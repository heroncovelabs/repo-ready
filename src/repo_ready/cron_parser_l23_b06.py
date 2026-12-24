"""Strict 5-field cron expression parser and deterministic fire-time iteration.

Pure standard library.  An expression has five whitespace-separated fields in
this order: minute (0-59), hour (0-23), day of month (1-31), month (1-12 or
``jan``-``dec``) and day of week (0-7 or ``sun``-``sat``; both 0 and 7 mean
Sunday).

Each field is a comma-separated list of items, and each item is one of:

- ``*``: every value in the field's range;
- ``n``: a single value;
- ``a-b``: an inclusive range, ``a`` must not exceed ``b``;
- ``*/s`` or ``a-b/s``: every ``s``-th value of the range (``s >= 1``);
- ``a/s``: every ``s``-th value from ``a`` up to the field maximum.

Day matching uses standard cron union semantics: when both the day of month
and the day of week are restricted (do not start with ``*``), a day matches if
either one matches; otherwise both must match.

All datetimes are handled in UTC.  Naive datetimes are taken to be UTC and
aware datetimes are converted to UTC.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

__all__ = [
    "CronParseError",
    "CronSpec",
    "parse_cron",
    "next_fire_times",
]

UTC = timezone.utc

#: Forward search limit, in years, used by :func:`next_fire_times`.
SEARCH_YEARS = 400

_DIGITS = "0123456789"

_MONTH_NAMES = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
_DOW_NAMES = {"sun": 0, "mon": 1, "tue": 2, "wed": 3, "thu": 4, "fri": 5, "sat": 6}

# field name -> (minimum, maximum, names)
_FIELD_SPECS = {
    "minute": (0, 59, {}),
    "hour": (0, 23, {}),
    "day_of_month": (1, 31, {}),
    "month": (1, 12, _MONTH_NAMES),
    "day_of_week": (0, 7, _DOW_NAMES),
}
_FIELD_ORDER = ("minute", "hour", "day_of_month", "month", "day_of_week")


class CronParseError(ValueError):
    """Raised for any malformed cron expression.

    Attributes:
        field: the field name where the problem was found, or ``"expression"``
            for whole-expression problems such as a wrong field count.
        expression: the full expression text that was rejected.
        reason: a short human-readable explanation.
    """

    def __init__(self, field: str, expression: str, reason: str) -> None:
        self.field = field
        self.expression = expression
        self.reason = reason
        super().__init__(f"invalid cron {field} in {expression!r}: {reason}")


@dataclass(frozen=True)
class CronSpec:
    """A parsed cron expression; each field is the frozen set of allowed values.

    ``days_of_week`` is normalised so that Sunday is always ``0``.
    ``dom_restricted`` and ``dow_restricted`` tell whether the day-of-month or
    day-of-week field was restricted, which controls the union semantics.
    """

    expression: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_restricted: bool
    dow_restricted: bool

    def matches_day(self, day: date) -> bool:
        """Return True when ``day`` is selected by the day and month fields."""
        if day.month not in self.months:
            return False
        dom_ok = day.day in self.days_of_month
        dow_ok = (day.isoweekday() % 7) in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok


def _parse_number(field: str, expression: str, text: str) -> int:
    if not text or any(ch not in _DIGITS for ch in text):
        raise CronParseError(field, expression, f"{text!r} is not a number")
    return int(text)


def _parse_value(field: str, expression: str, text: str) -> int:
    lo, hi, names = _FIELD_SPECS[field]
    if text.lower() in names:
        return names[text.lower()]
    value = _parse_number(field, expression, text)
    if not lo <= value <= hi:
        raise CronParseError(
            field, expression, f"value {value} outside {lo}-{hi}"
        )
    return value


def _parse_field(field: str, expression: str, text: str) -> frozenset[int]:
    lo, hi, _ = _FIELD_SPECS[field]
    if text == "":
        raise CronParseError(field, expression, "field is empty")
    values: set[int] = set()
    for item in text.split(","):
        if item == "":
            raise CronParseError(field, expression, "empty list item")
        base, has_step, step_text = item.partition("/")
        step = 1
        if has_step:
            step = _parse_number(field, expression, step_text)
            if step < 1:
                raise CronParseError(field, expression, "step must be at least 1")
        if base == "*":
            start, end = lo, hi
        elif "-" in base:
            if base.count("-") != 1:
                raise CronParseError(field, expression, f"malformed range {base!r}")
            left, right = base.split("-")
            start = _parse_value(field, expression, left)
            end = _parse_value(field, expression, right)
            if start > end:
                raise CronParseError(
                    field, expression, f"range {base!r} starts after it ends"
                )
        else:
            start = _parse_value(field, expression, base)
            end = hi if has_step else start
        values.update(range(start, end + 1, step))
    if field == "day_of_week":
        values = {0 if v == 7 else v for v in values}
    return frozenset(values)


def parse_cron(expression: str) -> CronSpec:
    """Parse a 5-field cron expression into a :class:`CronSpec`.

    Raises:
        CronParseError: if the value is not a string, does not have exactly five
            whitespace-separated fields, or any field is malformed, empty, out of
            range, has a zero step, or has a reversed range.
    """
    if not isinstance(expression, str):
        raise CronParseError("expression", repr(expression), "expression must be a string")
    parts = expression.split()
    if len(parts) != 5:
        raise CronParseError(
            "expression", expression, f"expected 5 fields, found {len(parts)}"
        )
    parsed = {
        name: _parse_field(name, expression, text)
        for name, text in zip(_FIELD_ORDER, parts)
    }
    return CronSpec(
        expression=expression,
        minutes=parsed["minute"],
        hours=parsed["hour"],
        days_of_month=parsed["day_of_month"],
        months=parsed["month"],
        days_of_week=parsed["day_of_week"],
        dom_restricted=not parts[2].startswith("*"),
        dow_restricted=not parts[4].startswith("*"),
    )


def _to_utc(value: datetime) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError("expected a datetime")
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    if value.utcoffset() is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def next_fire_times(spec: CronSpec, after: datetime, count: int) -> list[datetime]:
    """Return the next ``count`` UTC fire times strictly after ``after``.

    Times are minute-aligned and returned in ascending order.  The search stops
    after :data:`SEARCH_YEARS` years, so an impossible schedule such as
    February 31st yields fewer than ``count`` results (possibly none).

    Raises:
        TypeError: if ``after`` is not a datetime or ``count`` is not an int.
        ValueError: if ``count`` is negative.
    """
    if not isinstance(spec, CronSpec):
        raise TypeError("spec must be a CronSpec from parse_cron")
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError("count must be an int")
    if count < 0:
        raise ValueError("count must not be negative")
    if count == 0:
        return []
    start = _to_utc(after)
    cursor = start.replace(second=0, microsecond=0) + timedelta(minutes=1)
    last_year = min(cursor.year + SEARCH_YEARS, 9999)
    last_day = date(last_year, 12, 31)
    hours = sorted(spec.hours)
    minutes = sorted(spec.minutes)
    results: list[datetime] = []
    day = cursor.date()
    while day <= last_day:
        if spec.matches_day(day):
            for hour in hours:
                for minute in minutes:
                    candidate = datetime(
                        day.year, day.month, day.day, hour, minute, tzinfo=UTC
                    )
                    if candidate < cursor:
                        continue
                    results.append(candidate)
                    if len(results) == count:
                        return results
        day += timedelta(days=1)
    return results
