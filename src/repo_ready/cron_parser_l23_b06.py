"""Strict 5-field cron expression parser and fire-time iterator (stdlib only).

An expression has exactly five whitespace-separated fields::

    minute  hour  day-of-month  month  day-of-week
    0-59    0-23  1-31          1-12   0-7 (0 and 7 are Sunday)

Each field is a comma-separated list of items.  An item is ``*``, a single
value, or a range ``a-b``, optionally followed by a step ``/n`` (``*/15``,
``1-30/5``; ``5/10`` means ``5-<max>/10``).  Months accept ``jan``..``dec``
and weekdays ``sun``..``sat`` (case-insensitive), including inside ranges
(``mon-fri``).  The aliases ``@yearly``, ``@annually``, ``@monthly``,
``@weekly``, ``@daily``, ``@midnight`` and ``@hourly`` are also accepted.

Day matching follows the standard (Vixie) cron rule: when both the
day-of-month and day-of-week fields are restricted (neither starts with
``*``), a day matches if *either* field matches; otherwise both must match,
which in practice means only the restricted one matters.

Every malformed input raises :class:`CronParseError`, which carries the
offending ``field`` name, the raw ``value`` and a ``reason``.  Expressions
that can never fire (``0 0 30 2 *``) are rejected as well.

:func:`next_fire_times` iterates deterministic fire times over UTC datetimes.
"""

from __future__ import annotations

import calendar
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "CronExpression",
    "CronField",
    "CronParseError",
    "FIELD_SPECS",
    "iter_fire_times",
    "next_fire_times",
    "parse_cron",
]

MONTH_NAMES = {
    name: index
    for index, name in enumerate(
        ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"),
        start=1,
    )
}
WEEKDAY_NAMES = {
    name: index for index, name in enumerate(("sun", "mon", "tue", "wed", "thu", "fri", "sat"))
}

ALIASES = {
    "@yearly": "0 0 1 1 *",
    "@annually": "0 0 1 1 *",
    "@monthly": "0 0 1 * *",
    "@weekly": "0 0 * * 0",
    "@daily": "0 0 * * *",
    "@midnight": "0 0 * * *",
    "@hourly": "0 * * * *",
}

# Gregorian calendar repeats every 400 years, so any satisfiable expression
# fires within that horizon of any start.
_SEARCH_HORIZON_YEARS = 400


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
    names: dict[str, int] | None = None


FIELD_SPECS: tuple[_FieldSpec, ...] = (
    _FieldSpec("minute", 0, 59),
    _FieldSpec("hour", 0, 23),
    _FieldSpec("day_of_month", 1, 31),
    _FieldSpec("month", 1, 12, MONTH_NAMES),
    _FieldSpec("day_of_week", 0, 7, WEEKDAY_NAMES),
)


class CronParseError(ValueError):
    """A structured parse error: which field, what value, and why."""

    def __init__(self, field: str, value: str, reason: str) -> None:
        self.field = field
        self.value = value
        self.reason = reason
        super().__init__(f"invalid cron {field} {value!r}: {reason}")

    def to_dict(self) -> dict[str, str]:
        return {"field": self.field, "value": self.value, "reason": self.reason}


@dataclass(frozen=True)
class CronField:
    """One parsed field: the sorted allowed values and whether it was ``*``."""

    name: str
    raw: str
    values: tuple[int, ...]
    is_wildcard: bool

    def __contains__(self, value: object) -> bool:
        return value in self.values


def _parse_value(token: str, spec: _FieldSpec, raw: str) -> int:
    if not token:
        raise CronParseError(spec.name, raw, "empty value")
    lowered = token.lower()
    if spec.names is not None and lowered in spec.names:
        return spec.names[lowered]
    if not token.isascii() or not token.isdigit():
        raise CronParseError(spec.name, raw, f"{token!r} is not a number or known name")
    value = int(token)
    if not spec.low <= value <= spec.high:
        raise CronParseError(
            spec.name, raw, f"{value} is out of range {spec.low}-{spec.high}"
        )
    return value


def _parse_item(item: str, spec: _FieldSpec, raw: str) -> set[int]:
    if not item:
        raise CronParseError(spec.name, raw, "empty list item")
    if item.count("/") > 1:
        raise CronParseError(spec.name, raw, f"{item!r} has more than one step")
    base, slash, step_text = item.partition("/")
    step = 1
    if slash:
        if not step_text:
            raise CronParseError(spec.name, raw, f"{item!r} has an empty step")
        if not step_text.isascii() or not step_text.isdigit():
            raise CronParseError(spec.name, raw, f"step {step_text!r} is not a number")
        step = int(step_text)
        if step == 0:
            raise CronParseError(spec.name, raw, "step must be greater than zero")
    if base == "*":
        start, end = spec.low, spec.high
    elif "-" in base:
        if base.count("-") > 1:
            raise CronParseError(spec.name, raw, f"{base!r} is not a valid range")
        left, _, right = base.partition("-")
        start = _parse_value(left, spec, raw)
        end = _parse_value(right, spec, raw)
        if start > end:
            raise CronParseError(
                spec.name, raw, f"range start {start} is greater than end {end}"
            )
    else:
        start = _parse_value(base, spec, raw)
        end = spec.high if slash else start
    if step > spec.high - spec.low + 1 and start != end:
        raise CronParseError(
            spec.name, raw, f"step {step} exceeds the field span {spec.low}-{spec.high}"
        )
    return set(range(start, end + 1, step))


def _parse_field(raw: str, spec: _FieldSpec) -> CronField:
    values: set[int] = set()
    for item in raw.split(","):
        values |= _parse_item(item, spec, raw)
    if spec.name == "day_of_week" and 7 in values:
        values.discard(7)
        values.add(0)
    return CronField(spec.name, raw, tuple(sorted(values)), raw.startswith("*"))


@dataclass(frozen=True)
class CronExpression:
    """A parsed cron expression."""

    source: str
    minute: CronField
    hour: CronField
    day_of_month: CronField
    month: CronField
    day_of_week: CronField

    @property
    def fields(self) -> tuple[CronField, ...]:
        return (self.minute, self.hour, self.day_of_month, self.month, self.day_of_week)

    def matches_day(self, year: int, month: int, day: int) -> bool:
        """Whether the calendar date matches, using dom/dow union semantics."""
        if month not in self.month:
            return False
        # Python: Monday=0 .. Sunday=6; cron: Sunday=0 .. Saturday=6.
        cron_weekday = (calendar.weekday(year, month, day) + 1) % 7
        dom_ok = day in self.day_of_month
        dow_ok = cron_weekday in self.day_of_week
        if not self.day_of_month.is_wildcard and not self.day_of_week.is_wildcard:
            return dom_ok or dow_ok
        return dom_ok and dow_ok

    def matches(self, moment: datetime) -> bool:
        """Whether ``moment`` (converted to UTC, seconds ignored) is a fire time."""
        moment = _to_utc(moment)
        return (
            moment.minute in self.minute
            and moment.hour in self.hour
            and self.matches_day(moment.year, moment.month, moment.day)
        )

    def iter_fire_times(self, start: datetime, *, inclusive: bool = False) -> Iterator[datetime]:
        return iter_fire_times(self, start, inclusive=inclusive)

    def next_fire_times(
        self, start: datetime, count: int, *, inclusive: bool = False
    ) -> list[datetime]:
        return next_fire_times(self, start, count, inclusive=inclusive)


def _check_satisfiable(expr: CronExpression) -> None:
    # Only dom-restricted, dow-wildcard expressions can be impossible: a
    # restricted weekday always occurs in every month.
    if expr.day_of_week.is_wildcard and not expr.day_of_month.is_wildcard:
        smallest_day = expr.day_of_month.values[0]
        if all(smallest_day > calendar.monthrange(2000, m)[1] for m in expr.month.values):
            raise CronParseError(
                "day_of_month",
                expr.day_of_month.raw,
                f"no selected month has day {smallest_day}; expression never fires",
            )


def parse_cron(expression: str) -> CronExpression:
    """Parse a 5-field cron expression or alias, raising :class:`CronParseError`."""
    if not isinstance(expression, str):
        raise CronParseError("expression", repr(expression), "expression must be a string")
    source = expression.strip()
    if not source:
        raise CronParseError("expression", expression, "expression is empty")
    text = source
    if text.startswith("@"):
        alias = ALIASES.get(text.lower())
        if alias is None:
            raise CronParseError("expression", expression, f"unknown alias {text!r}")
        text = alias
    parts = text.split()
    if len(parts) != len(FIELD_SPECS):
        raise CronParseError(
            "expression",
            expression,
            f"expected {len(FIELD_SPECS)} fields, got {len(parts)}",
        )
    fields = [_parse_field(raw, spec) for raw, spec in zip(parts, FIELD_SPECS)]
    expr = CronExpression(source, *fields)
    _check_satisfiable(expr)
    return expr


def _to_utc(moment: datetime) -> datetime:
    if not isinstance(moment, datetime):
        raise TypeError(f"expected datetime, got {type(moment).__name__}")
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _first_at_least(values: tuple[int, ...], value: int) -> int | None:
    for candidate in values:
        if candidate >= value:
            return candidate
    return None


def iter_fire_times(
    expression: CronExpression | str, start: datetime, *, inclusive: bool = False
) -> Iterator[datetime]:
    """Yield fire times after ``start`` (or at it, if ``inclusive``) in UTC.

    Naive datetimes are taken to be UTC; aware ones are converted.  Yielded
    values are timezone-aware UTC datetimes with zero seconds.
    """
    expr = parse_cron(expression) if isinstance(expression, str) else expression
    moment = _to_utc(start)
    floored = moment.replace(second=0, microsecond=0)
    if inclusive and floored == moment:
        current = floored
    else:
        current = floored + timedelta(minutes=1)
    horizon_year = current.year + _SEARCH_HORIZON_YEARS
    while True:
        found = _next_from(expr, current, horizon_year)
        if found is None:
            return
        yield found
        current = found + timedelta(minutes=1)
        horizon_year = current.year + _SEARCH_HORIZON_YEARS


def _next_from(expr: CronExpression, current: datetime, horizon_year: int) -> datetime | None:
    tz = timezone.utc
    year, month, day = current.year, current.month, current.day
    hour, minute = current.hour, current.minute
    while year <= horizon_year:
        if month not in expr.month:
            nxt = _first_at_least(expr.month.values, month)
            if nxt is None:
                year, month = year + 1, expr.month.values[0]
                if year > 9999:
                    return None
            else:
                month = nxt
            day, hour, minute = 1, 0, 0
            continue
        days_in_month = calendar.monthrange(year, month)[1]
        if day > days_in_month or not expr.matches_day(year, month, day):
            day += 1
            hour = minute = 0
            if day > days_in_month:
                day = 1
                month += 1
                if month > 12:
                    year, month = year + 1, 1
                    if year > 9999:
                        return None
            continue
        nxt_hour = _first_at_least(expr.hour.values, hour)
        if nxt_hour is None:
            day += 1
            hour = minute = 0
            continue
        if nxt_hour != hour:
            hour, minute = nxt_hour, 0
        nxt_minute = _first_at_least(expr.minute.values, minute)
        if nxt_minute is None:
            hour += 1
            minute = 0
            if hour > 23:
                day += 1
                hour = 0
            continue
        return datetime(year, month, day, hour, nxt_minute, tzinfo=tz)
    return None


def next_fire_times(
    expression: CronExpression | str,
    start: datetime,
    count: int,
    *,
    inclusive: bool = False,
) -> list[datetime]:
    """Return the next ``count`` fire times after ``start`` (UTC, deterministic)."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError(f"count must be a non-negative integer, got {count!r}")
    result: list[datetime] = []
    if count == 0:
        return result
    for fire in iter_fire_times(expression, start, inclusive=inclusive):
        result.append(fire)
        if len(result) == count:
            break
    return result
