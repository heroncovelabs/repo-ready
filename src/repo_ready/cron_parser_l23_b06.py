"""Strict 5-field cron expression parser and deterministic fire-time iterator.

An expression has exactly five whitespace-separated fields::

    minute  hour  day-of-month  month  day-of-week
    0-59    0-23  1-31          1-12   0-7 (0 and 7 are Sunday)

Each field is a comma-separated list of items.  An item is ``*``, a single
value ``a``, a range ``a-b``, or a stepped ``*/n`` / ``a-b/n``.  Months accept
``JAN``-``DEC`` and weekdays ``SUN``-``SAT`` (case-insensitive), including
inside ranges such as ``MON-FRI``.  Anything else, reversed ranges, values out
of bounds and zero steps raise :class:`CronParseError` naming the offending
field.

Day matching follows the classic Vixie cron rule: when both day-of-month and
day-of-week are restricted (neither starts with ``*``), a day matches if
*either* field matches; otherwise both must match.

All times are UTC.  Naive datetimes are interpreted as UTC and aware ones are
converted to UTC; returned datetimes are aware UTC values with zero seconds.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

FIELD_NAMES = ("minute", "hour", "day_of_month", "month", "day_of_week")

MONTH_NAMES = {
    name: number
    for number, name in enumerate(
        ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"),
        start=1,
    )
}
WEEKDAY_NAMES = {
    name: number for number, name in enumerate(("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"))
}

# Longest gap between fires of any satisfiable expression is Feb 29 across a
# skipped century leap year (eight years); allow some headroom beyond that.
SEARCH_HORIZON = timedelta(days=366 * 10)


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
    names: dict[str, int]


_SPECS = (
    _FieldSpec("minute", 0, 59, {}),
    _FieldSpec("hour", 0, 23, {}),
    _FieldSpec("day_of_month", 1, 31, {}),
    _FieldSpec("month", 1, 12, MONTH_NAMES),
    _FieldSpec("day_of_week", 0, 7, WEEKDAY_NAMES),
)


class CronParseError(ValueError):
    """Structured parse failure carrying the field, its text and the reason."""

    def __init__(self, field: str, value: str, reason: str) -> None:
        super().__init__(f"{field}: {reason} ({value!r})")
        self.field = field
        self.value = value
        self.reason = reason


@dataclass(frozen=True)
class CronExpression:
    """A parsed cron expression with the expanded value set of every field."""

    source: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_restricted: bool
    dow_restricted: bool

    def matches_day(self, moment: datetime) -> bool:
        """Return whether the calendar day of ``moment`` satisfies the day fields."""
        if moment.month not in self.months:
            return False
        dom_ok = moment.day in self.days_of_month
        dow_ok = (moment.weekday() + 1) % 7 in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok

    def matches(self, moment: datetime) -> bool:
        """Return whether the expression fires at the minute containing ``moment``."""
        moment = to_utc(moment)
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and self.matches_day(moment)
        )


def to_utc(moment: datetime) -> datetime:
    """Return ``moment`` as an aware UTC datetime (naive input is taken as UTC)."""
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _is_number(text: str) -> bool:
    return text.isascii() and text.isdigit()


def _parse_value(text: str, spec: _FieldSpec, field_text: str) -> int:
    upper = text.upper()
    if upper in spec.names:
        return spec.names[upper]
    if not _is_number(text):
        raise CronParseError(spec.name, field_text, f"invalid value {text!r}")
    value = int(text)
    if not spec.low <= value <= spec.high:
        raise CronParseError(
            spec.name, field_text, f"value {value} outside {spec.low}-{spec.high}"
        )
    return value


def _parse_item(item: str, spec: _FieldSpec, field_text: str) -> set[int]:
    if not item:
        raise CronParseError(spec.name, field_text, "empty list item")
    base, slash, step_text = item.partition("/")
    step = 1
    if slash:
        if not _is_number(step_text):
            raise CronParseError(spec.name, field_text, f"invalid step {step_text!r}")
        step = int(step_text)
        if step == 0:
            raise CronParseError(spec.name, field_text, "step must be positive")
    if base == "*":
        low, high = spec.low, spec.high
    elif "-" in base:
        start_text, _, end_text = base.partition("-")
        low = _parse_value(start_text, spec, field_text)
        high = _parse_value(end_text, spec, field_text)
        if low > high:
            raise CronParseError(spec.name, field_text, f"reversed range {low}-{high}")
    elif slash:
        raise CronParseError(spec.name, field_text, "step requires '*' or a range")
    else:
        low = high = _parse_value(base, spec, field_text)
    return set(range(low, high + 1, step))


def _parse_field(field_text: str, spec: _FieldSpec) -> frozenset[int]:
    values: set[int] = set()
    for item in field_text.split(","):
        values |= _parse_item(item, spec, field_text)
    if spec.name == "day_of_week" and 7 in values:
        values = (values - {7}) | {0}
    return frozenset(values)


def parse_cron(expression: str) -> CronExpression:
    """Parse a 5-field cron expression or raise :class:`CronParseError`."""
    if not isinstance(expression, str):
        raise CronParseError("expression", repr(expression), "expression must be a string")
    fields = expression.split()
    if len(fields) != len(_SPECS):
        raise CronParseError(
            "expression", expression, f"expected 5 fields, got {len(fields)}"
        )
    minutes, hours, doms, months, dows = (
        _parse_field(text, spec) for text, spec in zip(fields, _SPECS)
    )
    return CronExpression(
        source=expression,
        minutes=minutes,
        hours=hours,
        days_of_month=doms,
        months=months,
        days_of_week=dows,
        dom_restricted=not fields[2].startswith("*"),
        dow_restricted=not fields[4].startswith("*"),
    )


def _next_at_or_after(expr: CronExpression, moment: datetime, limit: datetime) -> datetime | None:
    """Return the first fire time ``>= moment`` (minute-aligned) and ``< limit``."""
    current = moment
    while current < limit:
        if current.month not in expr.months:
            year, month = divmod(current.year * 12 + current.month, 12)
            current = current.replace(year=year, month=month + 1, day=1, hour=0, minute=0)
        elif not expr.matches_day(current):
            current = current.replace(hour=0, minute=0) + timedelta(days=1)
        elif current.hour not in expr.hours:
            current = current.replace(minute=0) + timedelta(hours=1)
        elif current.minute not in expr.minutes:
            current += timedelta(minutes=1)
        else:
            return current
    return None


def _coerce(expression: CronExpression | str) -> CronExpression:
    return parse_cron(expression) if isinstance(expression, str) else expression


def iter_fire_times(
    expression: CronExpression | str, start: datetime, end: datetime
) -> Iterator[datetime]:
    """Yield every fire time in the half-open UTC interval ``[start, end)``."""
    expr = _coerce(expression)
    start, end = to_utc(start), to_utc(end)
    current = start.replace(second=0, microsecond=0)
    if current < start:
        current += timedelta(minutes=1)
    while (fire := _next_at_or_after(expr, current, end)) is not None:
        yield fire
        current = fire + timedelta(minutes=1)


def next_fire_times(
    expression: CronExpression | str, after: datetime, count: int
) -> list[datetime]:
    """Return the next ``count`` fire times strictly after ``after``.

    Raises ``ValueError`` if ``count`` is negative or the expression can never
    fire (for example ``0 0 30 2 *``).
    """
    if count < 0:
        raise ValueError("count must be non-negative")
    expr = _coerce(expression)
    current = to_utc(after).replace(second=0, microsecond=0) + timedelta(minutes=1)
    fires: list[datetime] = []
    while len(fires) < count:
        fire = _next_at_or_after(expr, current, current + SEARCH_HORIZON)
        if fire is None:
            raise ValueError(f"cron expression {expr.source!r} never fires")
        fires.append(fire)
        current = fire + timedelta(minutes=1)
    return fires
