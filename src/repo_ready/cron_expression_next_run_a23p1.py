"""Parse standard 5-field cron expressions and compute the next UTC run time.

Supported syntax per field: ``*``, single values, ranges (``a-b``), steps
(``*/n``, ``a-b/n``, ``a/n``) and comma-separated lists of those. Months accept
``JAN``-``DEC`` and days of week accept ``SUN``-``SAT`` (case-insensitive);
day-of-week ``7`` is an alias for Sunday.

Day matching follows Vixie cron: when both day-of-month and day-of-week are
restricted (their field does not start with ``*``), a day matches if either
field matches; otherwise both must match.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone

__all__ = ["CronExpression", "CronParseError", "next_run", "parse_cron"]

# Any satisfiable expression matches within 8 years (Feb 29 across a
# non-leap century year), so a wider horizon means "never matches".
_SEARCH_YEARS = 10

_MONTH_NAMES = {
    name: index
    for index, name in enumerate(
        ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"),
        start=1,
    )
}
_DOW_NAMES = {
    name: index
    for index, name in enumerate(("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"))
}


class CronParseError(ValueError):
    """Raised when a cron expression is malformed."""


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
    aliases: dict[str, int]


_FIELDS = (
    _FieldSpec("minute", 0, 59, {}),
    _FieldSpec("hour", 0, 23, {}),
    _FieldSpec("day-of-month", 1, 31, {}),
    _FieldSpec("month", 1, 12, _MONTH_NAMES),
    _FieldSpec("day-of-week", 0, 7, _DOW_NAMES),
)


@dataclass(frozen=True)
class CronExpression:
    """A parsed cron expression with sorted allowed values per field."""

    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days_of_month: tuple[int, ...]
    months: tuple[int, ...]
    days_of_week: tuple[int, ...]
    dom_restricted: bool
    dow_restricted: bool

    def matches_day(self, day: date) -> bool:
        """Return True if ``day`` satisfies the month and day fields."""
        if day.month not in self.months:
            return False
        dom_ok = day.day in self.days_of_month
        dow_ok = (day.weekday() + 1) % 7 in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok


def _parse_value(token: str, spec: _FieldSpec) -> int:
    alias = spec.aliases.get(token.upper())
    if alias is not None:
        return alias
    if not (token.isascii() and token.isdigit()):
        raise CronParseError(f"invalid {spec.name} value: {token!r}")
    value = int(token)
    if not spec.low <= value <= spec.high:
        raise CronParseError(
            f"{spec.name} value {value} out of range {spec.low}-{spec.high}"
        )
    return value


def _parse_part(part: str, spec: _FieldSpec) -> set[int]:
    base, slash, step_text = part.partition("/")
    step = 1
    if slash:
        if not (step_text.isascii() and step_text.isdigit()) or int(step_text) == 0:
            raise CronParseError(f"invalid {spec.name} step: {step_text!r}")
        step = int(step_text)

    if base == "*":
        low, high = spec.low, spec.high
    elif "-" in base:
        start_text, _, end_text = base.partition("-")
        low, high = _parse_value(start_text, spec), _parse_value(end_text, spec)
        if low > high:
            raise CronParseError(f"invalid {spec.name} range: {base!r}")
    else:
        low = _parse_value(base, spec)
        high = spec.high if slash else low
    return set(range(low, high + 1, step))


def _parse_field(text: str, spec: _FieldSpec) -> tuple[int, ...]:
    values: set[int] = set()
    for part in text.split(","):
        if not part:
            raise CronParseError(f"empty element in {spec.name} field: {text!r}")
        values |= _parse_part(part, spec)
    return tuple(sorted(values))


def parse_cron(expression: str) -> CronExpression:
    """Parse a 5-field cron expression (minute hour day-of-month month day-of-week)."""
    if not isinstance(expression, str):
        raise TypeError(f"cron expression must be a str, got {type(expression).__name__}")
    fields = expression.split()
    if len(fields) != len(_FIELDS):
        raise CronParseError(
            f"expected {len(_FIELDS)} fields, got {len(fields)}: {expression!r}"
        )
    minutes, hours, doms, months, dows = (
        _parse_field(text, spec) for text, spec in zip(fields, _FIELDS)
    )
    return CronExpression(
        minutes=minutes,
        hours=hours,
        days_of_month=doms,
        months=months,
        days_of_week=tuple(sorted({0 if dow == 7 else dow for dow in dows})),
        dom_restricted=not fields[2].startswith("*"),
        dow_restricted=not fields[4].startswith("*"),
    )


def _first_time(cron: CronExpression, earliest: time) -> time | None:
    for hour in cron.hours:
        if hour < earliest.hour:
            continue
        for minute in cron.minutes:
            if hour == earliest.hour and minute < earliest.minute:
                continue
            return time(hour, minute)
    return None


def _next_month_start(day: date) -> date:
    return date(day.year + day.month // 12, day.month % 12 + 1, 1)


def next_run(expression: str | CronExpression, after: datetime) -> datetime:
    """Return the first matching UTC minute strictly after ``after``.

    ``after`` must be timezone-aware; it is converted to UTC before matching.
    Raises ``CronParseError`` for malformed expressions and ``ValueError`` when
    the expression can never match (e.g. ``0 0 30 2 *``).
    """
    cron = expression if isinstance(expression, CronExpression) else parse_cron(expression)
    if not isinstance(after, datetime):
        raise TypeError(f"after must be a datetime, got {type(after).__name__}")
    if after.tzinfo is None or after.utcoffset() is None:
        raise ValueError("after must be a timezone-aware datetime")

    try:
        start = after.astimezone(timezone.utc).replace(second=0, microsecond=0)
        start += timedelta(minutes=1)
        day = start.date()
        limit = date(start.year + _SEARCH_YEARS, 1, 1)
        while day < limit:
            if day.month not in cron.months:
                day = _next_month_start(day)
                continue
            if cron.matches_day(day):
                earliest = start.time() if day == start.date() else time(0, 0)
                found = _first_time(cron, earliest)
                if found is not None:
                    return datetime.combine(day, found, tzinfo=timezone.utc)
            day += timedelta(days=1)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"no run time found after {after.isoformat()}") from exc
    raise ValueError(f"cron expression never matches: {expression!r}")
