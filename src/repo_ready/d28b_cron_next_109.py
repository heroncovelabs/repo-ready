"""Evaluate standard 5-field cron expressions to next-fire UTC timestamps.

``parse_cron`` turns an expression such as ``"*/15 9-17 * * MON-FRI"`` into a
:class:`CronSchedule`; ``next_fire`` returns the first matching minute strictly
after a given instant and ``next_fires`` returns several in ascending order.

Fields are ``minute hour day-of-month month day-of-week`` and support ``*``,
single values, ``a-b`` ranges, ``/step`` suffixes, comma lists and English
month/day names (``JAN``-``DEC``, ``SUN``-``SAT``, case-insensitive).  Day of
week accepts ``0``-``7`` with both ``0`` and ``7`` meaning Sunday.  Following
classic cron, when both day fields are restricted (neither starts with ``*``)
a day matches if *either* field matches; otherwise both must match.

All arithmetic is done in UTC on whole minutes, so identical input always
yields identical output.  Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

__all__ = [
    "MAX_FIRES",
    "CronSchedule",
    "next_fire",
    "next_fires",
    "parse_cron",
]

MAX_FIRES = 1000
# Feb 29 can be 8 years away (e.g. 2096 -> 2104), so 9 years covers any
# satisfiable schedule; anything beyond that never fires.
_SEARCH_YEARS = 9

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
_DAYS_IN_MONTH = (31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    low: int
    high: int
    names: dict[str, int]


_FIELDS = (
    _FieldSpec("minute", 0, 59, {}),
    _FieldSpec("hour", 0, 23, {}),
    _FieldSpec("day-of-month", 1, 31, {}),
    _FieldSpec("month", 1, 12, _MONTH_NAMES),
    _FieldSpec("day-of-week", 0, 7, _DOW_NAMES),
)


@dataclass(frozen=True)
class CronSchedule:
    """A parsed cron expression; each field holds its sorted allowed values."""

    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days_of_month: tuple[int, ...]
    months: tuple[int, ...]
    days_of_week: tuple[int, ...]
    dom_restricted: bool
    dow_restricted: bool

    def matches_day(self, moment: datetime) -> bool:
        """Return whether the calendar day of ``moment`` satisfies the day fields."""
        dom_ok = moment.day in self.days_of_month
        dow_ok = (moment.isoweekday() % 7) in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok

    def matches(self, moment: datetime) -> bool:
        """Return whether ``moment`` (minute precision) is a fire time."""
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and moment.month in self.months
            and self.matches_day(moment)
        )


def _parse_value(token: str, spec: _FieldSpec) -> int:
    upper = token.upper()
    if upper in spec.names:
        return spec.names[upper]
    if not token.isascii() or not token.isdigit():
        raise ValueError(f"invalid {spec.name} value {token!r}")
    value = int(token)
    if not spec.low <= value <= spec.high:
        raise ValueError(f"{spec.name} value {value} out of range {spec.low}-{spec.high}")
    return value


def _parse_field(field: str, spec: _FieldSpec) -> frozenset[int]:
    values: set[int] = set()
    for part in field.split(","):
        if not part:
            raise ValueError(f"empty list item in {spec.name} field {field!r}")
        base, sep, step_text = part.partition("/")
        if sep:
            if not step_text.isascii() or not step_text.isdigit():
                raise ValueError(f"invalid {spec.name} step {step_text!r}")
            step = int(step_text)
            if step == 0:
                raise ValueError(f"{spec.name} step must be positive")
        else:
            step = 1
        if base == "*":
            start, stop = spec.low, spec.high
        elif "-" in base:
            start_text, _, stop_text = base.partition("-")
            start = _parse_value(start_text, spec)
            stop = _parse_value(stop_text, spec)
            if start > stop:
                raise ValueError(f"{spec.name} range {base!r} is reversed")
        else:
            start = _parse_value(base, spec)
            stop = spec.high if sep else start
        values.update(range(start, stop + 1, step))
    return frozenset(values)


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron expression, raising ``ValueError`` if malformed."""
    if not isinstance(expression, str):
        raise TypeError("cron expression must be a string")
    fields = expression.split()
    if len(fields) != len(_FIELDS):
        raise ValueError(f"cron expression must have 5 fields, got {len(fields)}")
    minutes, hours, doms, months, dows = (
        _parse_field(field, spec) for field, spec in zip(fields, _FIELDS)
    )
    dom_restricted = not fields[2].startswith("*")
    dow_restricted = not fields[4].startswith("*")
    # Unless the day-of-week field can rescue it, some selected day of month
    # must exist in some selected month (``0 0 30 2 *`` never fires).
    day_exists = any(day <= _DAYS_IN_MONTH[month - 1] for month in months for day in doms)
    if not day_exists and not (dom_restricted and dow_restricted):
        raise ValueError(f"cron expression {expression!r} can never fire")
    return CronSchedule(
        minutes=tuple(sorted(minutes)),
        hours=tuple(sorted(hours)),
        days_of_month=tuple(sorted(doms)),
        months=tuple(sorted(months)),
        days_of_week=tuple(sorted({day % 7 for day in dows})),
        dom_restricted=dom_restricted,
        dow_restricted=dow_restricted,
    )


def _coerce(schedule: CronSchedule | str) -> CronSchedule:
    if isinstance(schedule, CronSchedule):
        return schedule
    return parse_cron(schedule)


def next_fire(schedule: CronSchedule | str, after: datetime) -> datetime:
    """Return the first fire time strictly after ``after`` as an aware UTC datetime.

    ``after`` must be timezone-aware; it is converted to UTC first.
    """
    cron = _coerce(schedule)
    if not isinstance(after, datetime):
        raise TypeError("after must be a datetime")
    if after.tzinfo is None or after.utcoffset() is None:
        raise ValueError("after must be timezone-aware")
    start = after.astimezone(timezone.utc).replace(second=0, microsecond=0)
    try:
        moment = start + timedelta(minutes=1)
        limit_year = moment.year + _SEARCH_YEARS
        while moment.year <= limit_year:
            if moment.month not in cron.months:
                carry, month = divmod(moment.month, 12)
                moment = moment.replace(
                    year=moment.year + carry, month=month + 1, day=1, hour=0, minute=0
                )
            elif not cron.matches_day(moment):
                moment = (moment + timedelta(days=1)).replace(hour=0, minute=0)
            elif moment.hour not in cron.hours:
                moment = (moment + timedelta(hours=1)).replace(minute=0)
            elif moment.minute not in cron.minutes:
                moment += timedelta(minutes=1)
            else:
                return moment
    except (OverflowError, ValueError):
        raise ValueError("no fire time before the maximum representable datetime") from None
    raise ValueError("cron expression never fires")


def next_fires(schedule: CronSchedule | str, after: datetime, count: int) -> list[datetime]:
    """Return the next ``count`` fire times after ``after`` in ascending order."""
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError("count must be an int")
    if not 0 <= count <= MAX_FIRES:
        raise ValueError(f"count must be between 0 and {MAX_FIRES}")
    cron = _coerce(schedule)
    fires: list[datetime] = []
    moment = after
    for _ in range(count):
        moment = next_fire(cron, moment)
        fires.append(moment)
    return fires
