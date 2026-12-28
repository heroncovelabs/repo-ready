"""Deterministic next-fire evaluation for standard 5-field cron expressions.

Variant d28b-149. Stdlib only.

Supported syntax per field: ``*``, ``N``, ``A-B``, ``*/S``, ``A-B/S``, ``N/S``
and comma-separated lists of those. Month (``JAN``-``DEC``) and weekday
(``SUN``-``SAT``) names are accepted case-insensitively; weekday ``7`` is an
alias for Sunday. As in Vixie cron, when both day-of-month and day-of-week are
restricted (do not start with ``*``) a day matches if *either* field matches.

All results are timezone-aware UTC datetimes, strictly later than the
reference instant, with second and microsecond set to zero.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

__all__ = [
    "CronError",
    "CronField",
    "CronSchedule",
    "FIELD_SPECS",
    "SEARCH_HORIZON_DAYS",
    "next_fire",
    "next_fires",
    "parse_cron",
]

# Long enough to reach Feb 29 across a skipped century leap year (e.g. 2096 -> 2104).
SEARCH_HORIZON_DAYS = 366 * 8 + 1

_MONTH_NAMES = {
    name: index
    for index, name in enumerate(
        ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"),
        start=1,
    )
}
_WEEKDAY_NAMES = {
    name: index for index, name in enumerate(("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"))
}


class CronError(ValueError):
    """Raised for malformed cron expressions or unsatisfiable schedules."""


@dataclass(frozen=True)
class CronField:
    """Static description of one cron field position."""

    name: str
    minimum: int
    maximum: int
    aliases: tuple[tuple[str, int], ...] = ()


FIELD_SPECS: tuple[CronField, ...] = (
    CronField("minute", 0, 59),
    CronField("hour", 0, 23),
    CronField("day_of_month", 1, 31),
    CronField("month", 1, 12, tuple(_MONTH_NAMES.items())),
    CronField("day_of_week", 0, 7, tuple(_WEEKDAY_NAMES.items())),
)


@dataclass(frozen=True)
class CronSchedule:
    """A parsed cron expression; every value tuple is sorted and de-duplicated."""

    expression: str
    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days_of_month: tuple[int, ...]
    months: tuple[int, ...]
    days_of_week: tuple[int, ...]
    day_of_month_restricted: bool
    day_of_week_restricted: bool

    def matches_day(self, day: date) -> bool:
        """Return True if the schedule may fire at some time on ``day``."""
        if day.month not in self.months:
            return False
        dom_match = day.day in self.days_of_month
        dow_match = day.isoweekday() % 7 in self.days_of_week
        if self.day_of_month_restricted and self.day_of_week_restricted:
            return dom_match or dow_match
        return dom_match and dow_match

    def matches(self, moment: datetime) -> bool:
        """Return True if the schedule fires at the minute containing ``moment``."""
        utc = _to_utc(moment)
        return (
            utc.minute in self.minutes
            and utc.hour in self.hours
            and self.matches_day(utc.date())
        )


def _parse_number(token: str, spec: CronField) -> int:
    alias = dict(spec.aliases).get(token.upper())
    if alias is not None:
        return alias
    if not token.isascii() or not token.isdigit():
        raise CronError(f"{spec.name}: invalid value {token!r}")
    value = int(token)
    if not spec.minimum <= value <= spec.maximum:
        raise CronError(
            f"{spec.name}: value {value} out of range {spec.minimum}-{spec.maximum}"
        )
    return value


def _parse_step(token: str, spec: CronField) -> int:
    if not token.isascii() or not token.isdigit() or int(token) == 0:
        raise CronError(f"{spec.name}: step must be a positive integer, got {token!r}")
    return int(token)


def _parse_item(item: str, spec: CronField) -> set[int]:
    if not item:
        raise CronError(f"{spec.name}: empty list element")
    base, slash, step_text = item.partition("/")
    step = _parse_step(step_text, spec) if slash else 1
    if base == "*":
        low, high = spec.minimum, spec.maximum
    elif "-" in base:
        low_text, _, high_text = base.partition("-")
        low, high = _parse_number(low_text, spec), _parse_number(high_text, spec)
        if low > high:
            raise CronError(f"{spec.name}: range {base!r} is reversed")
    else:
        low = _parse_number(base, spec)
        high = spec.maximum if slash else low
    return set(range(low, high + 1, step))


def _parse_field(text: str, spec: CronField) -> tuple[int, ...]:
    values: set[int] = set()
    for item in text.split(","):
        values |= _parse_item(item, spec)
    if spec.name == "day_of_week" and 7 in values:
        values = (values - {7}) | {0}
    return tuple(sorted(values))


def parse_cron(expression: str) -> CronSchedule:
    """Parse a standard 5-field cron expression into a :class:`CronSchedule`."""
    if not isinstance(expression, str):
        raise TypeError(f"expression must be a str, got {type(expression).__name__}")
    fields = expression.split()
    if not fields:
        raise CronError("expression is empty")
    if len(fields) != len(FIELD_SPECS):
        raise CronError(f"expected {len(FIELD_SPECS)} fields, got {len(fields)}")
    minutes, hours, days_of_month, months, days_of_week = (
        _parse_field(text, spec) for text, spec in zip(fields, FIELD_SPECS)
    )
    return CronSchedule(
        expression=" ".join(fields),
        minutes=minutes,
        hours=hours,
        days_of_month=days_of_month,
        months=months,
        days_of_week=days_of_week,
        day_of_month_restricted=not fields[2].startswith("*"),
        day_of_week_restricted=not fields[4].startswith("*"),
    )


def _to_utc(moment: datetime) -> datetime:
    if not isinstance(moment, datetime):
        raise TypeError(f"expected a datetime, got {type(moment).__name__}")
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("datetime must be timezone-aware")
    return moment.astimezone(timezone.utc)


def _coerce(schedule: CronSchedule | str) -> CronSchedule:
    return schedule if isinstance(schedule, CronSchedule) else parse_cron(schedule)


def next_fire(schedule: CronSchedule | str, after: datetime) -> datetime:
    """Return the first UTC fire time strictly after ``after``.

    Raises :class:`CronError` if nothing fires within ``SEARCH_HORIZON_DAYS``
    (e.g. ``0 0 30 2 *``) or the search runs past ``datetime.max``.
    """
    cron = _coerce(schedule)
    try:
        start = _to_utc(after).replace(second=0, microsecond=0) + timedelta(minutes=1)
    except OverflowError:
        raise CronError("no fire time representable after the given instant") from None
    day = start.date()
    for _ in range(SEARCH_HORIZON_DAYS):
        if cron.matches_day(day):
            earliest = (start.hour, start.minute) if day == start.date() else (0, 0)
            for hour in cron.hours:
                for minute in cron.minutes:
                    if (hour, minute) >= earliest:
                        return datetime(
                            day.year, day.month, day.day, hour, minute, tzinfo=timezone.utc
                        )
        try:
            day += timedelta(days=1)
        except OverflowError:
            break
    raise CronError(f"no fire time found for {cron.expression!r} within the search horizon")


def next_fires(schedule: CronSchedule | str, after: datetime, count: int) -> tuple[datetime, ...]:
    """Return the next ``count`` fire times after ``after`` in ascending order."""
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError(f"count must be an int, got {type(count).__name__}")
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")
    cron = _coerce(schedule)
    _to_utc(after)
    results: list[datetime] = []
    current = after
    for _ in range(count):
        current = next_fire(cron, current)
        results.append(current)
    return tuple(results)
