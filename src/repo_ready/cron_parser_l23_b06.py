"""Strict 5-field cron expression parser and fire-time iterator (stdlib only).

An expression has exactly five whitespace-separated fields::

    minute  hour  day-of-month  month  day-of-week
    0-59    0-23  1-31          1-12   0-7 (0 and 7 are Sunday)

Each field is a comma-separated list of items.  An item is ``*``, a single
value or an inclusive ``start-end`` range, optionally followed by ``/step``.
A single value with a step (``5/15``) runs from that value to the field
maximum.  Months accept ``JAN``-``DEC`` and weekdays ``SUN``-``SAT``
(case-insensitive), including inside ranges.

Day matching follows standard (Vixie) cron semantics: when both the
day-of-month and day-of-week fields are restricted (do not start with ``*``)
a day matches if *either* field matches; otherwise both must match.

Fire times are computed over UTC datetimes.  Naive datetimes are interpreted
as UTC and aware datetimes are converted to UTC; results are always aware UTC
datetimes with zero seconds.
"""

from __future__ import annotations

import calendar
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from itertools import islice

MONTH_NAMES = {name.upper(): index for index, name in enumerate(calendar.month_abbr) if name}
WEEKDAY_NAMES = {"SUN": 0, "MON": 1, "TUE": 2, "WED": 3, "THU": 4, "FRI": 5, "SAT": 6}

# Upper bound on consecutive days scanned without a fire time.  Any schedule
# accepted by the parser fires at least once every eight years (Feb 29 across
# a skipped century leap year), so this is purely a safety net.
_SEARCH_HORIZON_DAYS = 366 * 9

# Longest possible length of each month (February counts its leap day).
_MAX_MONTH_DAYS = {month: calendar.monthrange(2000, month)[1] for month in range(1, 13)}


class CronParseError(ValueError):
    """Structured error raised for an invalid cron expression.

    ``field`` names the offending field (or ``"expression"`` for structural
    problems), ``token`` is the offending text and ``reason`` is a short
    machine-friendly description.
    """

    def __init__(self, field: str, token: str, reason: str) -> None:
        self.field = field
        self.token = token
        self.reason = reason
        super().__init__(f"{field}: {reason} ({token!r})")


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    minimum: int
    maximum: int
    names: dict[str, int]


_FIELDS = (
    _FieldSpec("minute", 0, 59, {}),
    _FieldSpec("hour", 0, 23, {}),
    _FieldSpec("day_of_month", 1, 31, {}),
    _FieldSpec("month", 1, 12, MONTH_NAMES),
    _FieldSpec("day_of_week", 0, 7, WEEKDAY_NAMES),
)


@dataclass(frozen=True)
class CronExpression:
    """A parsed cron expression; value tuples are sorted and de-duplicated.

    ``days_of_week`` uses 0 for Sunday (a ``7`` in the source is folded to 0).
    """

    source: str
    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    days_of_month: tuple[int, ...]
    months: tuple[int, ...]
    days_of_week: tuple[int, ...]
    dom_restricted: bool
    dow_restricted: bool

    def matches_date(self, day: date) -> bool:
        """Return whether the schedule fires at some time on ``day``."""
        if day.month not in self.months:
            return False
        dom_match = day.day in self.days_of_month
        dow_match = day.isoweekday() % 7 in self.days_of_week
        if self.dom_restricted and self.dow_restricted:
            return dom_match or dow_match
        return dom_match and dow_match

    def matches(self, moment: datetime) -> bool:
        """Return whether the schedule fires at the minute containing ``moment``."""
        moment = ensure_utc(moment)
        return (
            moment.minute in self.minutes
            and moment.hour in self.hours
            and self.matches_date(moment.date())
        )


def ensure_utc(moment: datetime) -> datetime:
    """Return ``moment`` as an aware UTC datetime (naive values are taken as UTC)."""
    if not isinstance(moment, datetime):
        raise TypeError("expected a datetime")
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def parse_cron(expression: str) -> CronExpression:
    """Parse a strict 5-field cron ``expression`` or raise :class:`CronParseError`."""
    if not isinstance(expression, str):
        raise CronParseError("expression", repr(expression), "expression must be a string")
    parts = expression.split()
    if len(parts) != len(_FIELDS):
        raise CronParseError(
            "expression", expression, f"expected {len(_FIELDS)} fields, got {len(parts)}"
        )
    minutes, hours, doms, months, dows = (
        _parse_field(text, spec) for text, spec in zip(parts, _FIELDS)
    )
    dows = frozenset(value % 7 for value in dows)
    schedule = CronExpression(
        source=" ".join(parts),
        minutes=tuple(sorted(minutes)),
        hours=tuple(sorted(hours)),
        days_of_month=tuple(sorted(doms)),
        months=tuple(sorted(months)),
        days_of_week=tuple(sorted(dows)),
        dom_restricted=not parts[2].startswith("*"),
        dow_restricted=not parts[4].startswith("*"),
    )
    _check_reachable(schedule, parts[2])
    return schedule


def iter_fire_times(schedule: CronExpression | str, after: datetime) -> Iterator[datetime]:
    """Yield fire times strictly after ``after`` in ascending order, indefinitely."""
    if isinstance(schedule, str):
        schedule = parse_cron(schedule)
    current = ensure_utc(after).replace(second=0, microsecond=0) + timedelta(minutes=1)
    day = current.date()
    floor = (current.hour, current.minute)
    idle_days = 0
    while True:
        if schedule.matches_date(day):
            for hour in schedule.hours:
                for minute in schedule.minutes:
                    if (hour, minute) >= floor:
                        idle_days = 0
                        yield datetime(
                            day.year, day.month, day.day, hour, minute, tzinfo=timezone.utc
                        )
        idle_days += 1
        if idle_days > _SEARCH_HORIZON_DAYS:
            raise RuntimeError("schedule produced no fire time within the search horizon")
        day += timedelta(days=1)
        floor = (0, 0)


def next_fire_times(
    schedule: CronExpression | str, after: datetime, count: int
) -> list[datetime]:
    """Return the next ``count`` fire times strictly after ``after``."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("count must be a non-negative integer")
    return list(islice(iter_fire_times(schedule, after), count))


def _parse_field(text: str, spec: _FieldSpec) -> frozenset[int]:
    values: set[int] = set()
    for item in text.split(","):
        if not item:
            raise CronParseError(spec.name, text, "empty list item")
        values.update(_parse_item(item, spec))
    return frozenset(values)


def _parse_item(item: str, spec: _FieldSpec) -> range:
    base, slash, step_text = item.partition("/")
    step = 1
    if slash:
        if not _is_number(step_text):
            raise CronParseError(spec.name, item, "step must be a positive integer")
        step = int(step_text)
        if step == 0:
            raise CronParseError(spec.name, item, "step must not be zero")
    if base == "*":
        start, end = spec.minimum, spec.maximum
    elif "-" in base:
        start_text, _, end_text = base.partition("-")
        start = _parse_value(start_text, spec, item)
        end = _parse_value(end_text, spec, item)
        if start > end:
            raise CronParseError(spec.name, item, "range start exceeds range end")
    else:
        start = _parse_value(base, spec, item)
        end = spec.maximum if slash else start
    return range(start, end + 1, step)


def _parse_value(text: str, spec: _FieldSpec, item: str) -> int:
    if _is_number(text):
        value = int(text)
    elif text.upper() in spec.names:
        value = spec.names[text.upper()]
    else:
        raise CronParseError(spec.name, item, "malformed value")
    if not spec.minimum <= value <= spec.maximum:
        raise CronParseError(
            spec.name, item, f"value out of range {spec.minimum}-{spec.maximum}"
        )
    return value


def _is_number(text: str) -> bool:
    return text.isascii() and text.isdigit()


def _check_reachable(schedule: CronExpression, dom_text: str) -> None:
    """Reject day-of-month/month combinations that can never occur."""
    if schedule.dow_restricted and schedule.dom_restricted:
        return
    if any(
        day <= _MAX_MONTH_DAYS[month]
        for month in schedule.months
        for day in schedule.days_of_month
    ):
        return
    raise CronParseError("day_of_month", dom_text, "day never occurs in the selected months")
