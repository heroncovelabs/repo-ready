"""Deterministic parsing of 5-field cron expressions and next-run computation.

The fields are, in order::

    minute (0-59)  hour (0-23)  day-of-month (1-31)  month (1-12)  day-of-week (0-7)

Each field is a comma-separated list of ``*``, a value, a range ``a-b``, or a
stepped form ``*/n`` or ``a-b/n``.  Month and day-of-week also accept
case-insensitive three-letter English names (``JAN``, ``MON``).  Both ``0`` and
``7`` mean Sunday.  Ranges must be ascending, so write ``FRI-SAT,SUN`` rather
than ``FRI-SUN`` (or use ``5-7``).

Day matching follows Vixie cron: when neither day field begins with ``*``, a day
matches if *either* field matches; otherwise it must match *both*.

All computation is in UTC and never reads the clock: the caller supplies the
reference time.  Error messages name the offending field but never echo input.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

# The Gregorian calendar, weekdays included, repeats every 400 years, so a
# schedule with no match within that span never matches.
_CYCLE_YEARS = 400

_MONTH_NAMES = {
    name: number
    for number, name in enumerate(
        "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split(), start=1
    )
}
_DAY_NAMES = {
    name: number for number, name in enumerate("SUN MON TUE WED THU FRI SAT".split())
}

_FIELDS: tuple[tuple[str, int, int, dict[str, int]], ...] = (
    ("minute", 0, 59, {}),
    ("hour", 0, 23, {}),
    ("day-of-month", 1, 31, {}),
    ("month", 1, 12, _MONTH_NAMES),
    ("day-of-week", 0, 7, _DAY_NAMES),
)

_ITEM = re.compile(
    r"(?:(?P<star>\*)|(?P<start>[0-9A-Za-z]+)(?:-(?P<end>[0-9A-Za-z]+))?)"
    r"(?:/(?P<step>[0-9]+))?"
)


@dataclass(frozen=True)
class CronSchedule:
    """A parsed cron expression.

    ``weekdays`` uses cron numbering (``0`` is Sunday; ``7`` is folded into
    ``0``).  ``either_day`` is true when a day may match day-of-month *or*
    day-of-week instead of having to match both.
    """

    minutes: frozenset[int]
    hours: frozenset[int]
    days: frozenset[int]
    months: frozenset[int]
    weekdays: frozenset[int]
    either_day: bool

    def matches(self, moment: datetime) -> bool:
        """Return whether the UTC minute containing ``moment`` is scheduled.

        Seconds and microseconds are ignored.  Raises like :meth:`next_after`
        for an unusable ``moment``.
        """
        utc = _to_utc(moment)
        return (
            utc.minute in self.minutes
            and utc.hour in self.hours
            and utc.month in self.months
            and self._day_matches(utc.year, utc.month, utc.day)
        )

    def next_after(self, after: datetime) -> datetime:
        """Return the first scheduled UTC time strictly later than ``after``.

        ``after`` must be a timezone-aware ``datetime``.  The result has
        ``timezone.utc`` as its zone and zero seconds and microseconds.

        Raises ``TypeError`` if ``after`` is not a ``datetime``, and
        ``ValueError`` if it is naive or if no match exists up to year 9999
        (for example ``0 0 30 2 *``).
        """
        utc = _to_utc(after).replace(second=0, microsecond=0)
        try:
            start = utc + timedelta(minutes=1)
        except OverflowError:
            raise ValueError("no matching time is representable") from None

        hours = sorted(self.hours)
        minutes = sorted(self.minutes)
        last_year = min(start.year + _CYCLE_YEARS, datetime.max.year)
        for year in range(start.year, last_year + 1):
            for month in sorted(self.months):
                if (year, month) < (start.year, start.month):
                    continue
                first_day = start.day if (year, month) == (start.year, start.month) else 1
                for day in range(first_day, calendar.monthrange(year, month)[1] + 1):
                    if not self._day_matches(year, month, day):
                        continue
                    on_start_day = (year, month, day) == (start.year, start.month, start.day)
                    earliest = (start.hour, start.minute) if on_start_day else (0, 0)
                    for hour in hours:
                        for minute in minutes:
                            if (hour, minute) >= earliest:
                                return datetime(
                                    year, month, day, hour, minute, tzinfo=timezone.utc
                                )
        raise ValueError("no matching time is representable")

    def _day_matches(self, year: int, month: int, day: int) -> bool:
        in_days = day in self.days
        # date.weekday() counts from Monday; cron counts from Sunday.
        in_weekdays = (calendar.weekday(year, month, day) + 1) % 7 in self.weekdays
        if self.either_day:
            return in_days or in_weekdays
        return in_days and in_weekdays


def parse_cron(expression: str) -> CronSchedule:
    """Parse a 5-field cron ``expression``.

    Raises ``TypeError`` if ``expression`` is not a string and ``ValueError``
    if it is malformed or out of range.
    """
    if not isinstance(expression, str):
        raise TypeError("expression must be a string")
    parts = expression.split()
    if len(parts) != len(_FIELDS):
        raise ValueError("expression must have exactly 5 fields")

    minutes, hours, days, months, weekdays = (
        _parse_field(text, *spec) for text, spec in zip(parts, _FIELDS)
    )
    return CronSchedule(
        minutes=minutes,
        hours=hours,
        days=days,
        months=months,
        weekdays=frozenset(value % 7 for value in weekdays),
        either_day=not (parts[2].startswith("*") or parts[4].startswith("*")),
    )


def next_run(expression: str, after: datetime) -> datetime:
    """Return the first UTC time matching ``expression`` strictly after ``after``.

    Shorthand for ``parse_cron(expression).next_after(after)``.
    """
    return parse_cron(expression).next_after(after)


def _to_utc(moment: datetime) -> datetime:
    if not isinstance(moment, datetime):
        raise TypeError("time must be a datetime")
    if moment.utcoffset() is None:
        raise ValueError("time must be timezone-aware")
    try:
        return moment.astimezone(timezone.utc)
    except OverflowError:
        raise ValueError("time is out of range in UTC") from None


def _parse_field(
    text: str, field: str, low: int, high: int, names: dict[str, int]
) -> frozenset[int]:
    values: set[int] = set()
    for item in text.split(","):
        match = _ITEM.fullmatch(item)
        if match is None:
            raise ValueError(f"invalid syntax in {field} field")
        start_text, end_text, step_text = match.group("start", "end", "step")
        if match.group("star"):
            start, end = low, high
        else:
            start = _parse_value(start_text, field, low, high, names)
            if end_text is not None:
                end = _parse_value(end_text, field, low, high, names)
            elif step_text is None:
                end = start
            else:
                raise ValueError(f"step requires '*' or a range in {field} field")
            if start > end:
                raise ValueError(f"descending range in {field} field")
        step = 1 if step_text is None else _parse_number(step_text, field)
        if step == 0:
            raise ValueError(f"step must be positive in {field} field")
        values.update(range(start, end + 1, step))
    return frozenset(values)


def _parse_value(
    text: str, field: str, low: int, high: int, names: dict[str, int]
) -> int:
    value = names.get(text.upper())
    if value is None:
        value = _parse_number(text, field)
    if not low <= value <= high:
        raise ValueError(f"value out of range in {field} field")
    return value


def _parse_number(text: str, field: str) -> int:
    # The length bound keeps int() away from arbitrarily long input.
    if not text.isdigit() or len(text) > 4:
        raise ValueError(f"invalid number in {field} field")
    return int(text)
