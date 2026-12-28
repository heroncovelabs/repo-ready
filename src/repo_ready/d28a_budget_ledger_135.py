"""Aggregate per-task USD spend records into an exact budget ledger (variant d28a-135).

Inputs
------
Each :class:`SpendRecord` names a task, the calendar day the spend was
incurred and its amount in integer microdollars (1 USD = 1_000_000 micros).
:func:`parse_record` builds a record from a raw mapping with the keys
``task_id``, ``day`` (ISO ``YYYY-MM-DD``) and ``amount_usd`` (a decimal
string, :class:`decimal.Decimal` or int).  Floats are rejected so that sums
are exact, as are amounts finer than one microdollar and negative amounts.

Output
------
:func:`build_ledger` returns a :class:`LedgerSummary` with the grand total,
one :class:`TaskTotal` per task (sorted by ``task_id``) and one
:class:`DailyTotal` per day (sorted by date).  A bucket is flagged as
breached when its total is strictly greater than the corresponding cap;
spending exactly the cap is not a breach.  Caps are optional.

The module only uses the Python standard library and has no side effects.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation

__all__ = [
    "MICROS_PER_USD",
    "DailyTotal",
    "LedgerSummary",
    "SpendRecord",
    "TaskTotal",
    "build_ledger",
    "format_micros",
    "parse_record",
    "parse_usd_micros",
]

_MICRO_DIGITS = 6
MICROS_PER_USD = 10**_MICRO_DIGITS

_RECORD_KEYS = ("task_id", "day", "amount_usd")


def _check_micros(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


@dataclass(frozen=True)
class SpendRecord:
    """One spend entry: ``amount_micros`` charged to ``task_id`` on ``day``."""

    task_id: str
    day: date
    amount_micros: int

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str):
            raise TypeError(f"task_id must be a str, got {type(self.task_id).__name__}")
        if not self.task_id.strip():
            raise ValueError("task_id must be a non-empty string")
        if isinstance(self.day, datetime) or not isinstance(self.day, date):
            raise TypeError(f"day must be a datetime.date, got {type(self.day).__name__}")
        _check_micros("amount_micros", self.amount_micros)


@dataclass(frozen=True)
class TaskTotal:
    """Total spend for one task across all days."""

    task_id: str
    total_micros: int
    record_count: int
    breached: bool


@dataclass(frozen=True)
class DailyTotal:
    """Total spend for one calendar day across all tasks."""

    day: date
    total_micros: int
    record_count: int
    breached: bool


@dataclass(frozen=True)
class LedgerSummary:
    """Aggregated ledger with deterministically ordered rollups."""

    total_micros: int
    record_count: int
    tasks: tuple[TaskTotal, ...]
    days: tuple[DailyTotal, ...]
    task_cap_micros: int | None
    daily_cap_micros: int | None

    @property
    def breached_tasks(self) -> tuple[str, ...]:
        return tuple(task.task_id for task in self.tasks if task.breached)

    @property
    def breached_days(self) -> tuple[date, ...]:
        return tuple(day.day for day in self.days if day.breached)

    @property
    def any_breach(self) -> bool:
        return bool(self.breached_tasks or self.breached_days)


def parse_usd_micros(value: object) -> int:
    """Convert a non-negative USD amount to exact integer microdollars."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"amount_usd must be a Decimal, int or str, got {type(value).__name__}")
    try:
        amount = Decimal(value.strip() if isinstance(value, str) else value)
    except InvalidOperation:
        raise ValueError(f"amount_usd is not a valid decimal: {value!r}") from None
    if not amount.is_finite():
        raise ValueError(f"amount_usd must be finite, got {value!r}")
    if amount < 0:
        raise ValueError(f"amount_usd must be non-negative, got {value!r}")
    # Scale via the digit tuple so no Decimal context precision can round the result.
    _, digits, exponent = amount.as_tuple()
    coefficient = int("".join(map(str, digits)))
    shift = exponent + _MICRO_DIGITS  # type: ignore[operator]  # exponent is an int for finite values
    if shift >= 0:
        return coefficient * 10**shift
    micros, remainder = divmod(coefficient, 10**-shift)
    if remainder:
        raise ValueError(f"amount_usd has precision finer than one microdollar: {value!r}")
    return micros


def _parse_day(value: object) -> date:
    if isinstance(value, datetime):
        raise TypeError("day must be a datetime.date or ISO date string, got datetime")
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        raise TypeError(
            f"day must be a datetime.date or ISO date string, got {type(value).__name__}"
        )
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise ValueError(f"day is not an ISO date (YYYY-MM-DD): {value!r}") from None


def parse_record(raw: Mapping[str, object]) -> SpendRecord:
    """Build a :class:`SpendRecord` from a mapping with task_id, day and amount_usd."""
    if not isinstance(raw, Mapping):
        raise TypeError(f"record must be a mapping, got {type(raw).__name__}")
    missing = [key for key in _RECORD_KEYS if key not in raw]
    if missing:
        raise ValueError(f"record is missing required keys: {', '.join(missing)}")
    unknown = sorted(str(key) for key in raw if key not in _RECORD_KEYS)
    if unknown:
        raise ValueError(f"record has unknown keys: {', '.join(unknown)}")
    return SpendRecord(
        task_id=raw["task_id"],  # type: ignore[arg-type]  # validated in __post_init__
        day=_parse_day(raw["day"]),
        amount_micros=parse_usd_micros(raw["amount_usd"]),
    )


def build_ledger(
    records: Iterable[SpendRecord],
    *,
    task_cap_micros: int | None = None,
    daily_cap_micros: int | None = None,
) -> LedgerSummary:
    """Sum ``records`` per task and per day and flag totals above the caps."""
    if task_cap_micros is not None:
        _check_micros("task_cap_micros", task_cap_micros)
    if daily_cap_micros is not None:
        _check_micros("daily_cap_micros", daily_cap_micros)

    task_sums: dict[str, list[int]] = {}
    day_sums: dict[date, list[int]] = {}
    total = 0
    count = 0
    for index, record in enumerate(records):
        if not isinstance(record, SpendRecord):
            raise TypeError(
                f"records[{index}] must be a SpendRecord, got {type(record).__name__}"
            )
        for bucket in (
            task_sums.setdefault(record.task_id, [0, 0]),
            day_sums.setdefault(record.day, [0, 0]),
        ):
            bucket[0] += record.amount_micros
            bucket[1] += 1
        total += record.amount_micros
        count += 1

    tasks = tuple(
        TaskTotal(task_id, amount, n, _exceeds(amount, task_cap_micros))
        for task_id, (amount, n) in sorted(task_sums.items())
    )
    days = tuple(
        DailyTotal(day, amount, n, _exceeds(amount, daily_cap_micros))
        for day, (amount, n) in sorted(day_sums.items())
    )
    return LedgerSummary(
        total_micros=total,
        record_count=count,
        tasks=tasks,
        days=days,
        task_cap_micros=task_cap_micros,
        daily_cap_micros=daily_cap_micros,
    )


def _exceeds(amount: int, cap: int | None) -> bool:
    return cap is not None and amount > cap


def format_micros(micros: int) -> str:
    """Render integer microdollars as a fixed six-decimal USD string."""
    if isinstance(micros, bool) or not isinstance(micros, int):
        raise TypeError(f"micros must be an int, got {type(micros).__name__}")
    sign = "-" if micros < 0 else ""
    whole, frac = divmod(abs(micros), MICROS_PER_USD)
    return f"{sign}{whole}.{frac:06d}"
