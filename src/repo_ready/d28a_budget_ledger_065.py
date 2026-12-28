"""Aggregate per-task USD spend records into an exact budget ledger (variant d28a-065).

Inputs
------
Each :class:`SpendRecord` carries a ``task_id``, the calendar ``day`` the
spend was incurred, and the amount in integer microdollars
(``1 USD == 1_000_000`` microdollars).  :func:`parse_record` builds a record
from a raw mapping such as a decoded JSON object::

    {"task_id": "job-1", "day": "2026-01-31", "amount_usd": "0.125"}

Amounts are accepted as :class:`decimal.Decimal`, ``int`` (whole dollars) or
decimal strings.  Floats are rejected, as are negative, non-finite or
sub-microdollar amounts, so every sum is exact.

Model
-----
:func:`summarize_spend` sums records per task and per day.  A total breaches
its cap only when it is strictly greater than the cap; spending exactly the
cap is allowed.  Caps are optional and given in microdollars.  Tasks are
ordered by ``task_id`` and days chronologically, so output is deterministic
regardless of input order.  Only the Python standard library is used.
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
    "format_micros",
    "parse_record",
    "summarize_spend",
    "usd_to_micros",
]

MICROS_PER_USD = 1_000_000
_RECORD_KEYS = frozenset({"task_id", "day", "amount_usd"})


@dataclass(frozen=True)
class SpendRecord:
    """One spend event for a task on a given day."""

    task_id: str
    day: date
    amount_micros: int

    def __post_init__(self) -> None:
        _check_task_id(self.task_id)
        if isinstance(self.day, datetime) or not isinstance(self.day, date):
            raise TypeError(f"day must be a datetime.date, got {type(self.day).__name__}")
        _check_micros("amount_micros", self.amount_micros)


@dataclass(frozen=True)
class TaskTotal:
    """Summed spend for one task."""

    task_id: str
    total_micros: int
    record_count: int
    cap_breached: bool


@dataclass(frozen=True)
class DailyTotal:
    """Summed spend across all tasks for one day."""

    day: date
    total_micros: int
    record_count: int
    cap_breached: bool


@dataclass(frozen=True)
class LedgerSummary:
    """Ledger totals with per-task and per-day rollups in deterministic order."""

    tasks: tuple[TaskTotal, ...]
    days: tuple[DailyTotal, ...]
    total_micros: int
    record_count: int

    @property
    def breached_task_ids(self) -> tuple[str, ...]:
        return tuple(task.task_id for task in self.tasks if task.cap_breached)

    @property
    def breached_days(self) -> tuple[date, ...]:
        return tuple(daily.day for daily in self.days if daily.cap_breached)


def _check_task_id(task_id: object) -> None:
    if not isinstance(task_id, str):
        raise TypeError(f"task_id must be a str, got {type(task_id).__name__}")
    if not task_id.strip():
        raise ValueError("task_id must be a non-empty string")


def _check_micros(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")


def usd_to_micros(amount: Decimal | int | str) -> int:
    """Convert a non-negative USD amount to exact integer microdollars."""
    if isinstance(amount, bool) or not isinstance(amount, (Decimal, int, str)):
        raise TypeError(f"amount must be a Decimal, int or str, got {type(amount).__name__}")
    try:
        value = Decimal(amount.strip() if isinstance(amount, str) else amount)
    except InvalidOperation:
        raise ValueError(f"amount is not a valid decimal: {amount!r}") from None
    if not value.is_finite():
        raise ValueError(f"amount must be finite, got {amount!r}")
    if value < 0:
        raise ValueError(f"amount must be non-negative, got {amount!r}")
    micros = value * MICROS_PER_USD
    if micros != micros.to_integral_value():
        raise ValueError(f"amount has sub-microdollar precision: {amount!r}")
    return int(micros)


def format_micros(micros: int) -> str:
    """Render microdollars as a fixed six-decimal USD string, e.g. ``"1.250000"``."""
    _check_micros("micros", micros)
    dollars, remainder = divmod(micros, MICROS_PER_USD)
    return f"{dollars}.{remainder:06d}"


def _parse_day(value: object) -> date:
    if isinstance(value, datetime):
        raise TypeError("day must be a datetime.date or ISO date string, not a datetime")
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        raise TypeError(f"day must be a datetime.date or ISO date string, got {type(value).__name__}")
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise ValueError(f"day is not an ISO date (YYYY-MM-DD): {value!r}") from None


def parse_record(raw: Mapping[str, object]) -> SpendRecord:
    """Build a :class:`SpendRecord` from a mapping with ``task_id``, ``day`` and ``amount_usd``."""
    if not isinstance(raw, Mapping):
        raise TypeError(f"record must be a mapping, got {type(raw).__name__}")
    missing = sorted(_RECORD_KEYS - raw.keys())
    if missing:
        raise ValueError(f"record is missing keys: {', '.join(missing)}")
    unexpected = sorted(str(key) for key in raw.keys() - _RECORD_KEYS)
    if unexpected:
        raise ValueError(f"record has unexpected keys: {', '.join(unexpected)}")
    return SpendRecord(
        task_id=raw["task_id"],  # type: ignore[arg-type]  # validated in __post_init__
        day=_parse_day(raw["day"]),
        amount_micros=usd_to_micros(raw["amount_usd"]),  # type: ignore[arg-type]
    )


def summarize_spend(
    records: Iterable[SpendRecord],
    *,
    task_cap_micros: int | None = None,
    daily_cap_micros: int | None = None,
) -> LedgerSummary:
    """Sum records per task and per day, flagging totals strictly above their caps."""
    if task_cap_micros is not None:
        _check_micros("task_cap_micros", task_cap_micros)
    if daily_cap_micros is not None:
        _check_micros("daily_cap_micros", daily_cap_micros)

    task_sums: dict[str, tuple[int, int]] = {}
    day_sums: dict[date, tuple[int, int]] = {}
    for index, record in enumerate(records):
        if not isinstance(record, SpendRecord):
            raise TypeError(f"records[{index}] must be a SpendRecord, got {type(record).__name__}")
        total, count = task_sums.get(record.task_id, (0, 0))
        task_sums[record.task_id] = (total + record.amount_micros, count + 1)
        total, count = day_sums.get(record.day, (0, 0))
        day_sums[record.day] = (total + record.amount_micros, count + 1)

    tasks = tuple(
        TaskTotal(
            task_id=task_id,
            total_micros=total,
            record_count=count,
            cap_breached=task_cap_micros is not None and total > task_cap_micros,
        )
        for task_id, (total, count) in sorted(task_sums.items())
    )
    days = tuple(
        DailyTotal(
            day=day,
            total_micros=total,
            record_count=count,
            cap_breached=daily_cap_micros is not None and total > daily_cap_micros,
        )
        for day, (total, count) in sorted(day_sums.items())
    )
    return LedgerSummary(
        tasks=tasks,
        days=days,
        total_micros=sum(task.total_micros for task in tasks),
        record_count=sum(task.record_count for task in tasks),
    )
