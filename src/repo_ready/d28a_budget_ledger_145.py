"""Aggregate per-task USD spend records into an exact budget ledger (variant d28a-145).

Inputs
------
Each spend record names a task, the UTC calendar day the spend was incurred,
and a non-negative USD amount.  Records may be :class:`SpendRecord` instances
or mappings with exactly the keys ``task_id``, ``day`` and ``amount_usd``.

Amounts are accepted as :class:`decimal.Decimal`, ``int`` or decimal strings
with at most six fractional digits, and are stored as integer microdollars
(1 USD = 1_000_000 micros).  Floats and bools are rejected so that sums are
exact and deterministic.

Output
------
:func:`build_ledger` returns a :class:`LedgerSummary` with the grand total,
per-task totals sorted by ``task_id`` and daily rollups sorted by day.  When
a cap is supplied, a total breaches it only if it is strictly greater than the
cap; spending exactly the cap is allowed.  Only the Python standard library is
used and no function has side effects.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, Inexact, InvalidOperation, Overflow, localcontext

__all__ = [
    "MICROS_PER_USD",
    "DailyTotal",
    "LedgerSummary",
    "SpendRecord",
    "TaskTotal",
    "build_ledger",
    "format_micros",
    "parse_usd_micros",
]

MICROS_PER_USD = 1_000_000
_RECORD_KEYS = frozenset({"task_id", "day", "amount_usd"})
_DAY_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}")


def parse_usd_micros(value: object, *, name: str = "amount_usd") -> int:
    """Convert a non-negative USD amount to integer microdollars."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        amount = Decimal(value)
    except InvalidOperation:
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    if not amount.is_finite():
        raise ValueError(f"{name} must be finite, got {value!r}")
    if amount < 0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    with localcontext() as ctx:
        ctx.traps[Inexact] = True
        try:
            micros = amount * MICROS_PER_USD
        except (Inexact, Overflow):
            raise ValueError(f"{name} is too large to convert exactly: {value!r}") from None
    if micros != micros.to_integral_value():
        raise ValueError(f"{name} has more than 6 decimal places: {value!r}")
    return int(micros)


def format_micros(micros: int) -> str:
    """Render integer microdollars as a USD string with six decimal places."""
    if isinstance(micros, bool) or not isinstance(micros, int):
        raise TypeError(f"micros must be an int, got {type(micros).__name__}")
    sign = "-" if micros < 0 else ""
    whole, frac = divmod(abs(micros), MICROS_PER_USD)
    return f"{sign}{whole}.{frac:06d}"


def _parse_day(value: object) -> date:
    if isinstance(value, datetime):
        raise TypeError("day must be a date or YYYY-MM-DD string, got datetime")
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        raise TypeError(f"day must be a date or YYYY-MM-DD string, got {type(value).__name__}")
    if not _DAY_PATTERN.fullmatch(value):
        raise ValueError(f"day must be formatted YYYY-MM-DD, got {value!r}")
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise ValueError(f"day is not a valid calendar date: {value!r}") from None


@dataclass(frozen=True)
class SpendRecord:
    """One validated spend entry; ``amount_micros`` is exact integer microdollars."""

    task_id: str
    day: date
    amount_micros: int

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str):
            raise TypeError(f"task_id must be a str, got {type(self.task_id).__name__}")
        if not self.task_id.strip():
            raise ValueError("task_id must be a non-empty string")
        if self.task_id != self.task_id.strip():
            raise ValueError(f"task_id must not have surrounding whitespace: {self.task_id!r}")
        if isinstance(self.day, datetime) or not isinstance(self.day, date):
            raise TypeError(f"day must be a date, got {type(self.day).__name__}")
        if isinstance(self.amount_micros, bool) or not isinstance(self.amount_micros, int):
            raise TypeError(
                f"amount_micros must be an int, got {type(self.amount_micros).__name__}"
            )
        if self.amount_micros < 0:
            raise ValueError(f"amount_micros must be non-negative, got {self.amount_micros}")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> SpendRecord:
        """Build a record from a mapping with keys ``task_id``, ``day``, ``amount_usd``."""
        if not isinstance(raw, Mapping):
            raise TypeError(f"record must be a mapping, got {type(raw).__name__}")
        keys = set(raw)
        missing = sorted(_RECORD_KEYS - keys)
        if missing:
            raise ValueError(f"record is missing keys: {', '.join(missing)}")
        unknown = sorted(str(key) for key in keys - _RECORD_KEYS)
        if unknown:
            raise ValueError(f"record has unknown keys: {', '.join(unknown)}")
        return cls(
            task_id=raw["task_id"],  # type: ignore[arg-type]
            day=_parse_day(raw["day"]),
            amount_micros=parse_usd_micros(raw["amount_usd"]),
        )


@dataclass(frozen=True)
class TaskTotal:
    task_id: str
    total_micros: int
    record_count: int
    breached: bool


@dataclass(frozen=True)
class DailyTotal:
    day: date
    total_micros: int
    record_count: int
    breached: bool


@dataclass(frozen=True)
class LedgerSummary:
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


def _coerce_record(index: int, raw: object) -> SpendRecord:
    try:
        if isinstance(raw, SpendRecord):
            return raw
        if isinstance(raw, Mapping):
            return SpendRecord.from_mapping(raw)
        raise TypeError(f"record must be a SpendRecord or mapping, got {type(raw).__name__}")
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"record {index}: {exc}") from None


def _is_breach(total: int, cap: int | None) -> bool:
    return cap is not None and total > cap


def build_ledger(
    records: Iterable[SpendRecord | Mapping[str, object]],
    *,
    task_cap_usd: Decimal | int | str | None = None,
    daily_cap_usd: Decimal | int | str | None = None,
) -> LedgerSummary:
    """Aggregate spend records into per-task and per-day totals with cap breach flags."""
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError(f"records must be an iterable of records, got {type(records).__name__}")
    task_cap = None if task_cap_usd is None else parse_usd_micros(task_cap_usd, name="task_cap_usd")
    daily_cap = (
        None if daily_cap_usd is None else parse_usd_micros(daily_cap_usd, name="daily_cap_usd")
    )

    task_sums: dict[str, list[int]] = {}
    day_sums: dict[date, list[int]] = {}
    grand_total = 0
    count = 0
    for index, raw in enumerate(records):
        record = _coerce_record(index, raw)
        for bucket in (
            task_sums.setdefault(record.task_id, [0, 0]),
            day_sums.setdefault(record.day, [0, 0]),
        ):
            bucket[0] += record.amount_micros
            bucket[1] += 1
        grand_total += record.amount_micros
        count += 1

    tasks = tuple(
        TaskTotal(task_id, total, n, _is_breach(total, task_cap))
        for task_id, (total, n) in sorted(task_sums.items())
    )
    days = tuple(
        DailyTotal(day, total, n, _is_breach(total, daily_cap))
        for day, (total, n) in sorted(day_sums.items())
    )
    return LedgerSummary(
        total_micros=grand_total,
        record_count=count,
        tasks=tasks,
        days=days,
        task_cap_micros=task_cap,
        daily_cap_micros=daily_cap,
    )
