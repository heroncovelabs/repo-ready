"""Aggregate per-task USD spend records into an exact budget ledger.

Pure standard library, no side effects.  :func:`build_budget_ledger` takes
spend records as mappings with:

- ``task_id``: non-empty string identifying the task, required;
- ``date``: ISO date (``YYYY-MM-DD``) the spend was incurred, required;
- ``usd``: non-negative amount as a decimal string, ``int`` or
  :class:`~decimal.Decimal` with at most six decimal places, required.

Floats and booleans are rejected for ``usd`` so that every amount converts
exactly to integer microdollars (1 USD = 1,000,000 micros) and sums never
drift.  Totals are rolled up per task and per day; a rollup is flagged as
``breached`` when its total is strictly greater than the optional cap, so
spending exactly the cap is allowed.

Task rollups are ordered by ``task_id`` and daily rollups by date, so the
output does not depend on input order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation, localcontext

__all__ = [
    "MICROS_PER_USD",
    "DailyRollup",
    "LedgerSummary",
    "SpendRecord",
    "TaskRollup",
    "build_budget_ledger",
    "format_micros",
    "parse_spend_record",
    "usd_to_micros",
]

MICROS_PER_USD = 1_000_000


@dataclass(frozen=True)
class SpendRecord:
    """One validated spend entry; ``day`` is an ISO date string."""

    task_id: str
    day: str
    micros: int


@dataclass(frozen=True)
class TaskRollup:
    """Total spend of one task across all days."""

    task_id: str
    micros: int
    record_count: int
    breached: bool


@dataclass(frozen=True)
class DailyRollup:
    """Total spend of all tasks on one day."""

    day: str
    micros: int
    record_count: int
    breached: bool


@dataclass(frozen=True)
class LedgerSummary:
    """Ledger totals with sorted per-task and per-day rollups."""

    total_micros: int
    record_count: int
    tasks: tuple[TaskRollup, ...]
    days: tuple[DailyRollup, ...]
    task_cap_micros: int | None = None
    daily_cap_micros: int | None = None

    @property
    def breached_tasks(self) -> tuple[str, ...]:
        return tuple(t.task_id for t in self.tasks if t.breached)

    @property
    def breached_days(self) -> tuple[str, ...]:
        return tuple(d.day for d in self.days if d.breached)


def usd_to_micros(value: object, field: str = "usd") -> int:
    """Convert a non-negative USD amount to exact integer microdollars.

    Raises :class:`ValueError` for floats, booleans, non-numeric strings,
    non-finite or negative values, and amounts finer than one microdollar.
    """
    if isinstance(value, bool) or not isinstance(value, (str, int, Decimal)):
        raise ValueError(
            f"{field} must be a decimal string, int or Decimal, got {value!r}"
        )
    if isinstance(value, str):
        try:
            amount = Decimal(value.strip())
        except InvalidOperation:
            raise ValueError(f"{field} is not a valid decimal amount: {value!r}") from None
    else:
        amount = Decimal(value)
    if not amount.is_finite():
        raise ValueError(f"{field} must be finite, got {value!r}")
    if amount < 0:
        raise ValueError(f"{field} must not be negative, got {value!r}")
    with localcontext() as ctx:
        # Enough precision that scaling never rounds, however many digits.
        ctx.prec = len(amount.as_tuple().digits) + 6
        micros = amount * MICROS_PER_USD
    if micros != micros.to_integral_value():
        raise ValueError(f"{field} has more than 6 decimal places: {value!r}")
    return int(micros)


def _parse_day(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError(f"date must be an ISO date string, got {value!r}")
    try:
        return date.fromisoformat(value.strip()).isoformat()
    except ValueError:
        raise ValueError(f"date is not a valid ISO date: {value!r}") from None


def parse_spend_record(item: Mapping[str, object]) -> SpendRecord:
    """Validate one raw record and return it as a :class:`SpendRecord`."""
    if not isinstance(item, Mapping):
        raise ValueError(f"spend record must be a mapping, got {item!r}")
    missing = [key for key in ("task_id", "date", "usd") if key not in item]
    if missing:
        raise ValueError(f"spend record is missing {', '.join(missing)}: {dict(item)!r}")
    task_id = item["task_id"]
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError(f"task_id must be a non-empty string, got {task_id!r}")
    return SpendRecord(
        task_id=task_id.strip(),
        day=_parse_day(item["date"]),
        micros=usd_to_micros(item["usd"]),
    )


def _cap_micros(value: object, field: str) -> int | None:
    return None if value is None else usd_to_micros(value, field)


def build_budget_ledger(
    records: Iterable[Mapping[str, object]],
    *,
    task_cap_usd: str | int | Decimal | None = None,
    daily_cap_usd: str | int | Decimal | None = None,
) -> LedgerSummary:
    """Aggregate ``records`` into per-task and per-day rollups.

    Raises :class:`ValueError` when a cap or any record is invalid; the
    message names the offending record's position.
    """
    task_cap = _cap_micros(task_cap_usd, "task_cap_usd")
    daily_cap = _cap_micros(daily_cap_usd, "daily_cap_usd")

    task_totals: dict[str, list[int]] = {}
    day_totals: dict[str, list[int]] = {}
    total = 0
    count = 0
    for index, item in enumerate(records):
        try:
            record = parse_spend_record(item)
        except ValueError as exc:
            raise ValueError(f"record {index}: {exc}") from None
        for totals, key in ((task_totals, record.task_id), (day_totals, record.day)):
            entry = totals.setdefault(key, [0, 0])
            entry[0] += record.micros
            entry[1] += 1
        total += record.micros
        count += 1

    tasks = tuple(
        TaskRollup(task_id, micros, n, task_cap is not None and micros > task_cap)
        for task_id, (micros, n) in sorted(task_totals.items())
    )
    days = tuple(
        DailyRollup(day, micros, n, daily_cap is not None and micros > daily_cap)
        for day, (micros, n) in sorted(day_totals.items())
    )
    return LedgerSummary(
        total_micros=total,
        record_count=count,
        tasks=tasks,
        days=days,
        task_cap_micros=task_cap,
        daily_cap_micros=daily_cap,
    )


def format_micros(micros: int) -> str:
    """Render integer microdollars as a USD string, e.g. ``$1.500000``."""
    if isinstance(micros, bool) or not isinstance(micros, int):
        raise ValueError(f"micros must be an int, got {micros!r}")
    sign = "-" if micros < 0 else ""
    whole, frac = divmod(abs(micros), MICROS_PER_USD)
    return f"{sign}${whole}.{frac:06d}"
