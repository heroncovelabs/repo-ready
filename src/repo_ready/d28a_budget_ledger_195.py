"""Aggregate per-task USD spend records into an exact microdollar ledger.

Pure standard library and free of side effects.  :func:`build_budget_ledger`
takes spend records as mappings with:

- ``task_id``: non-empty string naming the task, required;
- ``day``: ISO date (``YYYY-MM-DD``) on which the spend happened, required;
- ``usd``: amount spent, as an ``int``, :class:`~decimal.Decimal` or decimal
  string with at most six fractional digits, required and non-negative.

Floats and booleans are rejected so that every amount converts to an exact
integer number of microdollars (1 USD = 1,000,000 microdollars) and sums
never drift.

Spend is rolled up per task and per day.  When a cap is given, a total
*breaches* it only when it is strictly greater than the cap; spending exactly
the cap is allowed.  Task totals are ordered by ``task_id`` and daily totals
chronologically, so the output is deterministic regardless of input order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation

__all__ = [
    "MICROS_PER_USD",
    "BudgetLedger",
    "DailyTotal",
    "SpendRecord",
    "TaskTotal",
    "build_budget_ledger",
    "format_micros",
    "parse_spend_record",
    "parse_usd_micros",
]

MICROS_PER_USD = 1_000_000

_REQUIRED_FIELDS = ("task_id", "day", "usd")


@dataclass(frozen=True)
class SpendRecord:
    """One validated spend record; ``day`` is an ISO date string."""

    task_id: str
    day: str
    micros: int


@dataclass(frozen=True)
class TaskTotal:
    """Total spend of one task, with its cap (if any) and breach flag."""

    task_id: str
    total_micros: int
    record_count: int
    cap_micros: int | None
    breached: bool


@dataclass(frozen=True)
class DailyTotal:
    """Total spend of one day across all tasks, with its cap and breach flag."""

    day: str
    total_micros: int
    record_count: int
    cap_micros: int | None
    breached: bool


@dataclass(frozen=True)
class BudgetLedger:
    """Per-task and per-day rollups of a batch of spend records."""

    tasks: tuple[TaskTotal, ...]
    days: tuple[DailyTotal, ...]
    total_micros: int
    record_count: int

    @property
    def breached(self) -> bool:
        """``True`` when any task or day exceeds its cap."""
        return any(t.breached for t in self.tasks) or any(d.breached for d in self.days)


def parse_usd_micros(value: object, field: str = "usd") -> int:
    """Convert a non-negative USD amount to an exact integer of microdollars.

    Accepts ``int``, :class:`~decimal.Decimal` or a decimal string with at most
    six fractional digits.  Raises :class:`ValueError` for anything else.
    """
    if isinstance(value, bool) or not isinstance(value, (int, str, Decimal)):
        raise ValueError(
            f"{field} must be an int, Decimal or decimal string, got {value!r}"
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
    micros = amount * MICROS_PER_USD
    if micros != micros.to_integral_value():
        raise ValueError(f"{field} has more than 6 decimal places: {value!r}")
    return int(micros)


def format_micros(micros: int) -> str:
    """Render ``micros`` as a USD string with six decimals, e.g. ``1.250000``."""
    if isinstance(micros, bool) or not isinstance(micros, int):
        raise ValueError(f"micros must be an int, got {micros!r}")
    sign = "-" if micros < 0 else ""
    whole, frac = divmod(abs(micros), MICROS_PER_USD)
    return f"{sign}{whole}.{frac:06d}"


def _parse_day(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be an ISO date string, got {value!r}")
    try:
        parsed = date.fromisoformat(value).isoformat()
    except ValueError:
        parsed = None
    # Python 3.11+ also accepts forms such as "20261201"; require YYYY-MM-DD.
    if parsed != value:
        raise ValueError(f"{field} is not a valid ISO date: {value!r}")
    return parsed


def parse_spend_record(item: Mapping[str, object], index: int = 0) -> SpendRecord:
    """Validate one raw record; ``index`` is only used in error messages."""
    if not isinstance(item, Mapping):
        raise ValueError(f"record {index} must be a mapping, got {item!r}")
    missing = [name for name in _REQUIRED_FIELDS if name not in item]
    if missing:
        raise ValueError(f"record {index} is missing {', '.join(missing)}")
    task_id = item["task_id"]
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError(f"record {index} task_id must be a non-empty string, got {task_id!r}")
    return SpendRecord(
        task_id=task_id.strip(),
        day=_parse_day(item["day"], f"record {index} day"),
        micros=parse_usd_micros(item["usd"], f"record {index} usd"),
    )


def _optional_cap(value: object, field: str) -> int | None:
    return None if value is None else parse_usd_micros(value, field)


def build_budget_ledger(
    records: Iterable[Mapping[str, object]],
    *,
    task_cap_usd: int | str | Decimal | None = None,
    daily_cap_usd: int | str | Decimal | None = None,
) -> BudgetLedger:
    """Roll ``records`` up per task and per day, flagging cap breaches.

    Raises :class:`ValueError` when a record or cap is malformed.
    """
    task_cap = _optional_cap(task_cap_usd, "task_cap_usd")
    daily_cap = _optional_cap(daily_cap_usd, "daily_cap_usd")
    parsed = [parse_spend_record(item, index) for index, item in enumerate(records)]

    task_sums: dict[str, list[int]] = {}
    day_sums: dict[str, list[int]] = {}
    for record in parsed:
        for sums, key in ((task_sums, record.task_id), (day_sums, record.day)):
            entry = sums.setdefault(key, [0, 0])
            entry[0] += record.micros
            entry[1] += 1

    tasks = tuple(
        TaskTotal(
            task_id=task_id,
            total_micros=total,
            record_count=count,
            cap_micros=task_cap,
            breached=task_cap is not None and total > task_cap,
        )
        for task_id, (total, count) in sorted(task_sums.items())
    )
    days = tuple(
        DailyTotal(
            day=day,
            total_micros=total,
            record_count=count,
            cap_micros=daily_cap,
            breached=daily_cap is not None and total > daily_cap,
        )
        for day, (total, count) in sorted(day_sums.items())
    )
    return BudgetLedger(
        tasks=tasks,
        days=days,
        total_micros=sum(record.micros for record in parsed),
        record_count=len(parsed),
    )
