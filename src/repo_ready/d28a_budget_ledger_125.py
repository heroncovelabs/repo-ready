"""Per-task USD spend ledger with exact microdollar arithmetic (variant d28a-125).

``build_ledger`` aggregates spend records into per-task totals, daily rollups
and an overall total.  Amounts are converted to integer microdollars
(1 USD = 1_000_000 micros) before summing, so totals are exact and never
suffer from binary floating point drift.  Optional caps flag any task or day
whose total strictly exceeds the cap; spending exactly the cap is allowed.

Records may be :class:`SpendRecord` instances or mappings with the keys
``task_id``, ``day`` and ``amount_usd``.  Amounts are accepted as ``int``,
``decimal.Decimal`` or decimal strings with at most six fractional digits;
``float`` and ``bool`` are rejected because they cannot be represented
exactly.  Days are ISO ``YYYY-MM-DD`` strings or :class:`datetime.date`
values.  Task totals are sorted by task id and daily totals by day.

The module is pure: it performs no I/O and never mutates its inputs.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal

MICROS_PER_USD = 1_000_000

RECORD_KEYS = frozenset({"task_id", "day", "amount_usd"})

_DAY_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_AMOUNT_RE = re.compile(r"\d+(\.\d{1,6})?")


class LedgerError(ValueError):
    """Raised when a spend record, amount, day or cap is invalid."""


@dataclass(frozen=True)
class SpendRecord:
    """A single validated spend entry."""

    task_id: str
    day: str
    amount_micros: int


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

    day: str
    total_micros: int
    record_count: int
    breached: bool


@dataclass(frozen=True)
class LedgerSummary:
    """Aggregated ledger with per-task and per-day rollups."""

    total_micros: int
    record_count: int
    tasks: tuple[TaskTotal, ...]
    days: tuple[DailyTotal, ...]
    task_cap_micros: int | None
    daily_cap_micros: int | None

    @property
    def breached_tasks(self) -> tuple[str, ...]:
        """Ids of tasks whose total exceeds the task cap, sorted."""
        return tuple(task.task_id for task in self.tasks if task.breached)

    @property
    def breached_days(self) -> tuple[str, ...]:
        """Days whose total exceeds the daily cap, sorted."""
        return tuple(day.day for day in self.days if day.breached)

    @property
    def any_breach(self) -> bool:
        """True when any task or day exceeds its cap."""
        return bool(self.breached_tasks or self.breached_days)


def parse_usd_micros(value: object, *, field: str = "amount_usd") -> int:
    """Convert a non-negative USD amount to exact integer microdollars."""
    if isinstance(value, bool) or isinstance(value, float):
        raise LedgerError(
            f"{field} must be an int, Decimal or decimal string, "
            f"not {type(value).__name__}"
        )
    if isinstance(value, int):
        if value < 0:
            raise LedgerError(f"{field} must not be negative, got {value}")
        return value * MICROS_PER_USD
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise LedgerError(f"{field} must be finite, got {value}")
        if value < 0:
            raise LedgerError(f"{field} must not be negative, got {value}")
        micros = value * MICROS_PER_USD
        if micros != micros.to_integral_value():
            raise LedgerError(
                f"{field} must have at most 6 decimal places, got {value}"
            )
        return int(micros)
    if isinstance(value, str):
        text = value.strip()
        if not _AMOUNT_RE.fullmatch(text):
            raise LedgerError(
                f"{field} must be a non-negative decimal with at most "
                f"6 decimal places, got {value!r}"
            )
        return parse_usd_micros(Decimal(text), field=field)
    raise LedgerError(
        f"{field} must be an int, Decimal or decimal string, "
        f"not {type(value).__name__}"
    )


def format_micros(micros: int) -> str:
    """Render integer microdollars as a fixed six-decimal USD string."""
    if isinstance(micros, bool) or not isinstance(micros, int):
        raise LedgerError(f"micros must be an int, not {type(micros).__name__}")
    sign = "-" if micros < 0 else ""
    whole, frac = divmod(abs(micros), MICROS_PER_USD)
    return f"{sign}{whole}.{frac:06d}"


def _parse_day(value: object) -> str:
    if isinstance(value, datetime):
        raise LedgerError("day must be a date, not a datetime")
    if isinstance(value, date):
        return value.isoformat()
    if not isinstance(value, str):
        raise LedgerError(
            f"day must be an ISO date string or date, not {type(value).__name__}"
        )
    if not _DAY_RE.fullmatch(value):
        raise LedgerError(f"day must be formatted YYYY-MM-DD, got {value!r}")
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise LedgerError(f"day is not a valid calendar date: {value!r}") from exc
    return value


def _parse_task_id(value: object) -> str:
    if not isinstance(value, str):
        raise LedgerError(f"task_id must be a string, not {type(value).__name__}")
    if not value.strip():
        raise LedgerError("task_id must not be empty")
    if value != value.strip():
        raise LedgerError(
            f"task_id must not have surrounding whitespace, got {value!r}"
        )
    return value


def parse_record(raw: Mapping[str, object] | SpendRecord) -> SpendRecord:
    """Validate a mapping (or re-validate a record) into a :class:`SpendRecord`."""
    if isinstance(raw, SpendRecord):
        amount = raw.amount_micros
        if isinstance(amount, bool) or not isinstance(amount, int) or amount < 0:
            raise LedgerError(
                f"amount_micros must be a non-negative int, got {amount!r}"
            )
        return SpendRecord(
            task_id=_parse_task_id(raw.task_id),
            day=_parse_day(raw.day),
            amount_micros=amount,
        )
    if not isinstance(raw, Mapping):
        raise LedgerError(
            f"record must be a mapping or SpendRecord, not {type(raw).__name__}"
        )
    missing = sorted(RECORD_KEYS - raw.keys())
    if missing:
        raise LedgerError(f"record is missing keys: {', '.join(missing)}")
    unknown = sorted(str(key) for key in raw.keys() - RECORD_KEYS)
    if unknown:
        raise LedgerError(f"record has unknown keys: {', '.join(unknown)}")
    return SpendRecord(
        task_id=_parse_task_id(raw["task_id"]),
        day=_parse_day(raw["day"]),
        amount_micros=parse_usd_micros(raw["amount_usd"]),
    )


def _parse_cap(value: object, field: str) -> int | None:
    if value is None:
        return None
    return parse_usd_micros(value, field=field)


def build_ledger(
    records: Iterable[Mapping[str, object] | SpendRecord],
    *,
    task_cap_usd: int | Decimal | str | None = None,
    daily_cap_usd: int | Decimal | str | None = None,
) -> LedgerSummary:
    """Aggregate spend records into exact per-task and per-day totals.

    A task or day is flagged as breached only when its total is strictly
    greater than the corresponding cap.  Errors identify the offending
    record by its zero-based index.
    """
    if isinstance(records, (str, bytes, Mapping)):
        raise LedgerError("records must be an iterable of records, not a single value")
    task_cap = _parse_cap(task_cap_usd, "task_cap_usd")
    daily_cap = _parse_cap(daily_cap_usd, "daily_cap_usd")

    task_sums: dict[str, list[int]] = {}
    day_sums: dict[str, list[int]] = {}
    count = 0
    for index, raw in enumerate(records):
        try:
            record = parse_record(raw)
        except LedgerError as exc:
            raise LedgerError(f"record {index}: {exc}") from exc
        for key, sums in ((record.task_id, task_sums), (record.day, day_sums)):
            entry = sums.setdefault(key, [0, 0])
            entry[0] += record.amount_micros
            entry[1] += 1
        count += 1

    tasks = tuple(
        TaskTotal(
            task_id=task_id,
            total_micros=total,
            record_count=n,
            breached=task_cap is not None and total > task_cap,
        )
        for task_id, (total, n) in sorted(task_sums.items())
    )
    days = tuple(
        DailyTotal(
            day=day,
            total_micros=total,
            record_count=n,
            breached=daily_cap is not None and total > daily_cap,
        )
        for day, (total, n) in sorted(day_sums.items())
    )
    return LedgerSummary(
        total_micros=sum(task.total_micros for task in tasks),
        record_count=count,
        tasks=tasks,
        days=days,
        task_cap_micros=task_cap,
        daily_cap_micros=daily_cap,
    )
