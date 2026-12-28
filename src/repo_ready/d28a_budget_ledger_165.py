"""Aggregate per-task USD spend records into an exact budget ledger (variant d28a-165).

Inputs
------
Each spend record names a task, the calendar day the spend was incurred and a
non-negative USD amount.  Records may be given as :class:`SpendRecord`
instances or as mappings with exactly the keys ``task_id``, ``day`` and
``amount_usd``.  ``day`` is a :class:`datetime.date` or an ISO ``YYYY-MM-DD``
string; ``amount_usd`` is a :class:`decimal.Decimal`, ``int`` or ``str`` with
at most six decimal places.  Floats and bools are rejected so that sums are
exact.

Model
-----
Amounts are converted to integer microdollars (1 USD = 1,000,000 micros) and
summed with plain integer arithmetic.  The ledger reports:

* per-task totals, sorted by ``task_id``;
* daily rollups, sorted by day;
* cap breach flags: a total breaches its cap only when it is strictly greater
  than the cap, so spending exactly the cap is allowed.

Task caps for tasks without records are validated but otherwise ignored.  The
module only uses the Python standard library and has no side effects.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation

__all__ = [
    "MICROS_PER_USD",
    "DailyTotal",
    "LedgerSummary",
    "SpendRecord",
    "TaskTotal",
    "parse_record",
    "summarize_ledger",
    "usd_to_micros",
]

MICROS_PER_USD = 1_000_000
_RECORD_KEYS = frozenset({"task_id", "day", "amount_usd"})


def usd_to_micros(value: object, *, name: str = "amount_usd") -> int:
    """Convert a USD amount to exact integer microdollars.

    Raises :class:`TypeError` for unsupported types and :class:`ValueError`
    for malformed, non-finite, negative or sub-microdollar amounts.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        amount = Decimal(value.strip() if isinstance(value, str) else value)
    except InvalidOperation:
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    if not amount.is_finite():
        raise ValueError(f"{name} must be finite, got {value!r}")
    if amount < 0:
        raise ValueError(f"{name} must not be negative, got {value!r}")
    micros = amount * MICROS_PER_USD
    if micros != micros.to_integral_value():
        raise ValueError(f"{name} has more than 6 decimal places: {value!r}")
    return int(micros)


def _check_task_id(task_id: object) -> str:
    if not isinstance(task_id, str):
        raise TypeError(f"task_id must be a str, got {type(task_id).__name__}")
    if not task_id.strip():
        raise ValueError("task_id must be a non-empty string")
    return task_id


def _check_day(day: object) -> date:
    # datetime is a date subclass; reject it so a time of day never leaks in.
    if type(day) is date:
        return day
    if isinstance(day, str):
        try:
            parsed = date.fromisoformat(day)
        except ValueError:
            parsed = None
        # fromisoformat also accepts forms such as "20240101"; require the canonical one.
        if parsed is None or parsed.isoformat() != day:
            raise ValueError(f"day must be an ISO YYYY-MM-DD date, got {day!r}")
        return parsed
    raise TypeError(f"day must be a date or ISO date string, got {type(day).__name__}")


@dataclass(frozen=True)
class SpendRecord:
    """One validated spend entry, with the amount held in microdollars."""

    task_id: str
    day: date
    micros: int

    def __post_init__(self) -> None:
        _check_task_id(self.task_id)
        if type(self.day) is not date:
            raise TypeError(f"day must be a date, got {type(self.day).__name__}")
        if isinstance(self.micros, bool) or not isinstance(self.micros, int):
            raise TypeError(f"micros must be an int, got {type(self.micros).__name__}")
        if self.micros < 0:
            raise ValueError(f"micros must not be negative, got {self.micros}")


@dataclass(frozen=True)
class TaskTotal:
    """Total spend for one task and whether it exceeds the task's cap."""

    task_id: str
    micros: int
    record_count: int
    cap_micros: int | None
    breached: bool


@dataclass(frozen=True)
class DailyTotal:
    """Total spend across all tasks for one day and whether it exceeds the daily cap."""

    day: date
    micros: int
    record_count: int
    breached: bool


@dataclass(frozen=True)
class LedgerSummary:
    """Aggregated ledger with deterministically ordered rollups."""

    total_micros: int
    record_count: int
    tasks: tuple[TaskTotal, ...]
    days: tuple[DailyTotal, ...]

    @property
    def breached_task_ids(self) -> tuple[str, ...]:
        return tuple(task.task_id for task in self.tasks if task.breached)

    @property
    def breached_days(self) -> tuple[date, ...]:
        return tuple(day.day for day in self.days if day.breached)


def parse_record(raw: Mapping[str, object]) -> SpendRecord:
    """Validate a raw mapping and convert it to a :class:`SpendRecord`."""
    if not isinstance(raw, Mapping):
        raise TypeError(f"record must be a mapping, got {type(raw).__name__}")
    missing = sorted(_RECORD_KEYS - raw.keys())
    if missing:
        raise ValueError(f"record is missing keys: {', '.join(missing)}")
    unknown = sorted(str(key) for key in raw.keys() - _RECORD_KEYS)
    if unknown:
        raise ValueError(f"record has unknown keys: {', '.join(unknown)}")
    return SpendRecord(
        task_id=_check_task_id(raw["task_id"]),
        day=_check_day(raw["day"]),
        micros=usd_to_micros(raw["amount_usd"]),
    )


def _coerce_record(index: int, record: object) -> SpendRecord:
    if isinstance(record, SpendRecord):
        return record
    try:
        return parse_record(record)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"record {index}: {exc}") from None


def _parse_task_caps(task_caps: Mapping[str, object] | None) -> dict[str, int]:
    if task_caps is None:
        return {}
    if not isinstance(task_caps, Mapping):
        raise TypeError(f"task_caps must be a mapping, got {type(task_caps).__name__}")
    caps: dict[str, int] = {}
    for task_id, cap in task_caps.items():
        _check_task_id(task_id)
        caps[task_id] = usd_to_micros(cap, name=f"cap for task {task_id!r}")
    return caps


def summarize_ledger(
    records: Iterable[SpendRecord | Mapping[str, object]],
    *,
    task_caps: Mapping[str, object] | None = None,
    daily_cap: object | None = None,
) -> LedgerSummary:
    """Aggregate spend records into per-task totals and daily rollups.

    ``task_caps`` maps task ids to USD caps and ``daily_cap`` is a USD cap
    applied to each day's total; both use the same amount rules as records.
    """
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError(f"records must be an iterable of records, got {type(records).__name__}")
    caps = _parse_task_caps(task_caps)
    daily_cap_micros = None if daily_cap is None else usd_to_micros(daily_cap, name="daily_cap")

    task_sums: dict[str, list[int]] = {}
    day_sums: dict[date, list[int]] = {}
    count = 0
    for index, raw in enumerate(records):
        record = _coerce_record(index, raw)
        task_bucket = task_sums.setdefault(record.task_id, [0, 0])
        day_bucket = day_sums.setdefault(record.day, [0, 0])
        for bucket in (task_bucket, day_bucket):
            bucket[0] += record.micros
            bucket[1] += 1
        count += 1

    tasks = tuple(
        TaskTotal(
            task_id=task_id,
            micros=micros,
            record_count=n,
            cap_micros=caps.get(task_id),
            breached=task_id in caps and micros > caps[task_id],
        )
        for task_id, (micros, n) in sorted(task_sums.items())
    )
    days = tuple(
        DailyTotal(
            day=day,
            micros=micros,
            record_count=n,
            breached=daily_cap_micros is not None and micros > daily_cap_micros,
        )
        for day, (micros, n) in sorted(day_sums.items())
    )
    return LedgerSummary(
        total_micros=sum(task.micros for task in tasks),
        record_count=count,
        tasks=tasks,
        days=days,
    )
