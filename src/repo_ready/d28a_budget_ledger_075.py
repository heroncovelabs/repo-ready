"""Aggregate per-task USD spend records in exact integer microdollars.

Amounts are integers counting millionths of a dollar (1 USD = 1_000_000
microdollars), so sums are exact and never involve floats.

Public API
----------
:class:`SpendRecord`
    One validated spend event: ``task_id``, ``day`` (ISO ``YYYY-MM-DD``) and
    ``microdollars`` (non-negative int).
:func:`parse_record`
    Build a :class:`SpendRecord` from a mapping, rejecting missing, extra or
    malformed fields.
:func:`aggregate_by_task`
    Per-task totals, sorted by ``task_id``.
:func:`rollup_daily`
    Per-day totals, sorted by ``day``.
:func:`find_cap_breaches`
    Tasks and days whose totals strictly exceed a cap, sorted by
    ``(scope, key)``.  A total equal to its cap is not a breach.

All functions are pure: they do not mutate their inputs, perform no I/O and
use only the Python standard library.  Invalid input raises
:class:`LedgerError` (a ``ValueError``) with a message naming the field.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from typing import Literal

__all__ = [
    "CapBreach",
    "DailyRollup",
    "LedgerError",
    "SpendRecord",
    "TaskTotal",
    "aggregate_by_task",
    "find_cap_breaches",
    "parse_record",
    "rollup_daily",
]

MICRODOLLARS_PER_USD = 1_000_000
_RECORD_FIELDS = frozenset({"task_id", "day", "microdollars"})


class LedgerError(ValueError):
    """Raised when a spend record or cap is malformed."""


@dataclass(frozen=True)
class SpendRecord:
    task_id: str
    day: str
    microdollars: int

    def __post_init__(self) -> None:
        _check_task_id(self.task_id)
        _check_day(self.day)
        _check_microdollars(self.microdollars, "microdollars")


@dataclass(frozen=True)
class TaskTotal:
    task_id: str
    total_microdollars: int
    record_count: int


@dataclass(frozen=True)
class DailyRollup:
    day: str
    total_microdollars: int
    record_count: int


@dataclass(frozen=True)
class CapBreach:
    scope: Literal["task", "day"]
    key: str
    total_microdollars: int
    cap_microdollars: int

    @property
    def excess_microdollars(self) -> int:
        return self.total_microdollars - self.cap_microdollars


def _check_task_id(value: object) -> None:
    if not isinstance(value, str):
        raise LedgerError(f"task_id must be a str, got {type(value).__name__}")
    if not value or value != value.strip():
        raise LedgerError("task_id must be non-empty with no surrounding whitespace")


def _check_day(value: object) -> None:
    if not isinstance(value, str):
        raise LedgerError(f"day must be a str, got {type(value).__name__}")
    if len(value) != 10 or value[4] != "-" or value[7] != "-":
        raise LedgerError(f"day must be YYYY-MM-DD, got {value!r}")
    try:
        date.fromisoformat(value)
    except ValueError:
        raise LedgerError(f"day must be a valid calendar date, got {value!r}") from None


def _check_microdollars(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise LedgerError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise LedgerError(f"{name} must be >= 0, got {value}")


def parse_record(data: Mapping[str, object]) -> SpendRecord:
    """Build a :class:`SpendRecord` from a mapping with exactly the required keys."""
    if not isinstance(data, Mapping):
        raise LedgerError(f"record must be a mapping, got {type(data).__name__}")
    keys = set(data.keys())
    missing = sorted(_RECORD_FIELDS - keys)
    if missing:
        raise LedgerError(f"record is missing fields: {', '.join(missing)}")
    extra = sorted(str(k) for k in keys - _RECORD_FIELDS)
    if extra:
        raise LedgerError(f"record has unknown fields: {', '.join(extra)}")
    return SpendRecord(
        task_id=data["task_id"],  # type: ignore[arg-type]
        day=data["day"],  # type: ignore[arg-type]
        microdollars=data["microdollars"],  # type: ignore[arg-type]
    )


def _validated(records: Iterable[SpendRecord]) -> list[SpendRecord]:
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise LedgerError("records must be an iterable of SpendRecord")
    out: list[SpendRecord] = []
    for index, record in enumerate(records):
        if not isinstance(record, SpendRecord):
            raise LedgerError(
                f"records[{index}] must be a SpendRecord, got {type(record).__name__}"
            )
        out.append(record)
    return out


def aggregate_by_task(records: Iterable[SpendRecord]) -> tuple[TaskTotal, ...]:
    """Sum spend per task.  Empty input gives an empty tuple."""
    totals: dict[str, int] = {}
    counts: dict[str, int] = {}
    for record in _validated(records):
        totals[record.task_id] = totals.get(record.task_id, 0) + record.microdollars
        counts[record.task_id] = counts.get(record.task_id, 0) + 1
    return tuple(
        TaskTotal(task_id=task_id, total_microdollars=totals[task_id], record_count=counts[task_id])
        for task_id in sorted(totals)
    )


def rollup_daily(records: Iterable[SpendRecord]) -> tuple[DailyRollup, ...]:
    """Sum spend per calendar day.  Empty input gives an empty tuple."""
    totals: dict[str, int] = {}
    counts: dict[str, int] = {}
    for record in _validated(records):
        totals[record.day] = totals.get(record.day, 0) + record.microdollars
        counts[record.day] = counts.get(record.day, 0) + 1
    return tuple(
        DailyRollup(day=day, total_microdollars=totals[day], record_count=counts[day])
        for day in sorted(totals)
    )


def _check_caps(caps: Mapping[str, int], label: str) -> None:
    if not isinstance(caps, Mapping):
        raise LedgerError(f"{label} must be a mapping")
    for key, cap in caps.items():
        if label == "task_caps":
            _check_task_id(key)
        else:
            _check_day(key)
        _check_microdollars(cap, f"{label}[{key!r}]")


def find_cap_breaches(
    records: Iterable[SpendRecord],
    task_caps: Mapping[str, int] | None = None,
    daily_cap: int | None = None,
) -> tuple[CapBreach, ...]:
    """Flag tasks whose total exceeds their cap and days whose total exceeds ``daily_cap``.

    ``task_caps`` maps task_id to a cap in microdollars; tasks without a cap are
    not checked.  ``daily_cap`` applies to every day when given.  Results are
    sorted by ``(scope, key)`` with ``"day"`` before ``"task"``.
    """
    items = _validated(records)
    if task_caps is None:
        task_caps = {}
    _check_caps(task_caps, "task_caps")
    caps = dict(task_caps)
    if daily_cap is not None:
        _check_microdollars(daily_cap, "daily_cap")

    breaches: list[CapBreach] = []
    if daily_cap is not None:
        for rollup in rollup_daily(items):
            if rollup.total_microdollars > daily_cap:
                breaches.append(
                    CapBreach("day", rollup.day, rollup.total_microdollars, daily_cap)
                )
    for total in aggregate_by_task(items):
        cap = caps.get(total.task_id)
        if cap is not None and total.total_microdollars > cap:
            breaches.append(
                CapBreach("task", total.task_id, total.total_microdollars, cap)
            )
    breaches.sort(key=lambda b: (b.scope, b.key))
    return tuple(breaches)
