"""Aggregate per-task USD spend records into exact microdollar ledgers.

Each spend record is a task identifier, an ISO calendar day, and a
non-negative integer amount in microdollars (1 USD = 1_000_000 microdollars).
All sums are plain integer additions, so totals are exact.

Public API
----------
- :class:`SpendRecord`: one validated spend record.
- :func:`parse_record`: validate a mapping into a :class:`SpendRecord`.
- :func:`build_ledger`: aggregate records into per-task totals and daily
  rollups, flagging totals that exceed optional caps.

Output ordering is deterministic: tasks are sorted by ``task_id`` and days
are sorted by ISO date.  Cap breaches are strict: a total equal to its cap is
not a breach.

The module is pure: it has no side effects and uses only the standard library.
"""

from __future__ import annotations

import datetime as _dt
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "LedgerError",
    "SpendRecord",
    "TaskTotal",
    "DayTotal",
    "Ledger",
    "parse_record",
    "build_ledger",
]

_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_RECORD_KEYS = frozenset({"task_id", "day", "microdollars"})


class LedgerError(ValueError):
    """Raised when a spend record or cap is malformed."""


@dataclass(frozen=True)
class SpendRecord:
    """One spend event: ``microdollars`` spent on ``task_id`` on ``day``."""

    task_id: str
    day: str
    microdollars: int

    def __post_init__(self) -> None:
        _check_task_id(self.task_id)
        _check_day(self.day)
        _check_amount(self.microdollars, "microdollars")


@dataclass(frozen=True)
class TaskTotal:
    """Total spend for one task, with cap status when a cap was given."""

    task_id: str
    total_microdollars: int
    record_count: int
    cap_microdollars: int | None = None
    over_cap: bool = False


@dataclass(frozen=True)
class DayTotal:
    """Total spend across all tasks for one calendar day."""

    day: str
    total_microdollars: int
    record_count: int
    cap_microdollars: int | None = None
    over_cap: bool = False


@dataclass(frozen=True)
class Ledger:
    """Result of :func:`build_ledger`: task totals and daily rollups."""

    tasks: tuple[TaskTotal, ...] = field(default_factory=tuple)
    days: tuple[DayTotal, ...] = field(default_factory=tuple)

    @property
    def total_microdollars(self) -> int:
        return sum(t.total_microdollars for t in self.tasks)

    @property
    def breaches(self) -> tuple[TaskTotal | DayTotal, ...]:
        """All task and day totals whose cap was exceeded."""
        return tuple(x for x in (*self.tasks, *self.days) if x.over_cap)


def _check_task_id(value: object) -> None:
    if not isinstance(value, str):
        raise LedgerError(f"task_id must be a string, got {type(value).__name__}")
    if not value or value != value.strip():
        raise LedgerError("task_id must be non-empty with no surrounding whitespace")


def _check_day(value: object) -> None:
    if not isinstance(value, str):
        raise LedgerError(f"day must be a string, got {type(value).__name__}")
    if not _DAY_RE.match(value):
        raise LedgerError(f"day must be an ISO date YYYY-MM-DD, got {value!r}")
    try:
        _dt.date.fromisoformat(value)
    except ValueError as exc:
        raise LedgerError(f"day is not a valid calendar date: {value!r}") from exc


def _check_amount(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise LedgerError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise LedgerError(f"{name} must be >= 0, got {value}")


def _check_cap(value: object, label: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise LedgerError(f"cap for {label} must be an int or None, got {type(value).__name__}")
    if value < 0:
        raise LedgerError(f"cap for {label} must be >= 0, got {value}")


def parse_record(obj: object) -> SpendRecord:
    """Validate a mapping with keys ``task_id``, ``day``, ``microdollars``.

    Missing or unexpected keys raise :class:`LedgerError`.
    """
    if not isinstance(obj, Mapping):
        raise LedgerError(f"record must be a mapping, got {type(obj).__name__}")
    keys = set(obj.keys())
    missing = _RECORD_KEYS - keys
    if missing:
        raise LedgerError(f"record missing keys: {sorted(missing)}")
    extra = keys - _RECORD_KEYS
    if extra:
        raise LedgerError(f"record has unexpected keys: {sorted(map(str, extra))}")
    return SpendRecord(obj["task_id"], obj["day"], obj["microdollars"])


def _coerce(records: Iterable[object]) -> list[SpendRecord]:
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise LedgerError("records must be an iterable of SpendRecord or mappings")
    out: list[SpendRecord] = []
    for index, item in enumerate(records):
        try:
            if isinstance(item, SpendRecord):
                out.append(item)
            else:
                out.append(parse_record(item))
        except LedgerError as exc:
            raise LedgerError(f"record {index}: {exc}") from None
    return out


def build_ledger(
    records: Iterable[SpendRecord | Mapping[str, object]],
    task_caps: Mapping[str, int] | None = None,
    daily_cap: int | None = None,
) -> Ledger:
    """Aggregate spend records into per-task totals and daily rollups.

    ``task_caps`` maps task ids to a microdollar cap; a task whose total is
    strictly greater than its cap is flagged ``over_cap``.  ``daily_cap``
    applies the same rule to each day's total across all tasks.  An empty
    record iterable yields an empty :class:`Ledger`.
    """
    items = _coerce(records)

    caps: dict[str, int] = {}
    if task_caps is not None:
        if not isinstance(task_caps, Mapping):
            raise LedgerError("task_caps must be a mapping of task_id to int")
        for task_id, cap in task_caps.items():
            _check_task_id(task_id)
            _check_cap(cap, repr(task_id))
            caps[task_id] = cap
    _check_cap(daily_cap, "daily total")

    task_sums: dict[str, list[int]] = {}
    day_sums: dict[str, list[int]] = {}
    for rec in items:
        t = task_sums.setdefault(rec.task_id, [0, 0])
        t[0] += rec.microdollars
        t[1] += 1
        d = day_sums.setdefault(rec.day, [0, 0])
        d[0] += rec.microdollars
        d[1] += 1

    tasks = tuple(
        TaskTotal(
            task_id=task_id,
            total_microdollars=total,
            record_count=count,
            cap_microdollars=caps.get(task_id),
            over_cap=caps.get(task_id) is not None and total > caps[task_id],
        )
        for task_id, (total, count) in sorted(task_sums.items())
    )
    days = tuple(
        DayTotal(
            day=day,
            total_microdollars=total,
            record_count=count,
            cap_microdollars=daily_cap,
            over_cap=daily_cap is not None and total > daily_cap,
        )
        for day, (total, count) in sorted(day_sums.items())
    )
    return Ledger(tasks=tasks, days=days)
