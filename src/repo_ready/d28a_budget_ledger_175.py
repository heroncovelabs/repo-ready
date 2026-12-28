"""Per-task USD spend ledger with exact microdollar arithmetic (variant d28a-175).

``build_budget_ledger`` takes spend records shaped like
``{"task_id": "job-1", "day": "2026-12-28", "usd": "0.125"}`` and returns a
:class:`BudgetLedger` with per-task totals, daily rollups and cap breach flags.

Amounts are converted to integer microdollars (1 USD = 1_000_000 micros) so
sums are exact.  ``usd`` must be a ``str``, ``int`` or ``Decimal`` with at most
six decimal places; floats are rejected because they cannot represent most
cents exactly.  A total breaches a cap only when it is strictly greater than
the cap.  Task totals are sorted by ``task_id`` and daily totals by ``day``,
so output never depends on input order.
"""

from __future__ import annotations

import datetime as _dt
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

MICROS_PER_USD = 1_000_000


@dataclass(frozen=True)
class SpendRecord:
    """One validated spend entry."""

    task_id: str
    day: str
    micros: int


@dataclass(frozen=True)
class TaskTotal:
    """Summed spend for one task across all days."""

    task_id: str
    micros: int
    record_count: int
    breached: bool


@dataclass(frozen=True)
class DailyTotal:
    """Summed spend for one calendar day across all tasks."""

    day: str
    micros: int
    record_count: int
    breached: bool


@dataclass(frozen=True)
class BudgetLedger:
    """Aggregated spend with optional caps (``None`` means uncapped)."""

    total_micros: int
    record_count: int
    task_cap_micros: int | None
    daily_cap_micros: int | None
    tasks: tuple[TaskTotal, ...]
    days: tuple[DailyTotal, ...]

    @property
    def breached_tasks(self) -> tuple[str, ...]:
        """Return the ids of tasks whose total exceeds the task cap."""
        return tuple(t.task_id for t in self.tasks if t.breached)

    @property
    def breached_days(self) -> tuple[str, ...]:
        """Return the days whose total exceeds the daily cap."""
        return tuple(d.day for d in self.days if d.breached)


def usd_to_micros(value: object) -> int:
    """Convert a non-negative USD amount to exact integer microdollars.

    Raises ``TypeError`` for unsupported types (including ``bool`` and
    ``float``) and ``ValueError`` for malformed, non-finite, negative or
    sub-microdollar amounts.
    """
    if isinstance(value, bool) or not isinstance(value, (str, int, Decimal)):
        raise TypeError(f"usd amount must be a str, int or Decimal, got {type(value).__name__}")
    try:
        amount = Decimal(value.strip() if isinstance(value, str) else value)
    except InvalidOperation:
        raise ValueError(f"usd amount is not a number: {value!r}") from None
    if not amount.is_finite():
        raise ValueError(f"usd amount must be finite: {value!r}")
    if amount < 0:
        raise ValueError(f"usd amount must be non-negative: {value!r}")
    # Integer ratio arithmetic avoids Decimal context rounding on large values.
    numerator, denominator = amount.as_integer_ratio()
    micros, remainder = divmod(numerator * MICROS_PER_USD, denominator)
    if remainder:
        raise ValueError(f"usd amount has more than 6 decimal places: {value!r}")
    return micros


def parse_spend_record(raw: object) -> SpendRecord:
    """Validate one raw mapping and return a :class:`SpendRecord`."""
    if not isinstance(raw, Mapping):
        raise TypeError(f"spend record must be a mapping, got {type(raw).__name__}")
    for key in ("task_id", "day", "usd"):
        if key not in raw:
            raise ValueError(f"spend record is missing {key!r}")
    task_id = raw["task_id"]
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError("task_id must be a non-empty string")
    return SpendRecord(task_id=task_id.strip(), day=_parse_day(raw["day"]), micros=usd_to_micros(raw["usd"]))


def build_budget_ledger(
    records: Iterable[object],
    *,
    task_cap_usd: object = None,
    daily_cap_usd: object = None,
) -> BudgetLedger:
    """Aggregate ``records`` into per-task and per-day totals with cap flags.

    Caps accept the same types as ``usd`` amounts, or ``None`` for no cap.
    Errors from a malformed record are re-raised with its zero-based index.
    """
    task_cap = None if task_cap_usd is None else usd_to_micros(task_cap_usd)
    daily_cap = None if daily_cap_usd is None else usd_to_micros(daily_cap_usd)

    task_sums: dict[str, list[int]] = {}
    day_sums: dict[str, list[int]] = {}
    total = 0
    count = 0
    for index, raw in enumerate(records):
        try:
            record = parse_spend_record(raw)
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from None
        for sums, key in ((task_sums, record.task_id), (day_sums, record.day)):
            entry = sums.setdefault(key, [0, 0])
            entry[0] += record.micros
            entry[1] += 1
        total += record.micros
        count += 1

    return BudgetLedger(
        total_micros=total,
        record_count=count,
        task_cap_micros=task_cap,
        daily_cap_micros=daily_cap,
        tasks=tuple(
            TaskTotal(task_id=key, micros=micros, record_count=n, breached=_exceeds(micros, task_cap))
            for key, (micros, n) in sorted(task_sums.items())
        ),
        days=tuple(
            DailyTotal(day=key, micros=micros, record_count=n, breached=_exceeds(micros, daily_cap))
            for key, (micros, n) in sorted(day_sums.items())
        ),
    )


def format_micros(micros: int) -> str:
    """Render integer microdollars as a ``$`` string with six decimals."""
    if isinstance(micros, bool) or not isinstance(micros, int):
        raise TypeError("micros must be an int")
    sign = "-" if micros < 0 else ""
    whole, frac = divmod(abs(micros), MICROS_PER_USD)
    return f"{sign}${whole}.{frac:06d}"


def _parse_day(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError(f"day must be an ISO date string, got {type(value).__name__}")
    day = value.strip()
    try:
        parsed = _dt.datetime.strptime(day, "%Y-%m-%d").date()
    except ValueError:
        parsed = None
    # The round trip rejects unpadded forms such as "2026-1-5".
    if parsed is None or parsed.isoformat() != day:
        raise ValueError(f"day is not a valid YYYY-MM-DD date: {value!r}")
    return day


def _exceeds(micros: int, cap: int | None) -> bool:
    return cap is not None and micros > cap
