"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` tracks one workflow's budget cap
(``workflow_cap_usd``) and the lifecycle of each step's spend:

``reserve``
    Place a hold for a step.  The hold must fit in the available balance.
``settle``
    Record the step's actual charge.  The charge may not exceed the hold;
    any remainder of the hold is released back to the available balance.
``release``
    Cancel a hold without charging anything; the whole hold is released.

Each step id may be reserved once and moves ``reserved -> settled`` or
``reserved -> released``; any other transition raises :class:`LedgerError`.

Amounts are accepted as :class:`decimal.Decimal`, ``int`` or ``str`` (floats
are rejected), must be non-negative, and are rounded half-up to whole cents.
Balances obey ``available = cap - reserved - settled``.  Every successful
operation appends an :class:`AuditEntry` with a sequence number and the
resulting :class:`BalanceSnapshot`, so the log is ordered and deterministic.
Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "StepRecord",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")

RESERVED = "reserved"
SETTLED = "settled"
RELEASED = "released"


class LedgerError(ValueError):
    """Raised for invalid amounts, over-budget holds and invalid transitions."""


def _to_cents(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise LedgerError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise LedgerError(f"{name} must be finite, got {value!r}")
    if number < 0:
        raise LedgerError(f"{name} must not be negative, got {value!r}")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    cap: Decimal
    reserved: Decimal
    settled: Decimal
    released: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "released": str(self.released),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class StepRecord:
    step_id: str
    state: str
    reserved: Decimal
    settled: Decimal
    released: Decimal


@dataclass(frozen=True)
class AuditEntry:
    sequence: int
    action: str
    step_id: str
    amount: Decimal
    snapshot: BalanceSnapshot


class WorkflowCostLedger:
    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, StepRecord] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._audit: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step(self, step_id: str) -> StepRecord:
        if step_id not in self._steps:
            raise LedgerError(f"step {step_id!r} has no reservation")
        return self._steps[step_id]

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self._cap - self._reserved - self._settled,
        )

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        hold = _to_cents("amount", amount)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} is already reserved")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = StepRecord(step_id, RESERVED, hold, _ZERO, _ZERO)
        self._reserved += hold
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        charge = _to_cents("actual", actual)
        record = self._open_step(step_id, "settle")
        if charge > record.reserved:
            raise LedgerError(
                f"settling {charge} for step {step_id!r} exceeds its reservation {record.reserved}"
            )
        remainder = record.reserved - charge
        self._steps[step_id] = StepRecord(step_id, SETTLED, record.reserved, charge, remainder)
        self._reserved -= record.reserved
        self._settled += charge
        self._released += remainder
        return self._record("settle", step_id, charge)

    def release(self, step_id: str) -> BalanceSnapshot:
        record = self._open_step(step_id, "release")
        self._steps[step_id] = StepRecord(step_id, RELEASED, record.reserved, _ZERO, record.reserved)
        self._reserved -= record.reserved
        self._released += record.reserved
        return self._record("release", step_id, record.reserved)

    def _open_step(self, step_id: str, action: str) -> StepRecord:
        record = self._steps.get(step_id)
        if record is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: it has no reservation")
        if record.state != RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: it is already {record.state}")
        return record

    def _record(self, action: str, step_id: str, amount: Decimal) -> BalanceSnapshot:
        snapshot = self.snapshot()
        self._audit.append(AuditEntry(len(self._audit) + 1, action, step_id, amount, snapshot))
        return snapshot
