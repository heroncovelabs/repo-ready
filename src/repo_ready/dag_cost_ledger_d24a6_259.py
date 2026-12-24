"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` tracks spend against one workflow budget cap:

* ``reserve(step_id, amount)`` places a hold for a step before it runs.
* ``settle(step_id, actual)`` records the actual charge for a reserved step
  and releases the unused remainder of its hold back to the budget.
* ``release(step_id)`` cancels a hold entirely (the step never ran).

Balances always satisfy ``available = cap - reserved - settled``, and a
reservation is refused if it would push ``reserved + settled`` past the cap.
All amounts are :class:`decimal.Decimal` values rounded half-up to whole
cents; floats are rejected so results are exact and deterministic.  Every
successful operation appends an :class:`AuditEntry` carrying a sequence
number and the resulting :class:`BalanceSnapshot`.  Only the Python standard
library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from enum import Enum

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "StepStatus",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Raised when an operation would violate the ledger's invariants."""


class StepStatus(str, Enum):
    RESERVED = "reserved"
    SETTLED = "settled"
    RELEASED = "released"


@dataclass(frozen=True)
class BalanceSnapshot:
    cap: Decimal
    reserved: Decimal
    settled: Decimal
    released: Decimal
    available: Decimal

    def to_dict(self) -> dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "released": str(self.released),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot


@dataclass
class _Step:
    reserved: Decimal
    status: StepStatus = StepStatus.RESERVED
    settled: Decimal = _ZERO
    released: Decimal = _ZERO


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


class WorkflowCostLedger:
    def __init__(self, workflow_id: str, workflow_cap_usd: object) -> None:
        if not workflow_id:
            raise LedgerError("workflow_id must be a non-empty string")
        self.workflow_id = workflow_id
        self.cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._audit: list[AuditEntry] = []

    def reserve(self, step_id: str, amount: object) -> Decimal:
        """Hold ``amount`` for ``step_id``; return the rounded hold."""
        hold = _to_cents("amount", amount)
        if not step_id:
            raise LedgerError("step_id must be a non-empty string")
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = _Step(reserved=hold)
        self._record("reserve", step_id, hold, _ZERO)
        return hold

    def settle(self, step_id: str, actual: object) -> Decimal:
        """Charge ``actual`` against the step's hold; return the released remainder."""
        charge = _to_cents("actual", actual)
        step = self._open_step(step_id, "settle")
        if charge > step.reserved:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its reservation {step.reserved}"
            )
        step.status = StepStatus.SETTLED
        step.settled = charge
        step.released = step.reserved - charge
        self._record("settle", step_id, charge, step.released)
        return step.released

    def release(self, step_id: str) -> Decimal:
        """Cancel the step's hold without charging; return the released amount."""
        step = self._open_step(step_id, "release")
        step.status = StepStatus.RELEASED
        step.released = step.reserved
        self._record("release", step_id, _ZERO, step.released)
        return step.released

    def step_status(self, step_id: str) -> StepStatus:
        if step_id not in self._steps:
            raise LedgerError(f"step {step_id!r} has no reservation")
        return self._steps[step_id].status

    def snapshot(self) -> BalanceSnapshot:
        reserved = sum(
            (s.reserved for s in self._steps.values() if s.status is StepStatus.RESERVED), _ZERO
        )
        settled = sum((s.settled for s in self._steps.values()), _ZERO)
        released = sum((s.released for s in self._steps.values()), _ZERO)
        return BalanceSnapshot(
            cap=self.cap,
            reserved=reserved,
            settled=settled,
            released=released,
            available=self.cap - reserved - settled,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def _open_step(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: it has no reservation")
        if step.status is not StepStatus.RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: it is already {step.status.value}")
        return step

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> None:
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                balance=self.snapshot(),
            )
        )
