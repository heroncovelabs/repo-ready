"""Exact-Decimal cost ledger for a multi-step workflow with reservation holds.

A :class:`WorkflowCostLedger` is created with a ``workflow_cap_usd`` budget.
Each workflow step first *reserves* a hold against the cap, then is either
*settled* with its actual charge (any unused part of the hold is released
back to the available budget) or *released* entirely without a charge.

Invariants::

    reserved  = sum of holds on steps that are still open
    settled   = sum of actual charges on settled steps
    available = cap - reserved - settled  (never negative)

All amounts are :class:`decimal.Decimal` rounded half-up to cents; floats and
booleans are rejected so arithmetic stays exact.  Every successful operation
appends an :class:`AuditEntry` with a monotonically increasing sequence number
and the balance snapshot after the operation.  Only the standard library is
used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "WorkflowCostLedger",
    "to_cents",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")

_RESERVED = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Raised for invalid amounts or ledger operations."""


class OverBudgetError(LedgerError):
    """Raised when an operation would commit more than the workflow cap."""


class InvalidTransitionError(LedgerError):
    """Raised when a step operation is not allowed in the step's state."""


def to_cents(value: object) -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, (bool, float)) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"amount must be Decimal, int or str, got {type(value).__name__}")
    try:
        amount = Decimal(value)
    except InvalidOperation:
        raise LedgerError(f"amount is not a valid decimal: {value!r}") from None
    if not amount.is_finite():
        raise LedgerError(f"amount must be finite: {value!r}")
    if amount < 0:
        raise LedgerError(f"amount must not be negative: {value!r}")
    return amount.quantize(_CENTS, rounding=ROUND_HALF_UP)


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
    hold: Decimal
    state: str = _RESERVED
    charge: Decimal = _ZERO


class WorkflowCostLedger:
    """Track reservations, settlements and releases against a workflow cap."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents(workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._audit: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self._cap - self._reserved - self._settled,
        )

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold of ``amount`` for ``step_id`` against the cap."""
        hold = to_cents(amount)
        if step_id in self._steps:
            raise InvalidTransitionError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise OverBudgetError(
                f"reserving {hold} for {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._reserved += hold
        return self._record("reserve", step_id, hold, _ZERO)

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Charge ``actual`` to a reserved step and release the unused hold."""
        charge = to_cents(actual)
        step = self._open_step(step_id, "settle")
        if charge > step.hold:
            raise OverBudgetError(
                f"actual charge {charge} for {step_id!r} exceeds its hold {step.hold}"
            )
        remainder = step.hold - charge
        step.state = _SETTLED
        step.charge = charge
        self._reserved -= step.hold
        self._settled += charge
        self._released += remainder
        return self._record("settle", step_id, charge, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel a reserved step, returning its whole hold to the budget."""
        step = self._open_step(step_id, "release")
        step.state = _RELEASED
        self._reserved -= step.hold
        self._released += step.hold
        return self._record("release", step_id, _ZERO, step.hold)

    def _open_step(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise InvalidTransitionError(f"cannot {action} unreserved step {step_id!r}")
        if step.state != _RESERVED:
            raise InvalidTransitionError(f"cannot {action} step {step_id!r}: already {step.state}")
        return step

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> BalanceSnapshot:
        balance = self.snapshot()
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                balance=balance,
            )
        )
        return balance
