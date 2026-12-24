"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` is created with a ``workflow_cap_usd`` budget.
Each workflow step first *reserves* an amount, which is held against the cap.
The step is later either *settled* with its actual charge (the unused part of
the hold is released back to the budget) or *released* entirely when the step
is cancelled.  Every step moves through exactly one transition::

    reserved -> settled
    reserved -> released

Invariant::

    available = cap - reserved - settled >= 0

All amounts are :class:`decimal.Decimal` rounded half-up to whole cents;
floats are rejected so results are exact and deterministic.  Every successful
operation appends an :class:`AuditEntry` with a monotonically increasing
sequence number and the balance snapshot taken after the operation.  Only the
Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "CostLedgerError",
    "WorkflowCostLedger",
    "to_cents",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")

_RESERVED = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class CostLedgerError(ValueError):
    """Raised when an operation would violate the ledger's rules."""


def to_cents(value: object, name: str = "amount") -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise CostLedgerError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise CostLedgerError(f"{name} must be finite, got {value!r}")
    if number < 0:
        raise CostLedgerError(f"{name} must not be negative, got {value!r}")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time view of the workflow budget."""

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
class AuditEntry:
    """One successful ledger operation, in the order it was applied."""

    seq: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot


@dataclass
class _StepHold:
    reserved: Decimal
    status: str = _RESERVED


class WorkflowCostLedger:
    """Track reservation holds and settled charges against a workflow cap."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._steps: dict[str, _StepHold] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._audit: list[AuditEntry] = []

    @property
    def available(self) -> Decimal:
        return self._cap - self._reserved - self._settled

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self.available,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold of ``amount`` for ``step_id`` against the cap."""
        _check_step_id(step_id)
        hold = to_cents(amount)
        if step_id in self._steps:
            raise CostLedgerError(f"step {step_id!r} already has a reservation")
        if hold > self.available:
            raise CostLedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {self.available}"
            )
        self._steps[step_id] = _StepHold(reserved=hold)
        self._reserved += hold
        return self._record("reserve", step_id, hold, _ZERO)

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Charge ``actual`` for ``step_id`` and release the rest of its hold."""
        step = self._open_step(step_id, "settle")
        charge = to_cents(actual, "actual")
        if charge > step.reserved:
            raise CostLedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its reservation {step.reserved}"
            )
        remainder = step.reserved - charge
        step.status = _SETTLED
        self._reserved -= step.reserved
        self._settled += charge
        self._released += remainder
        return self._record("settle", step_id, charge, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel ``step_id`` and return its whole hold to the budget."""
        step = self._open_step(step_id, "release")
        step.status = _RELEASED
        self._reserved -= step.reserved
        self._released += step.reserved
        return self._record("release", step_id, _ZERO, step.reserved)

    def _open_step(self, step_id: str, action: str) -> _StepHold:
        _check_step_id(step_id)
        step = self._steps.get(step_id)
        if step is None:
            raise CostLedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if step.status != _RESERVED:
            raise CostLedgerError(f"cannot {action} step {step_id!r}: already {step.status}")
        return step

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> BalanceSnapshot:
        balance = self.snapshot()
        self._audit.append(
            AuditEntry(
                seq=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                balance=balance,
            )
        )
        return balance


def _check_step_id(step_id: object) -> None:
    if not isinstance(step_id, str) or not step_id:
        raise CostLedgerError(f"step_id must be a non-empty string, got {step_id!r}")
