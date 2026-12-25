"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step runs
it *reserves* a hold against the cap; when it finishes the hold is *settled*
with the actual charge and any unused remainder is released back to the
available balance.  A hold may also be *released* outright if the step never
runs.  Each step moves through ``reserved -> settled`` or
``reserved -> released`` exactly once::

    available = cap - reserved - settled

All amounts are :class:`decimal.Decimal` rounded half-up to whole cents;
floats are rejected so results are exact and deterministic.  Every successful
operation appends an :class:`AuditEntry` carrying a monotonically increasing
sequence number and the balance snapshot after the operation.  Only the
Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "StepState",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Raised when an operation would violate the ledger's invariants."""


class StepState:
    RESERVED = "reserved"
    SETTLED = "settled"
    RELEASED = "released"


@dataclass(frozen=True)
class BalanceSnapshot:
    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def to_dict(self) -> dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    seq: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot

    def to_dict(self) -> dict[str, object]:
        return {
            "seq": self.seq,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "released": str(self.released),
            "balance": self.balance.to_dict(),
        }


@dataclass
class _Step:
    hold: Decimal
    state: str
    charge: Decimal = _ZERO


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
    """Budget ledger tracking holds, settled charges and released remainders."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._audit: list[AuditEntry] = []

    @property
    def released_usd(self) -> Decimal:
        """Total of hold remainders returned to the available balance."""
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step_state(self, step_id: str) -> str | None:
        step = self._steps.get(step_id)
        return step.state if step else None

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self._cap - self._reserved - self._settled,
        )

    def reserve(self, step_id: str, amount_usd: object) -> BalanceSnapshot:
        """Place a hold for ``step_id``; refuses holds beyond the available balance."""
        amount = _to_cents("amount_usd", amount_usd)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if amount > available:
            raise LedgerError(
                f"reserving {amount} for step {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = _Step(hold=amount, state=StepState.RESERVED)
        self._reserved += amount
        return self._record("reserve", step_id, amount, _ZERO)

    def settle(self, step_id: str, actual_usd: object) -> BalanceSnapshot:
        """Charge ``actual_usd`` against the step's hold and release the remainder."""
        actual = _to_cents("actual_usd", actual_usd)
        step = self._open_step(step_id, "settle")
        if actual > step.hold:
            raise LedgerError(
                f"actual charge {actual} for step {step_id!r} exceeds its hold {step.hold}"
            )
        remainder = step.hold - actual
        step.state = StepState.SETTLED
        step.charge = actual
        self._reserved -= step.hold
        self._settled += actual
        self._released += remainder
        return self._record("settle", step_id, actual, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the step's hold entirely without charging it."""
        step = self._open_step(step_id, "release")
        step.state = StepState.RELEASED
        self._reserved -= step.hold
        self._released += step.hold
        return self._record("release", step_id, _ZERO, step.hold)

    def _open_step(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if step.state != StepState.RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {step.state}")
        return step

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal
    ) -> BalanceSnapshot:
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
