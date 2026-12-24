"""Exact-Decimal cost ledger for multi-step workflows.

A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step runs
it places a reservation hold; when it finishes the hold is settled at the
actual charge and any unused remainder is released back to the budget.  A
hold may also be released in full if the step never runs::

    available = cap - reserved - settled

Every amount is a :class:`decimal.Decimal` rounded half-up to whole cents;
floats are rejected so the ledger is exact and deterministic.  Each mutation
appends an :class:`AuditEntry` carrying the post-operation
:class:`BalanceSnapshot`.  Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from enum import Enum

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "StepState",
    "WorkflowCostLedger",
    "to_cents",
]

_CENTS = Decimal("0.01")


class LedgerError(ValueError):
    """Raised when an amount or ledger transition is invalid."""


class StepState(str, Enum):
    RESERVED = "reserved"
    SETTLED = "settled"
    RELEASED = "released"


def to_cents(value: object) -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, (bool, float)) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"amount must be Decimal, int or str, got {type(value).__name__}")
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise LedgerError(f"invalid amount: {value!r}") from exc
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
    seq: int
    action: str
    step_id: str
    amount: Decimal
    balance: BalanceSnapshot


@dataclass
class _Step:
    reserved: Decimal
    state: StepState


class WorkflowCostLedger:
    """Track reservation holds and settled charges against a workflow cap."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents(workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step_state(self, step_id: str) -> StepState | None:
        step = self._steps.get(step_id)
        return step.state if step else None

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self._cap - self._reserved - self._settled,
        )

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold of ``amount`` for ``step_id``; refuse if over the cap."""
        hold = to_cents(amount)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = _Step(reserved=hold, state=StepState.RESERVED)
        self._reserved += hold
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: object) -> Decimal:
        """Settle ``step_id`` at ``actual`` and return the released remainder."""
        charge = to_cents(actual)
        step = self._require_reserved(step_id, "settle")
        if charge > step.reserved:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its hold {step.reserved}"
            )
        remainder = step.reserved - charge
        step.state = StepState.SETTLED
        self._reserved -= step.reserved
        self._settled += charge
        self._released += remainder
        self._record("settle", step_id, charge)
        if remainder:
            self._record("release_remainder", step_id, remainder)
        return remainder

    def release(self, step_id: str) -> Decimal:
        """Cancel the hold for ``step_id`` without charging; return the amount freed."""
        step = self._require_reserved(step_id, "release")
        step.state = StepState.RELEASED
        self._reserved -= step.reserved
        self._released += step.reserved
        self._record("release", step_id, step.reserved)
        return step.reserved

    def _require_reserved(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} unreserved step {step_id!r}")
        if step.state is not StepState.RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r} in state {step.state.value}")
        return step

    def _record(self, action: str, step_id: str, amount: Decimal) -> BalanceSnapshot:
        balance = self.snapshot()
        self._audit.append(
            AuditEntry(
                seq=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                balance=balance,
            )
        )
        return balance
