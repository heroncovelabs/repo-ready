"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Lifecycle
---------
Each workflow step moves through a strict state machine::

    reserve(step, amount)  ->  RESERVED
    settle(step, actual)   ->  SETTLED   (actual charged, remainder released)
    release(step)          ->  RELEASED  (whole hold released, nothing charged)

A step id may be reserved only once, and only a RESERVED step may be settled
or released.  The sum of open holds and settled charges never exceeds
``workflow_cap_usd``; a reservation that would cross the cap is refused.

Arithmetic
----------
All amounts are :class:`decimal.Decimal`.  Floats are rejected; ``int`` and
``str`` inputs are converted exactly and then rounded half-up to whole cents.
Negative amounts are rejected.  Balance snapshots and audit entries are
immutable and depend only on the sequence of operations, so they are
deterministic.  Only the Python standard library is used.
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
    """Raised for refused or invalid ledger operations."""


class StepState(str, Enum):
    RESERVED = "reserved"
    SETTLED = "settled"
    RELEASED = "released"


def to_cents(name: str, value: object) -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents."""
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
class AuditEntry:
    sequence: int
    action: str
    step_id: str
    amount: Decimal
    balance: BalanceSnapshot


@dataclass
class _Step:
    held: Decimal
    state: StepState = StepState.RESERVED
    charged: Decimal = Decimal("0.00")
    released: Decimal = Decimal("0.00")


class WorkflowCostLedger:
    """Track a workflow budget cap, per-step holds, charges and releases."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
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

    def step_state(self, step_id: str) -> StepState:
        return self._require_step(step_id).state

    def reserve(self, step_id: str, amount_usd: object) -> BalanceSnapshot:
        """Place a hold of ``amount_usd`` for ``step_id`` against the cap."""
        amount = to_cents("amount_usd", amount_usd)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if amount > available:
            raise LedgerError(
                f"reserving {amount} for step {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = _Step(held=amount)
        self._reserved += amount
        return self._record("reserve", step_id, amount)

    def settle(self, step_id: str, actual_usd: object) -> BalanceSnapshot:
        """Charge ``actual_usd`` for a reserved step and release the remainder."""
        actual = to_cents("actual_usd", actual_usd)
        step = self._require_reserved(step_id, "settle")
        if actual > step.held:
            raise LedgerError(
                f"actual charge {actual} for step {step_id!r} exceeds its hold {step.held}"
            )
        remainder = step.held - actual
        step.state = StepState.SETTLED
        step.charged = actual
        step.released = remainder
        self._reserved -= actual
        self._settled += actual
        self._record("settle", step_id, actual)
        self._reserved -= remainder
        self._released += remainder
        return self._record("release", step_id, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel a reserved step, releasing its whole hold without a charge."""
        step = self._require_reserved(step_id, "release")
        step.state = StepState.RELEASED
        step.released = step.held
        self._reserved -= step.held
        self._released += step.held
        return self._record("release", step_id, step.held)

    def _require_step(self, step_id: str) -> _Step:
        try:
            return self._steps[step_id]
        except KeyError:
            raise LedgerError(f"step {step_id!r} has no reservation") from None

    def _require_reserved(self, step_id: str, action: str) -> _Step:
        step = self._require_step(step_id)
        if step.state is not StepState.RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r} in state {step.state.value}")
        return step

    def _record(self, action: str, step_id: str, amount: Decimal) -> BalanceSnapshot:
        balance = self.snapshot()
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                balance=balance,
            )
        )
        return balance
