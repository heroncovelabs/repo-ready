"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` is created with a ``workflow_cap_usd`` budget.
Each workflow step moves through a small state machine::

    reserve(step_id, amount)   -> RESERVED   (hold counted against the cap)
    settle(step_id, actual)    -> SETTLED    (actual charged, remainder released)
    release(step_id)           -> RELEASED   (whole hold returned, nothing charged)

Balances always satisfy ``available = cap - reserved - settled``.  A
reservation that would push ``reserved + settled`` past the cap is refused,
as are negative amounts, duplicate reservations for a step, and settling or
releasing a step that does not hold an open reservation.

All money is :class:`decimal.Decimal`, rounded half-up to whole cents on
entry; floats are rejected so results are exact and deterministic.  Every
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
    "StepState",
    "WorkflowCostLedger",
    "to_cents",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Raised when a ledger operation is invalid or would exceed the budget."""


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
    state: StepState
    held: Decimal
    charged: Decimal = _ZERO


class WorkflowCostLedger:
    """Track a workflow budget cap, per-step holds, settlements and releases."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents("workflow_cap_usd", workflow_cap_usd)
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._steps: dict[str, _Step] = {}
        self._audit: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step_state(self, step_id: str) -> StepState | None:
        step = self._steps.get(step_id)
        return step.state if step is not None else None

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
        if not step_id:
            raise LedgerError("step_id must be a non-empty string")
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        hold = to_cents("amount", amount)
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = _Step(state=StepState.RESERVED, held=hold)
        self._reserved += hold
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: object) -> Decimal:
        """Charge ``actual`` against the step's hold and release the remainder.

        Returns the released remainder.  ``actual`` may not exceed the hold.
        """
        step = self._open_step(step_id, "settle")
        charge = to_cents("actual", actual)
        if charge > step.held:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its hold {step.held}"
            )
        remainder = step.held - charge
        step.state = StepState.SETTLED
        step.charged = charge
        self._reserved -= step.held
        self._settled += charge
        self._released += remainder
        self._record("settle", step_id, charge)
        if remainder:
            self._record("release_remainder", step_id, remainder)
        return remainder

    def release(self, step_id: str) -> Decimal:
        """Cancel the step's hold without charging; returns the released amount."""
        step = self._open_step(step_id, "release")
        step.state = StepState.RELEASED
        self._reserved -= step.held
        self._released += step.held
        self._record("release", step_id, step.held)
        return step.held

    def _open_step(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if step.state is not StepState.RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {step.state.value}")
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
