"""Exact-Decimal cost ledger for a multi-step workflow.

A :class:`WorkflowCostLedger` enforces a workflow budget cap
(``workflow_cap_usd``).  Each step first *reserves* a hold against the cap,
then either *settles* it with the actual charge (the unused remainder of the
hold is released back to the budget) or *releases* the whole hold.

Every step moves through ``reserved -> settled`` or ``reserved -> released``
exactly once.  The ledger refuses to commit more than the cap, negative
amounts, duplicate reservations for a step, settling or releasing a step that
holds no reservation, and settling for more than was reserved.

All money is :class:`decimal.Decimal`, rounded half-up to whole cents on
input; floats are rejected so results are exact and deterministic.  The
invariant ``reserved + settled + available == cap`` always holds.  Only the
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
    "to_cents",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Raised when a ledger operation would violate the budget or step rules."""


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
    seq: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot


@dataclass(frozen=True)
class StepState:
    step_id: str
    status: str
    reserved: Decimal
    settled: Decimal = _ZERO
    released: Decimal = _ZERO


class WorkflowCostLedger:
    """Budget ledger tracking reservation holds and settled charges per step."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, StepState] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._audit: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step(self, step_id: str) -> StepState:
        try:
            return self._steps[step_id]
        except KeyError:
            raise LedgerError(f"step {step_id!r} has no reservation") from None

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self._cap - self._reserved - self._settled,
        )

    def reserve(self, step_id: str, amount_usd: object) -> BalanceSnapshot:
        """Place a hold of ``amount_usd`` for ``step_id`` against the cap."""
        if not isinstance(step_id, str) or not step_id:
            raise LedgerError("step_id must be a non-empty string")
        amount = to_cents("amount_usd", amount_usd)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if amount > available:
            raise LedgerError(
                f"reserving {amount} for step {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = StepState(step_id, "reserved", amount)
        self._reserved += amount
        return self._record("reserve", step_id, amount, _ZERO)

    def settle(self, step_id: str, actual_usd: object) -> BalanceSnapshot:
        """Charge ``actual_usd`` against the step's hold and release the rest."""
        actual = to_cents("actual_usd", actual_usd)
        hold = self._open_hold(step_id, "settle")
        if actual > hold.reserved:
            raise LedgerError(
                f"actual charge {actual} for step {step_id!r} exceeds its hold {hold.reserved}"
            )
        remainder = hold.reserved - actual
        self._steps[step_id] = StepState(step_id, "settled", hold.reserved, actual, remainder)
        self._reserved -= hold.reserved
        self._settled += actual
        self._released += remainder
        return self._record("settle", step_id, actual, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the step's hold, returning the full amount to the budget."""
        hold = self._open_hold(step_id, "release")
        self._steps[step_id] = StepState(step_id, "released", hold.reserved, _ZERO, hold.reserved)
        self._reserved -= hold.reserved
        self._released += hold.reserved
        return self._record("release", step_id, _ZERO, hold.reserved)

    def _open_hold(self, step_id: str, action: str) -> StepState:
        state = self.step(step_id)
        if state.status != "reserved":
            raise LedgerError(f"cannot {action} step {step_id!r}: already {state.status}")
        return state

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> BalanceSnapshot:
        balance = self.snapshot()
        self._audit.append(
            AuditEntry(len(self._audit) + 1, action, step_id, amount, released, balance)
        )
        return balance
