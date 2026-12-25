"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` enforces a fixed ``workflow_cap_usd`` budget
across the steps of a workflow.  Each step follows a strict lifecycle::

    reserve(step, hold)   -> RESERVED   (hold counts against the cap)
    settle(step, actual)  -> SETTLED    (actual is charged, hold - actual is released)
    release(step)         -> RELEASED   (the whole hold is returned)

Invariants
----------
``reserved + settled <= cap`` at all times and ``available = cap - reserved
- settled``.  Amounts are :class:`decimal.Decimal`, ``int`` or ``str``
(floats are rejected), must be non-negative, and are rounded half-up to whole
cents before use.  Every successful operation appends an :class:`AuditEntry`
with a monotonically increasing sequence number and the resulting
:class:`BalanceSnapshot`, so replaying the same operations yields identical
output.  Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from enum import Enum

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "StepState",
    "WorkflowCostLedger",
    "to_cents",
]

_CENTS = Decimal("0.01")


class LedgerError(ValueError):
    """Base class for rejected ledger operations."""


class OverBudgetError(LedgerError):
    """Raised when an operation would commit more than the workflow cap."""


class InvalidTransitionError(LedgerError):
    """Raised when a step operation is not allowed in the step's current state."""


class StepState(str, Enum):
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


class WorkflowCostLedger:
    """Budget ledger tracking holds, settled charges and released remainders."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._states: dict[str, StepState] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def state(self, step_id: str) -> StepState | None:
        return self._states.get(step_id)

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self._cap - self._reserved - self._settled,
        )

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold of ``amount`` for ``step_id`` against the remaining budget."""
        hold = to_cents("amount", amount)
        if step_id in self._states:
            raise InvalidTransitionError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise OverBudgetError(
                f"reserving {hold} for step {step_id!r} exceeds available {available}"
            )
        self._holds[step_id] = hold
        self._states[step_id] = StepState.RESERVED
        self._reserved += hold
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Charge ``actual`` for a reserved step and release the unused remainder."""
        charge = to_cents("actual", actual)
        hold = self._require_reserved(step_id, "settle")
        if charge > hold:
            raise OverBudgetError(
                f"settling {charge} for step {step_id!r} exceeds its hold of {hold}"
            )
        remainder = hold - charge
        self._states[step_id] = StepState.SETTLED
        self._reserved -= charge
        self._settled += charge
        self._record("settle", step_id, charge)
        self._reserved -= remainder
        self._released += remainder
        return self._record("release", step_id, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel a reserved step and return its whole hold to the budget."""
        hold = self._require_reserved(step_id, "release")
        self._states[step_id] = StepState.RELEASED
        self._reserved -= hold
        self._released += hold
        return self._record("release", step_id, hold)

    def _require_reserved(self, step_id: str, action: str) -> Decimal:
        state = self._states.get(step_id)
        if state is None:
            raise InvalidTransitionError(f"cannot {action} unreserved step {step_id!r}")
        if state is not StepState.RESERVED:
            raise InvalidTransitionError(
                f"cannot {action} step {step_id!r} in state {state.value!r}"
            )
        return self._holds[step_id]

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
