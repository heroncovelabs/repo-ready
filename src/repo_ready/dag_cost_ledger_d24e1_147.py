"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` guards a workflow budget (``workflow_cap_usd``).
Each step follows a small state machine::

    reserve(step, hold)   -> RESERVED   (hold counts against the cap)
    settle(step, actual)  -> SETTLED    (actual is charged, hold - actual is released)
    release(step)         -> RELEASED   (the whole hold is returned)

Commitment is ``reserved + settled`` and may never exceed the cap, so
``available = cap - reserved - settled`` is never negative.  All amounts are
:class:`decimal.Decimal`, rounded half-up to whole cents on entry; floats are
rejected so results are exact and deterministic.  Every successful operation
appends an :class:`AuditEntry` carrying a sequence number and the balance
snapshot taken right after it; a settlement with a leftover hold logs a
``settle`` entry followed by a ``release`` entry for the remainder.  Only the
Python standard library is used.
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
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Base class for rejected ledger operations."""


class OverBudgetError(LedgerError):
    """Raised when a reservation would commit more than the workflow cap."""


class InvalidTransitionError(LedgerError):
    """Raised when a step operation does not match the step's current state."""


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
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"{name} must be finite, got {value!r}")
    if number < 0:
        raise ValueError(f"{name} must not be negative, got {value!r}")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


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
    seq: int
    action: str
    step_id: str
    amount: Decimal
    balance: BalanceSnapshot

    def to_dict(self) -> dict[str, object]:
        return {
            "seq": self.seq,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "balance": self.balance.to_dict(),
        }


@dataclass
class _Step:
    hold: Decimal
    state: StepState = StepState.RESERVED


class WorkflowCostLedger:
    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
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

    def reserve(self, step_id: str, amount_usd: object) -> BalanceSnapshot:
        """Place a hold of ``amount_usd`` for ``step_id`` against the cap."""
        amount = to_cents("amount_usd", amount_usd)
        if step_id in self._steps:
            raise InvalidTransitionError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if amount > available:
            raise OverBudgetError(
                f"reserving {amount} for step {step_id!r} exceeds available {available}"
            )
        self._steps[step_id] = _Step(hold=amount)
        self._reserved += amount
        return self._record("reserve", step_id, amount)

    def settle(self, step_id: str, actual_usd: object) -> BalanceSnapshot:
        """Charge ``actual_usd`` against the step's hold and release the remainder."""
        actual = to_cents("actual_usd", actual_usd)
        step = self._require_reserved(step_id, "settle")
        if actual > step.hold:
            raise OverBudgetError(
                f"actual {actual} for step {step_id!r} exceeds its reservation {step.hold}"
            )
        step.state = StepState.SETTLED
        self._reserved -= actual
        self._settled += actual
        balance = self._record("settle", step_id, actual)
        remainder = step.hold - actual
        if remainder:
            self._reserved -= remainder
            self._released += remainder
            balance = self._record("release", step_id, remainder)
        return balance

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the step's reservation and return the whole hold."""
        step = self._require_reserved(step_id, "release")
        step.state = StepState.RELEASED
        self._reserved -= step.hold
        self._released += step.hold
        return self._record("release", step_id, step.hold)

    def _require_reserved(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise InvalidTransitionError(f"cannot {action} unreserved step {step_id!r}")
        if step.state is not StepState.RESERVED:
            raise InvalidTransitionError(
                f"cannot {action} step {step_id!r} in state {step.state.value}"
            )
        return step

    def _record(self, action: str, step_id: str, amount: Decimal) -> BalanceSnapshot:
        balance = self.snapshot()
        self._audit.append(AuditEntry(len(self._audit) + 1, action, step_id, amount, balance))
        return balance
