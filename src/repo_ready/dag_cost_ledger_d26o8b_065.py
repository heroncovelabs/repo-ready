"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step runs,
the caller places a reservation hold for its estimated cost; the hold counts
against the cap so concurrent steps cannot over-commit the budget.  When the
step finishes it is settled with its actual charge, which must not exceed the
hold; the unused remainder of the hold is released back to the budget (a
partial refund).  A hold may also be released in full without any charge.

Each step moves through a strict lifecycle::

    (absent) --reserve--> RESERVED --settle--> SETTLED
                                   --release-> RELEASED

Every other transition raises :class:`LedgerError`.  Balances obey::

    available = cap - reserved - settled

All arithmetic uses :class:`decimal.Decimal`; floats are rejected and every
amount is rounded half-up to whole cents on entry, so balances are exact and
deterministic.  Every successful operation appends an :class:`AuditEntry`
with a monotonically increasing sequence number and the balance snapshot
taken after the operation.  Only the Python standard library is used.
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
    """Raised when an operation would violate the ledger's invariants."""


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
    released: Decimal
    balance: BalanceSnapshot


@dataclass
class _Step:
    hold: Decimal
    state: StepState
    charge: Decimal = _ZERO


class WorkflowCostLedger:
    """Budget ledger for one workflow; see the module docstring for the model."""

    def __init__(self, workflow_id: str, workflow_cap_usd: object) -> None:
        if not workflow_id:
            raise ValueError("workflow_id must be a non-empty string")
        self.workflow_id = workflow_id
        self.cap = to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._audit: list[AuditEntry] = []

    @property
    def available(self) -> Decimal:
        return self.cap - self._reserved - self._settled

    def step_state(self, step_id: str) -> StepState | None:
        step = self._steps.get(step_id)
        return step.state if step else None

    def reserve(self, step_id: str, amount_usd: object) -> AuditEntry:
        """Place a hold for ``step_id``; refuse duplicates and over-cap holds."""
        if not step_id:
            raise ValueError("step_id must be a non-empty string")
        amount = to_cents("amount_usd", amount_usd)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        if amount > self.available:
            raise LedgerError(
                f"reserving {amount} for step {step_id!r} exceeds available budget {self.available}"
            )
        self._steps[step_id] = _Step(hold=amount, state=StepState.RESERVED)
        self._reserved += amount
        return self._record("reserve", step_id, amount, _ZERO)

    def settle(self, step_id: str, actual_usd: object) -> AuditEntry:
        """Charge ``actual_usd`` against the step's hold and release the remainder."""
        actual = to_cents("actual_usd", actual_usd)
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

    def release(self, step_id: str) -> AuditEntry:
        """Cancel the step's hold without charging anything."""
        step = self._open_step(step_id, "release")
        step.state = StepState.RELEASED
        self._reserved -= step.hold
        self._released += step.hold
        return self._record("release", step_id, _ZERO, step.hold)

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self.cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self.available,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def _open_step(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if step.state is not StepState.RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {step.state.value}")
        return step

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> AuditEntry:
        entry = AuditEntry(
            sequence=len(self._audit) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            released=released,
            balance=self.snapshot(),
        )
        self._audit.append(entry)
        return entry
