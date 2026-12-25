"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step runs
it *reserves* an estimated amount, which is held against the cap.  When the
step finishes it is *settled* with its actual charge; the unused part of the
hold is released back to the available balance (a partial refund).  A hold
can also be *released* in full when a step is cancelled.

Step lifecycle::

    reserve -> settle
    reserve -> release

Any other transition (reserving a step twice, settling an unreserved or
already-closed step, ...) raises :class:`InvalidTransitionError`.  A
reservation that would push ``reserved + settled`` past the cap raises
:class:`BudgetExceededError`.

All amounts are :class:`decimal.Decimal`; floats are rejected.  Inputs are
rounded half-up to whole cents.  Every successful operation appends an
:class:`AuditEntry` carrying a :class:`BalanceSnapshot` taken right after it,
so the audit log is ordered and deterministic.  Only the Python standard
library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "InvalidTransitionError",
    "LedgerError",
    "StepState",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Base class for rejected ledger operations."""


class BudgetExceededError(LedgerError):
    """A reservation would commit more than the workflow cap."""


class InvalidTransitionError(LedgerError):
    """A step operation is not allowed in the step's current state."""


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

    def as_dict(self) -> dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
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
    state: str
    reserved: Decimal
    settled: Decimal = _ZERO


def _to_cents(name: str, value: object) -> Decimal:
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


class WorkflowCostLedger:
    """Track reservation holds and settled charges against a workflow cap."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._audit: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    @property
    def released_total(self) -> Decimal:
        """Sum of hold remainders returned by settled and released steps."""
        return sum(
            (s.reserved - s.settled for s in self._steps.values() if s.state != StepState.RESERVED),
            _ZERO,
        )

    def step_state(self, step_id: str) -> str | None:
        step = self._steps.get(step_id)
        return step.state if step else None

    def snapshot(self) -> BalanceSnapshot:
        reserved = sum(
            (s.reserved for s in self._steps.values() if s.state == StepState.RESERVED),
            _ZERO,
        )
        settled = sum((s.settled for s in self._steps.values()), _ZERO)
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            available=self._cap - reserved - settled,
        )

    def reserve(self, step_id: str, amount_usd: object) -> AuditEntry:
        """Hold ``amount_usd`` for ``step_id`` against the workflow cap."""
        amount = _to_cents("amount_usd", amount_usd)
        if step_id in self._steps:
            raise InvalidTransitionError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if amount > available:
            raise BudgetExceededError(
                f"reserving {amount} for step {step_id!r} exceeds available {available}"
            )
        self._steps[step_id] = _Step(state=StepState.RESERVED, reserved=amount)
        return self._record("reserve", step_id, amount, _ZERO)

    def settle(self, step_id: str, actual_usd: object) -> AuditEntry:
        """Charge ``actual_usd`` to ``step_id`` and release the unused hold."""
        actual = _to_cents("actual_usd", actual_usd)
        step = self._open_step(step_id, "settle")
        if actual > step.reserved:
            raise BudgetExceededError(
                f"actual {actual} for step {step_id!r} exceeds its reservation {step.reserved}"
            )
        step.state = StepState.SETTLED
        step.settled = actual
        return self._record("settle", step_id, actual, step.reserved - actual)

    def release(self, step_id: str) -> AuditEntry:
        """Cancel the hold for ``step_id`` without charging anything."""
        step = self._open_step(step_id, "release")
        step.state = StepState.RELEASED
        return self._record("release", step_id, _ZERO, step.reserved)

    def _open_step(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise InvalidTransitionError(f"cannot {action} unreserved step {step_id!r}")
        if step.state != StepState.RESERVED:
            raise InvalidTransitionError(f"cannot {action} step {step_id!r} in state {step.state}")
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
