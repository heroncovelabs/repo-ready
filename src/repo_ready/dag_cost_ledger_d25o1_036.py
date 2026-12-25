"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` tracks one workflow's budget cap.  Each step
first *reserves* a hold against the cap, then either *settles* it with the
actual charge (the unused part of the hold is released back to the budget)
or *releases* it entirely.  Step lifecycle::

    reserved --settle--> settled
    reserved --release-> released

Every amount is converted to :class:`decimal.Decimal` and rounded half-up to
whole cents; floats are rejected so arithmetic stays exact.  The invariant
``reserved + settled <= cap`` always holds, so ``available`` is never
negative.  Each successful operation appends an :class:`AuditEntry` with a
monotonically increasing sequence number.  Only the standard library is used.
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
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")

_RESERVED = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Base class for ledger rule violations."""


class BudgetExceededError(LedgerError):
    """A reservation would commit more than the workflow cap."""


class InvalidTransitionError(LedgerError):
    """A step operation is not allowed in the step's current state."""


def _to_cents(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"{name} must be finite")
    if number < 0:
        raise ValueError(f"{name} must not be negative")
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
    released: Decimal
    snapshot: BalanceSnapshot


@dataclass
class _Step:
    hold: Decimal
    state: str


class WorkflowCostLedger:
    """Budget ledger for one workflow, capped at ``workflow_cap_usd``."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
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

    def step_state(self, step_id: str) -> str | None:
        step = self._steps.get(step_id)
        return step.state if step else None

    def reserve(self, step_id: str, amount_usd: object) -> BalanceSnapshot:
        """Place a hold of ``amount_usd`` for a step that has never reserved."""
        amount = _to_cents("amount_usd", amount_usd)
        if step_id in self._steps:
            raise InvalidTransitionError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if amount > available:
            raise BudgetExceededError(
                f"reserving {amount} for step {step_id!r} exceeds available {available}"
            )
        self._steps[step_id] = _Step(hold=amount, state=_RESERVED)
        self._reserved += amount
        return self._record("reserve", step_id, amount, _ZERO)

    def settle(self, step_id: str, actual_usd: object) -> BalanceSnapshot:
        """Charge ``actual_usd`` against a step's hold and release the remainder."""
        actual = _to_cents("actual_usd", actual_usd)
        step = self._require_reserved(step_id, "settle")
        if actual > step.hold:
            raise BudgetExceededError(
                f"actual charge {actual} for step {step_id!r} exceeds its hold {step.hold}"
            )
        remainder = step.hold - actual
        step.state = _SETTLED
        self._reserved -= step.hold
        self._settled += actual
        self._released += remainder
        return self._record("settle", step_id, actual, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel a step's hold without charging anything."""
        step = self._require_reserved(step_id, "release")
        step.state = _RELEASED
        self._reserved -= step.hold
        self._released += step.hold
        return self._record("release", step_id, _ZERO, step.hold)

    def _require_reserved(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise InvalidTransitionError(f"cannot {action} unreserved step {step_id!r}")
        if step.state != _RESERVED:
            raise InvalidTransitionError(f"cannot {action} step {step_id!r} in state {step.state}")
        return step

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> BalanceSnapshot:
        snap = self.snapshot()
        self._audit.append(
            AuditEntry(
                seq=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                snapshot=snap,
            )
        )
        return snap
