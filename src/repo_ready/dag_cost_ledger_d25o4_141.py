"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Model
-----
A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step runs
it *reserves* a hold against the cap; once the step finishes it is *settled*
with its actual charge, and any unused part of the hold is released back to
the available balance.  A hold may also be *released* outright when a step is
cancelled.  Each step moves through exactly one of::

    reserved -> settled
    reserved -> released

The ledger keeps the invariant::

    available = cap - reserved - settled >= 0

All amounts are :class:`decimal.Decimal` rounded half-up to whole cents;
floats and booleans are rejected so results are exact and deterministic.
Every successful operation appends an :class:`AuditEntry` with a sequence
number and the balance snapshot taken right after it.  Only the Python
standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "LedgerError",
    "StepState",
    "WorkflowCostLedger",
    "to_cents",
]

CENT = Decimal("0.01")


class LedgerError(ValueError):
    """Raised for invalid amounts or invalid step transitions."""


class BudgetExceededError(LedgerError):
    """Raised when a reservation would commit more than the workflow cap."""


class StepState:
    RESERVED = "reserved"
    SETTLED = "settled"
    RELEASED = "released"


def to_cents(value: object, *, name: str = "amount") -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, (bool, float)) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise LedgerError(f"{name} is not a valid decimal: {value!r}") from exc
    if not amount.is_finite():
        raise LedgerError(f"{name} must be finite: {value!r}")
    if amount < 0:
        raise LedgerError(f"{name} must not be negative: {value!r}")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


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
    snapshot: BalanceSnapshot


@dataclass
class _Step:
    hold: Decimal
    state: str


class WorkflowCostLedger:
    """Track reservations, settlements and releases against a workflow cap."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents(workflow_cap_usd, name="workflow_cap_usd")
        self._steps: dict[str, _Step] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    @property
    def available(self) -> Decimal:
        return self._cap - self._reserved - self._settled

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self.available,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step_state(self, step_id: str) -> str | None:
        step = self._steps.get(step_id)
        return step.state if step else None

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold of ``amount`` for ``step_id`` against the cap."""
        hold = to_cents(amount)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        if hold > self.available:
            raise BudgetExceededError(
                f"reserving {hold} for {step_id!r} exceeds available {self.available}"
            )
        self._steps[step_id] = _Step(hold=hold, state=StepState.RESERVED)
        self._reserved += hold
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Charge ``actual`` for a reserved step and release the unused hold."""
        charge = to_cents(actual, name="actual")
        step = self._require_reserved(step_id, "settle")
        if charge > step.hold:
            raise BudgetExceededError(
                f"actual {charge} for {step_id!r} exceeds its hold {step.hold}"
            )
        remainder = step.hold - charge
        step.state = StepState.SETTLED
        self._reserved -= step.hold
        self._settled += charge
        self._released += remainder
        snapshot = self._record("settle", step_id, charge)
        if remainder:
            snapshot = self._record("release", step_id, remainder)
        return snapshot

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel a reserved step, returning its whole hold to the budget."""
        step = self._require_reserved(step_id, "release")
        step.state = StepState.RELEASED
        self._reserved -= step.hold
        self._released += step.hold
        return self._record("release", step_id, step.hold)

    def _require_reserved(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} unreserved step {step_id!r}")
        if step.state != StepState.RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r} in state {step.state!r}")
        return step

    def _record(self, action: str, step_id: str, amount: Decimal) -> BalanceSnapshot:
        snapshot = self.snapshot()
        self._audit.append(
            AuditEntry(
                seq=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                snapshot=snapshot,
            )
        )
        return snapshot
