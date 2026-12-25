"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step runs
it reserves a hold against the cap; when the step finishes the hold is
settled with the actual charge and any unused remainder is released back to
the available balance.  A hold may also be released outright when a step is
cancelled.  Each step moves through exactly one lifecycle::

    reserved -> settled
    reserved -> released

The ledger refuses to commit more than the cap (``reserved + settled`` never
exceeds ``workflow_cap_usd``), rejects negative amounts, duplicate step
reservations, settling or releasing a step that holds no reservation, and
settling for more than the reserved hold.

All amounts are :class:`decimal.Decimal`, rounded half-up to whole cents;
floats are rejected so arithmetic is exact and deterministic.  Every
successful operation appends an :class:`AuditEntry` carrying a monotonically
increasing sequence number and the resulting :class:`BalanceSnapshot`.
Only the Python standard library is used.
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
    """Raised when an operation would violate the ledger's invariants."""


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
    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot


@dataclass
class _Step:
    reserved: Decimal
    state: StepState
    settled: Decimal = Decimal("0.00")
    released: Decimal = Decimal("0.00")


def to_cents(name: str, value: object) -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"{name} must be finite: {value!r}")
    if number < 0:
        raise LedgerError(f"{name} must not be negative: {value!r}")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


class WorkflowCostLedger:
    """Track a workflow budget cap, per-step holds, settlements and releases."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._audit: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step_state(self, step_id: str) -> StepState | None:
        step = self._steps.get(step_id)
        return step.state if step else None

    def snapshot(self) -> BalanceSnapshot:
        steps = self._steps.values()
        reserved = sum(
            (s.reserved for s in steps if s.state is StepState.RESERVED), Decimal("0.00")
        )
        settled = sum((s.settled for s in steps), Decimal("0.00"))
        released = sum((s.released for s in steps), Decimal("0.00"))
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            released=released,
            available=self._cap - reserved - settled,
        )

    def reserve(self, step_id: str, amount_usd: object) -> AuditEntry:
        """Place a hold of ``amount_usd`` for ``step_id`` against the cap."""
        amount = to_cents("amount_usd", amount_usd)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if amount > available:
            raise LedgerError(
                f"reserving {amount} for step {step_id!r} exceeds available {available}"
            )
        self._steps[step_id] = _Step(reserved=amount, state=StepState.RESERVED)
        return self._record("reserve", step_id, amount, Decimal("0.00"))

    def settle(self, step_id: str, actual_usd: object) -> AuditEntry:
        """Charge ``actual_usd`` against the step's hold and release the rest."""
        actual = to_cents("actual_usd", actual_usd)
        step = self._open_step(step_id, "settle")
        if actual > step.reserved:
            raise LedgerError(
                f"settling {actual} for step {step_id!r} exceeds its hold {step.reserved}"
            )
        step.settled = actual
        step.released = step.reserved - actual
        step.state = StepState.SETTLED
        return self._record("settle", step_id, actual, step.released)

    def release(self, step_id: str) -> AuditEntry:
        """Cancel the step's hold, returning the full amount to available."""
        step = self._open_step(step_id, "release")
        step.released = step.reserved
        step.state = StepState.RELEASED
        return self._record("release", step_id, Decimal("0.00"), step.released)

    def _open_step(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if step.state is not StepState.RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {step.state.value}")
        return step

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal
    ) -> AuditEntry:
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
