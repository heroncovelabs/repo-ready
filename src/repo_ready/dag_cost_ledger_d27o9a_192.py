"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` guards a workflow budget (``workflow_cap_usd``).
Each step follows a strict lifecycle::

    reserve(step, hold)   -> step is RESERVED, ``hold`` counts as reserved
    settle(step, actual)  -> step is SETTLED, ``actual`` counts as settled and
                             ``hold - actual`` is released back to the budget
    release(step)         -> step is RELEASED, the whole hold is returned

Balances always satisfy ``available = cap - reserved - settled``.  A
reservation that would push ``reserved + settled`` past the cap is refused, so
the workflow can never over-commit.  Negative amounts, duplicate reservations,
settling more than the hold, and operations on unknown or finished steps raise
:class:`LedgerError`.

All amounts are :class:`decimal.Decimal` rounded half-up to whole cents; floats
are rejected so results are exact and deterministic.  Every successful
operation appends an :class:`AuditEntry` carrying a sequence number and the
balance snapshot taken right after the operation.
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
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")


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
    snapshot: BalanceSnapshot


@dataclass
class _Step:
    hold: Decimal
    state: StepState
    settled: Decimal = _ZERO


def _to_cents(name: str, value: object) -> Decimal:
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
    """Budget ledger tracking reservation holds and settled charges per step."""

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

    def step_state(self, step_id: str) -> StepState:
        return self._require_step(step_id).state

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold of ``amount`` for ``step_id`` against the budget."""
        if not isinstance(step_id, str) or not step_id:
            raise LedgerError("step_id must be a non-empty string")
        hold = _to_cents("amount", amount)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = _Step(hold=hold, state=StepState.RESERVED)
        self._reserved += hold
        return self._record("reserve", step_id, hold, _ZERO)

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Charge ``actual`` for a reserved step and release the unused hold."""
        charge = _to_cents("actual", actual)
        step = self._require_reserved(step_id, "settle")
        if charge > step.hold:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its hold {step.hold}"
            )
        remainder = step.hold - charge
        step.state = StepState.SETTLED
        step.settled = charge
        self._reserved -= step.hold
        self._settled += charge
        self._released += remainder
        return self._record("settle", step_id, charge, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel a reserved step, returning its whole hold to the budget."""
        step = self._require_reserved(step_id, "release")
        step.state = StepState.RELEASED
        self._reserved -= step.hold
        self._released += step.hold
        return self._record("release", step_id, _ZERO, step.hold)

    def _require_step(self, step_id: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"step {step_id!r} has no reservation")
        return step

    def _require_reserved(self, step_id: str, action: str) -> _Step:
        step = self._require_step(step_id)
        if step.state is not StepState.RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: it is already {step.state.value}")
        return step

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> BalanceSnapshot:
        snapshot = self.snapshot()
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                snapshot=snapshot,
            )
        )
        return snapshot
