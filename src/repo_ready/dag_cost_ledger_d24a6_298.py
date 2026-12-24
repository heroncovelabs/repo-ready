"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` tracks spend against a fixed workflow budget
(``workflow_cap_usd``).  Each workflow step follows one lifecycle::

    reserve(step, hold)  ->  settle(step, actual)   # remainder released
                         ->  release(step)          # whole hold released

A reservation places a hold on the budget.  Settling converts the actual
charge into settled spend and releases the unused remainder of the hold
(a partial refund).  Releasing cancels the hold without any charge.

Invariants::

    reserved + settled <= cap
    available           = cap - reserved - settled

All amounts are :class:`decimal.Decimal` rounded half-up to whole cents;
floats are rejected so results are exact and deterministic.  Every
successful operation appends an :class:`AuditEntry` with a monotonically
increasing sequence number and the balance snapshot after the operation.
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
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Raised when an operation would violate the ledger rules."""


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
    snapshot: BalanceSnapshot

    def to_dict(self) -> dict[str, object]:
        return {
            "sequence": self.sequence,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "released": str(self.released),
            "snapshot": self.snapshot.to_dict(),
        }


@dataclass
class _Step:
    hold: Decimal
    state: StepState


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
    """Budget ledger with per-step reservation holds and reconciliation."""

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

    def step_state(self, step_id: str) -> StepState | None:
        step = self._steps.get(step_id)
        return step.state if step else None

    def reserve(self, step_id: str, amount_usd: object) -> BalanceSnapshot:
        """Place a hold of ``amount_usd`` for ``step_id``."""
        _check_step_id(step_id)
        hold = _to_cents("amount_usd", amount_usd)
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

    def settle(self, step_id: str, actual_usd: object) -> BalanceSnapshot:
        """Charge ``actual_usd`` against the hold and release the remainder."""
        actual = _to_cents("actual_usd", actual_usd)
        step = self._open_step(step_id, "settle")
        if actual > step.hold:
            raise LedgerError(
                f"actual charge {actual} for step {step_id!r} exceeds its hold {step.hold}"
            )
        remainder = step.hold - actual
        step.state = StepState.SETTLED
        self._reserved -= step.hold
        self._settled += actual
        self._released += remainder
        return self._record("settle", step_id, actual, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the hold for ``step_id`` without charging anything."""
        step = self._open_step(step_id, "release")
        step.state = StepState.RELEASED
        self._reserved -= step.hold
        self._released += step.hold
        return self._record("release", step_id, _ZERO, step.hold)

    def _open_step(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if step.state is not StepState.RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {step.state.value}")
        return step

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal
    ) -> BalanceSnapshot:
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


def _check_step_id(step_id: object) -> None:
    if not isinstance(step_id, str) or not step_id:
        raise LedgerError(f"step_id must be a non-empty string, got {step_id!r}")
