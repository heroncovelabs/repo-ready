"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` tracks spend for one workflow against a fixed
``workflow_cap_usd`` budget.  Each step moves through a small state machine::

    reserve(step, hold)   -> RESERVED   (hold is committed against the cap)
    settle(step, actual)  -> SETTLED    (actual is charged, remainder released)
    release(step)         -> RELEASED   (the whole hold is returned)

Balances always satisfy ``available = cap - reserved - settled``, and no
operation may drive ``available`` below zero.  A settlement may exceed its
hold only when the overrun still fits in the available budget.

All amounts are :class:`decimal.Decimal` rounded half-up to whole cents;
floats are rejected so results are exact and deterministic.  Every successful
operation appends an :class:`AuditEntry` carrying a monotonically increasing
sequence number and the balance snapshot after the operation.  Only the
Python standard library is used.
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
    balance: BalanceSnapshot


@dataclass
class _Step:
    hold: Decimal
    state: StepState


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


class WorkflowCostLedger:
    """Budget ledger for one workflow; see the module docstring for the model."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents("workflow_cap_usd", workflow_cap_usd)
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._steps: dict[str, _Step] = {}
        self._audit: list[AuditEntry] = []

    @property
    def available(self) -> Decimal:
        return self._cap - self._reserved - self._settled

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
            available=self.available,
        )

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold of ``amount`` for ``step_id`` against the cap."""
        hold = to_cents("amount", amount)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        if hold > self.available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {self.available}"
            )
        self._steps[step_id] = _Step(hold=hold, state=StepState.RESERVED)
        self._reserved += hold
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Charge ``actual`` for a reserved step and release any unused hold."""
        charge = to_cents("actual", actual)
        step = self._require_reserved(step_id, "settle")
        overrun = charge - step.hold
        if overrun > self.available:
            raise LedgerError(
                f"settling {charge} for step {step_id!r} overruns its hold {step.hold} "
                f"by {overrun}, exceeding available budget {self.available}"
            )
        remainder = max(step.hold - charge, Decimal("0.00"))
        self._reserved -= step.hold
        self._settled += charge
        self._released += remainder
        step.state = StepState.SETTLED
        self._record("settle", step_id, charge)
        if remainder:
            self._record("release_remainder", step_id, remainder)
        return self.snapshot()

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel a reserved step, returning its whole hold to the budget."""
        step = self._require_reserved(step_id, "release")
        self._reserved -= step.hold
        self._released += step.hold
        step.state = StepState.RELEASED
        return self._record("release", step_id, step.hold)

    def _require_reserved(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if step.state is not StepState.RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {step.state.value}")
        return step

    def _record(self, action: str, step_id: str, amount: Decimal) -> BalanceSnapshot:
        balance = self.snapshot()
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                balance=balance,
            )
        )
        return balance
