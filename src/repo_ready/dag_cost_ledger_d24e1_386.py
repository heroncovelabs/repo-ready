"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` enforces a single ``workflow_cap_usd`` budget
across the steps of a workflow.  Each step moves through these states::

    reserve(step, amount)  ->  RESERVED
    RESERVED --settle(step, actual)-->  SETTLED   (hold - actual is released)
    RESERVED --release(step)-------->  RELEASED  (whole hold is released)

The ledger tracks, at all times::

    reserved  = sum of open holds
    settled   = sum of actual settled charges
    released  = sum of hold remainders returned to the budget
    available = cap - reserved - settled

A reservation is refused if it would make ``available`` negative, and a
settlement may not exceed the step's hold.  Every amount is a
:class:`decimal.Decimal` rounded half-up to whole cents; floats are rejected
so results are exact and deterministic.  Every successful operation appends
an :class:`AuditEntry` with a monotonically increasing sequence number.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from enum import Enum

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


class LedgerError(ValueError):
    """Base class for ledger rule violations."""


class BudgetExceededError(LedgerError):
    """A reservation would commit more than the workflow cap."""


class InvalidTransitionError(LedgerError):
    """An operation is not allowed in the step's current state."""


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
    state: StepState
    hold: Decimal
    charged: Decimal = Decimal("0.00")
    released: Decimal = Decimal("0.00")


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
    """Budget ledger for one workflow run."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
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

    def step_state(self, step_id: str) -> StepState | None:
        step = self._steps.get(step_id)
        return step.state if step else None

    def reserve(self, step_id: str, amount: Decimal | int | str) -> BalanceSnapshot:
        hold = _to_cents("amount", amount)
        if step_id in self._steps:
            raise InvalidTransitionError(f"step {step_id!r} already has a reservation")
        if hold > self.available:
            raise BudgetExceededError(
                f"reserving {hold} for step {step_id!r} exceeds available {self.available}"
            )
        self._steps[step_id] = _Step(state=StepState.RESERVED, hold=hold)
        self._reserved += hold
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: Decimal | int | str) -> BalanceSnapshot:
        charge = _to_cents("actual", actual)
        step = self._open_step(step_id, "settle")
        if charge > step.hold:
            raise BudgetExceededError(
                f"settling {charge} for step {step_id!r} exceeds its hold of {step.hold}"
            )
        remainder = step.hold - charge
        step.state = StepState.SETTLED
        step.charged = charge
        step.released = remainder
        self._reserved -= step.hold
        self._settled += charge
        self._released += remainder
        self._record("settle", step_id, charge)
        if remainder:
            self._record("release_remainder", step_id, remainder)
        return self.snapshot()

    def release(self, step_id: str) -> BalanceSnapshot:
        step = self._open_step(step_id, "release")
        step.state = StepState.RELEASED
        step.released = step.hold
        self._reserved -= step.hold
        self._released += step.hold
        return self._record("release", step_id, step.hold)

    def _open_step(self, step_id: str, action: str) -> _Step:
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
