"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`CostLedger` enforces a workflow budget (``workflow_cap_usd``) across
the steps of a workflow DAG.  Each step first *reserves* a hold against the
cap, then either *settles* it with the actual charge (the unused remainder of
the hold is released back to the budget) or *releases* it entirely when the
step is skipped.  The lifecycle of a step is therefore::

    reserve -> settle
    reserve -> release

All amounts are :class:`~decimal.Decimal` and are rounded to whole cents with
``ROUND_HALF_UP``; floats are refused so no binary rounding error can leak in.
Every successful operation appends an :class:`AuditEntry` carrying the
resulting :class:`BalanceSnapshot`, so the log replays the ledger in order.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from enum import Enum

_CENT = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Raised for invalid amounts or ledger operations."""


class BudgetExceededError(LedgerError):
    """Raised when a reservation would commit more than the workflow cap."""


class InvalidTransitionError(LedgerError):
    """Raised when a step operation is not allowed in the step's state."""


class StepState(str, Enum):
    RESERVED = "reserved"
    SETTLED = "settled"
    RELEASED = "released"


def to_cents(amount: Decimal | int | str) -> Decimal:
    """Return ``amount`` as a non-negative Decimal rounded to whole cents."""
    if isinstance(amount, (float, bool)) or not isinstance(amount, (Decimal, int, str)):
        raise LedgerError(f"amount must be Decimal, int or str, got {type(amount).__name__}")
    try:
        value = Decimal(amount)
    except InvalidOperation as exc:
        raise LedgerError(f"invalid amount: {amount!r}") from exc
    if not value.is_finite():
        raise LedgerError(f"amount must be finite: {amount!r}")
    if value < 0:
        raise LedgerError(f"amount must not be negative: {amount!r}")
    return value.quantize(_CENT, rounding=ROUND_HALF_UP)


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
    seq: int
    action: str
    step_id: str
    amount: Decimal
    balance: BalanceSnapshot

    def as_dict(self) -> dict[str, object]:
        return {
            "seq": self.seq,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "balance": self.balance.as_dict(),
        }


@dataclass
class _Step:
    hold: Decimal
    state: StepState


class CostLedger:
    """Budget ledger tracking holds, settled charges and released remainders."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = to_cents(workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._log: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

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

    def reserve(self, step_id: str, amount: Decimal | int | str) -> BalanceSnapshot:
        """Place a hold of ``amount`` for ``step_id`` against the cap."""
        _check_step_id(step_id)
        hold = to_cents(amount)
        if step_id in self._steps:
            raise InvalidTransitionError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise BudgetExceededError(
                f"reserving {hold} for step {step_id!r} exceeds available {available}"
            )
        self._steps[step_id] = _Step(hold=hold, state=StepState.RESERVED)
        self._reserved += hold
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: Decimal | int | str) -> BalanceSnapshot:
        """Charge ``actual`` against the step's hold and release the remainder."""
        charge = to_cents(actual)
        step = self._reserved_step(step_id, "settle")
        if charge > step.hold:
            raise BudgetExceededError(
                f"charge {charge} for step {step_id!r} exceeds its hold {step.hold}"
            )
        remainder = step.hold - charge
        step.state = StepState.SETTLED
        self._reserved -= step.hold
        self._settled += charge
        self._released += remainder
        return self._record("settle", step_id, charge)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the step's hold, returning all of it to the budget."""
        step = self._reserved_step(step_id, "release")
        step.state = StepState.RELEASED
        self._reserved -= step.hold
        self._released += step.hold
        return self._record("release", step_id, step.hold)

    def _reserved_step(self, step_id: str, action: str) -> _Step:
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
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                balance=balance,
            )
        )
        return balance


def _check_step_id(step_id: str) -> None:
    if not isinstance(step_id, str) or not step_id.strip():
        raise LedgerError("step_id must be a non-empty string")
