"""Exact-Decimal cost ledger for multi-step workflows.

Each workflow has a USD budget cap. A step first places a reservation hold
against the cap, then either settles an actual charge (releasing any unused
remainder of the hold) or releases the hold entirely. All amounts are
``Decimal`` values rounded to whole cents with ``ROUND_HALF_UP``; floats are
rejected so binary rounding error can never enter the ledger.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from enum import Enum

CENT = Decimal("0.01")


class LedgerError(ValueError):
    """Raised when an operation would violate ledger invariants."""


class BudgetExceededError(LedgerError):
    """Raised when a reservation would commit more than the workflow cap."""


class StepState(str, Enum):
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


def to_cents(value: Decimal | int | str) -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded to whole cents."""
    if isinstance(value, (bool, float)) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"amount must be Decimal, int or str, not {type(value).__name__}")
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise LedgerError(f"invalid amount: {value!r}") from exc
    if not amount.is_finite():
        raise LedgerError(f"amount must be finite: {value!r}")
    if amount < 0:
        raise LedgerError(f"amount must not be negative: {value!r}")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


class WorkflowCostLedger:
    """Tracks reservation holds and settled charges against a workflow cap."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = to_cents(workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._states: dict[str, StepState] = {}
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    @property
    def released_total(self) -> Decimal:
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step_state(self, step_id: str) -> StepState | None:
        return self._states.get(step_id)

    def snapshot(self) -> BalanceSnapshot:
        reserved = sum(self._holds.values(), Decimal("0.00"))
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=self._settled,
            available=self._cap - reserved - self._settled,
        )

    def reserve(self, step_id: str, amount_usd: Decimal | int | str) -> BalanceSnapshot:
        """Place a hold for ``step_id``; each step may reserve only once."""
        amount = to_cents(amount_usd)
        if step_id in self._states:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if amount > available:
            raise BudgetExceededError(
                f"reserving {amount} for step {step_id!r} exceeds available {available}"
            )
        self._holds[step_id] = amount
        self._states[step_id] = StepState.RESERVED
        return self._record("reserve", step_id, amount, Decimal("0.00"))

    def settle(self, step_id: str, actual_usd: Decimal | int | str) -> BalanceSnapshot:
        """Charge ``actual_usd`` against the hold and release the remainder."""
        actual = to_cents(actual_usd)
        hold = self._open_hold(step_id, "settle")
        if actual > hold:
            raise BudgetExceededError(
                f"actual charge {actual} for step {step_id!r} exceeds hold {hold}"
            )
        remainder = hold - actual
        del self._holds[step_id]
        self._states[step_id] = StepState.SETTLED
        self._settled += actual
        self._released += remainder
        return self._record("settle", step_id, actual, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the hold for ``step_id`` without charging anything."""
        hold = self._open_hold(step_id, "release")
        del self._holds[step_id]
        self._states[step_id] = StepState.RELEASED
        self._released += hold
        return self._record("release", step_id, Decimal("0.00"), hold)

    def _open_hold(self, step_id: str, action: str) -> Decimal:
        state = self._states.get(step_id)
        if state is None:
            raise LedgerError(f"cannot {action} unreserved step {step_id!r}")
        if state is not StepState.RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r} in state {state.value}")
        return self._holds[step_id]

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal
    ) -> BalanceSnapshot:
        balance = self.snapshot()
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                balance=balance,
            )
        )
        return balance
