"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` enforces a single workflow budget cap
(``workflow_cap_usd``).  Each step first *reserves* a hold against the cap,
then either *settles* it with the actual charge (any unused remainder of the
hold is released back to the available balance) or *releases* the whole hold
without charging anything.

All amounts are :class:`~decimal.Decimal` values quantized to whole cents with
``ROUND_HALF_UP``.  Floats are refused so that binary rounding error can never
enter the ledger.  Every successful operation appends an :class:`AuditEntry`
carrying a monotonically increasing sequence number and the balance snapshot
taken right after the operation, so replaying the same calls always yields the
same log.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from enum import Enum

CENT = Decimal("0.01")


class LedgerError(ValueError):
    """Raised when an operation would violate the ledger's invariants."""


class StepState(str, Enum):
    RESERVED = "reserved"
    SETTLED = "settled"
    RELEASED = "released"


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time ledger balances.

    ``available`` is ``cap - reserved - settled``; ``released`` is the running
    total of hold amounts returned to the budget.
    """

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    released: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger operation, in the order it was applied."""

    seq: int
    action: str
    step_id: str
    amount: Decimal
    balance: BalanceSnapshot


@dataclass
class _Step:
    held: Decimal
    state: StepState = StepState.RESERVED
    charged: Decimal = Decimal("0.00")


def to_cents(value: Decimal | int | str) -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded to whole cents.

    Raises :class:`LedgerError` for floats, booleans, unparsable or non-finite
    values, and negative amounts.
    """
    if isinstance(value, (bool, float)) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"amount must be Decimal, int or str, got {type(value).__name__}")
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
    """Budget ledger tracking reservation holds and settled charges per step."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = to_cents(workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._released = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    def reserve(self, step_id: str, amount: Decimal | int | str) -> BalanceSnapshot:
        """Place a hold of ``amount`` for ``step_id`` against the workflow cap."""
        hold = to_cents(amount)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = _Step(held=hold)
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: Decimal | int | str) -> BalanceSnapshot:
        """Charge ``actual`` against the step's hold and release the remainder.

        The actual charge may not exceed the hold.
        """
        charge = to_cents(actual)
        step = self._open_step(step_id, "settle")
        if charge > step.held:
            raise LedgerError(
                f"settling {charge} for step {step_id!r} exceeds its hold of {step.held}"
            )
        step.state = StepState.SETTLED
        step.charged = charge
        self._released += step.held - charge
        return self._record("settle", step_id, charge)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the step's hold entirely, returning it to the budget."""
        step = self._open_step(step_id, "release")
        step.state = StepState.RELEASED
        self._released += step.held
        return self._record("release", step_id, step.held)

    def step_state(self, step_id: str) -> StepState:
        if step_id not in self._steps:
            raise LedgerError(f"step {step_id!r} has no reservation")
        return self._steps[step_id].state

    def snapshot(self) -> BalanceSnapshot:
        reserved = sum(
            (s.held for s in self._steps.values() if s.state is StepState.RESERVED),
            Decimal("0.00"),
        )
        settled = sum((s.charged for s in self._steps.values()), Decimal("0.00"))
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            released=self._released,
            available=self._cap - reserved - settled,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def _open_step(self, step_id: str, action: str) -> _Step:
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
                seq=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                balance=balance,
            )
        )
        return balance
