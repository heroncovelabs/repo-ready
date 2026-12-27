"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` enforces a workflow budget (``workflow_cap_usd``)
across the steps of a workflow DAG.  Before a step runs it places a
reservation hold with :meth:`WorkflowCostLedger.reserve`; when it finishes the
hold is reconciled with :meth:`WorkflowCostLedger.settle`, which charges the
actual cost and releases the unused remainder back to the budget.  A step that
never runs gives its whole hold back with :meth:`WorkflowCostLedger.release`.

All amounts are :class:`~decimal.Decimal` values quantized to whole cents with
``ROUND_HALF_UP``; floats are rejected so no binary rounding error can leak in.
The ledger always satisfies ``available == cap - reserved - settled`` and
never lets ``reserved + settled`` exceed the cap.  Every accepted operation
appends an :class:`AuditEntry` carrying the resulting :class:`BalanceSnapshot`.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from enum import Enum

CENT = Decimal("0.01")
ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Raised for invalid amounts or invalid step transitions."""


class OverBudgetError(LedgerError):
    """Raised when a reservation would commit more than the workflow cap."""


class StepState(str, Enum):
    RESERVED = "reserved"
    SETTLED = "settled"
    RELEASED = "released"


def to_cents(amount: Decimal | int | str) -> Decimal:
    """Return ``amount`` as a non-negative Decimal rounded half-up to cents."""
    if isinstance(amount, bool) or not isinstance(amount, (Decimal, int, str)):
        raise LedgerError(f"amount must be Decimal, int or str, got {type(amount).__name__}")
    try:
        value = Decimal(amount.strip() if isinstance(amount, str) else amount)
    except InvalidOperation:
        raise LedgerError(f"amount is not a valid decimal: {amount!r}") from None
    if not value.is_finite():
        raise LedgerError(f"amount must be finite: {amount!r}")
    if value < 0:
        raise LedgerError(f"amount must not be negative: {amount!r}")
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time ledger balances, all in USD cents."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    released: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        """Return the balances as strings in a fixed key order."""
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "released": str(self.released),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class StepRecord:
    """Ledger state of one workflow step."""

    step_id: str
    state: StepState
    reserved: Decimal
    settled: Decimal = ZERO
    released: Decimal = ZERO


@dataclass(frozen=True)
class AuditEntry:
    """One accepted ledger operation and the balances after it."""

    seq: int
    action: str
    step_id: str
    amount: Decimal
    snapshot: BalanceSnapshot


class WorkflowCostLedger:
    """Budget ledger with per-step reservation holds and settlement."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = to_cents(workflow_cap_usd)
        self._steps: dict[str, StepRecord] = {}
        self._reserved = ZERO
        self._settled = ZERO
        self._released = ZERO
        self._audit: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step(self, step_id: str) -> StepRecord:
        try:
            return self._steps[step_id]
        except KeyError:
            raise LedgerError(f"unknown step: {step_id!r}") from None

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self._cap - self._reserved - self._settled,
        )

    def reserve(self, step_id: str, amount: Decimal | int | str) -> StepRecord:
        """Place a hold of ``amount`` for a step that has never been reserved."""
        if not isinstance(step_id, str) or not step_id.strip():
            raise LedgerError("step_id must be a non-empty string")
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        hold = to_cents(amount)
        available = self.snapshot().available
        if hold > available:
            raise OverBudgetError(
                f"reserving {hold} for step {step_id!r} exceeds available {available}"
            )
        record = StepRecord(step_id=step_id, state=StepState.RESERVED, reserved=hold)
        self._steps[step_id] = record
        self._reserved += hold
        self._log("reserve", step_id, hold)
        return record

    def settle(self, step_id: str, actual: Decimal | int | str) -> StepRecord:
        """Charge ``actual`` against a step's hold and release the remainder."""
        record = self._require_reserved(step_id, "settle")
        charge = to_cents(actual)
        if charge > record.reserved:
            raise LedgerError(
                f"actual {charge} for step {step_id!r} exceeds its hold {record.reserved}"
            )
        remainder = record.reserved - charge
        settled = StepRecord(
            step_id=step_id,
            state=StepState.SETTLED,
            reserved=record.reserved,
            settled=charge,
            released=remainder,
        )
        self._steps[step_id] = settled
        self._reserved -= record.reserved
        self._settled += charge
        self._released += remainder
        self._log("settle", step_id, charge)
        if remainder:
            self._log("release", step_id, remainder)
        return settled

    def release(self, step_id: str) -> StepRecord:
        """Cancel a step's hold without charging anything."""
        record = self._require_reserved(step_id, "release")
        released = StepRecord(
            step_id=step_id,
            state=StepState.RELEASED,
            reserved=record.reserved,
            released=record.reserved,
        )
        self._steps[step_id] = released
        self._reserved -= record.reserved
        self._released += record.reserved
        self._log("release", step_id, record.reserved)
        return released

    def _require_reserved(self, step_id: str, action: str) -> StepRecord:
        record = self._steps.get(step_id)
        if record is None:
            raise LedgerError(f"cannot {action} unreserved step {step_id!r}")
        if record.state is not StepState.RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r} in state {record.state.value}")
        return record

    def _log(self, action: str, step_id: str, amount: Decimal) -> None:
        entry = AuditEntry(
            seq=len(self._audit) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            snapshot=self.snapshot(),
        )
        self._audit.append(entry)
