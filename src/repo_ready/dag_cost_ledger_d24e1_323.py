"""Exact-Decimal cost ledger for multi-step workflows.

A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step runs
it places a reservation *hold*; when it finishes the hold is *settled* with the
actual charge, and the unused remainder of the hold is *released* back to the
workflow.  A hold may also be released in full when a step is cancelled.

Balances always satisfy::

    available = cap - reserved - settled

and a reservation is refused if it would make ``available`` negative.  Every
amount is a :class:`decimal.Decimal` rounded half-up to whole cents; floats
and booleans are rejected so results are exact and deterministic.  Each
successful operation appends an :class:`AuditEntry` carrying a monotonically
increasing sequence number and the resulting :class:`BalanceSnapshot`.
Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Union

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "StepRecord",
    "WorkflowCostLedger",
    "to_cents",
]

CENT = Decimal("0.01")
ZERO = Decimal("0.00")

Amount = Union[Decimal, int, str]

RESERVED = "reserved"
SETTLED = "settled"
RELEASED = "released"


class LedgerError(ValueError):
    """Raised for invalid amounts, over-budget holds, or invalid transitions."""


def to_cents(value: Amount) -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents."""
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


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time workflow balances."""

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
class StepRecord:
    """Lifecycle state of a single step's hold."""

    step_id: str
    status: str
    hold: Decimal
    settled: Decimal = ZERO
    released: Decimal = ZERO


@dataclass(frozen=True)
class AuditEntry:
    """One ordered ledger event and the balances after it was applied."""

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    snapshot: BalanceSnapshot

    def as_dict(self) -> dict[str, object]:
        return {
            "sequence": self.sequence,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "snapshot": self.snapshot.as_dict(),
        }


class WorkflowCostLedger:
    """Tracks reservation holds and settled charges against a workflow cap."""

    def __init__(self, workflow_cap_usd: Amount) -> None:
        self._cap = to_cents(workflow_cap_usd)
        self._reserved = ZERO
        self._settled = ZERO
        self._released = ZERO
        self._steps: dict[str, StepRecord] = {}
        self._audit: list[AuditEntry] = []

    @property
    def available(self) -> Decimal:
        return self._cap - self._reserved - self._settled

    def reserve(self, step_id: str, amount: Amount) -> StepRecord:
        """Place a hold of ``amount`` for ``step_id``."""
        hold = to_cents(amount)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        if hold > self.available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available {self.available}"
            )
        record = StepRecord(step_id=step_id, status=RESERVED, hold=hold)
        self._steps[step_id] = record
        self._reserved += hold
        self._record("reserve", step_id, hold)
        return record

    def settle(self, step_id: str, actual: Amount) -> StepRecord:
        """Charge ``actual`` against the step's hold and release the remainder."""
        charge = to_cents(actual)
        record = self._require_reserved(step_id, "settle")
        if charge > record.hold:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds hold {record.hold}"
            )
        remainder = record.hold - charge
        settled = StepRecord(
            step_id=step_id,
            status=SETTLED,
            hold=record.hold,
            settled=charge,
            released=remainder,
        )
        self._steps[step_id] = settled
        self._reserved -= record.hold
        self._settled += charge
        self._released += remainder
        self._record("settle", step_id, charge)
        if remainder:
            self._record("release", step_id, remainder)
        return settled

    def release(self, step_id: str) -> StepRecord:
        """Cancel the step's hold and return the whole amount to the workflow."""
        record = self._require_reserved(step_id, "release")
        released = StepRecord(
            step_id=step_id, status=RELEASED, hold=record.hold, released=record.hold
        )
        self._steps[step_id] = released
        self._reserved -= record.hold
        self._released += record.hold
        self._record("release", step_id, record.hold)
        return released

    def step(self, step_id: str) -> StepRecord:
        try:
            return self._steps[step_id]
        except KeyError:
            raise LedgerError(f"step {step_id!r} has no reservation") from None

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

    def _require_reserved(self, step_id: str, action: str) -> StepRecord:
        record = self._steps.get(step_id)
        if record is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if record.status != RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {record.status}")
        return record

    def _record(self, action: str, step_id: str, amount: Decimal) -> None:
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                snapshot=self.snapshot(),
            )
        )
