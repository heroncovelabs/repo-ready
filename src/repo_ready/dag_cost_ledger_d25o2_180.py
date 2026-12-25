"""Exact-Decimal cost ledger for multi-step workflows.

A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step runs
it places a reservation *hold* against the cap; once the step finishes its
actual charge is *settled* and any unused part of the hold is *released* back
to the available balance.  A hold can also be released in full without a
charge (for example when a step is skipped)::

    available = cap - reserved - settled

Each step moves through ``reserved -> settled`` or ``reserved -> released``
exactly once.  Invalid transitions, negative amounts, duplicate reservations,
settling an unreserved step, settling above the hold, and reservations that
would push commitments past the cap all raise :class:`LedgerError`.

All arithmetic uses :class:`decimal.Decimal`; floats are rejected and amounts
are rounded half-up to whole cents.  Every accepted operation appends an
ordered :class:`AuditEntry`, and :meth:`WorkflowCostLedger.snapshot` returns a
deterministic :class:`BalanceSnapshot`.  Only the Python standard library is
used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "StepRecord",
    "WorkflowCostLedger",
    "to_cents",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")

RESERVED = "reserved"
SETTLED = "settled"
RELEASED = "released"


class LedgerError(ValueError):
    """Raised when a ledger operation is invalid."""


def to_cents(value: object, *, name: str = "amount") -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, (bool, float)) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise LedgerError(f"{name} is not a valid decimal: {value!r}") from exc
    if not amount.is_finite():
        raise LedgerError(f"{name} must be finite: {value!r}")
    if amount < 0:
        raise LedgerError(f"{name} must not be negative: {value!r}")
    return amount.quantize(_CENTS, rounding=ROUND_HALF_UP)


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


@dataclass(frozen=True)
class StepRecord:
    step_id: str
    state: str
    hold: Decimal
    charge: Decimal
    released: Decimal


class WorkflowCostLedger:
    """Track reservation holds and settled charges against a workflow cap."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents(workflow_cap_usd, name="workflow_cap_usd")
        self._steps: dict[str, StepRecord] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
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

    def step(self, step_id: str) -> StepRecord:
        try:
            return self._steps[step_id]
        except KeyError:
            raise LedgerError(f"step {step_id!r} has no reservation") from None

    def reserve(self, step_id: str, amount: object) -> AuditEntry:
        """Place a hold of ``amount`` for ``step_id`` against the cap."""
        if not isinstance(step_id, str) or not step_id:
            raise LedgerError("step_id must be a non-empty string")
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        hold = to_cents(amount)
        if hold == 0:
            raise LedgerError("reservation amount must be positive")
        if hold > self.available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {self.available}"
            )
        self._steps[step_id] = StepRecord(step_id, RESERVED, hold, _ZERO, _ZERO)
        self._reserved += hold
        return self._record("reserve", step_id, hold, _ZERO)

    def settle(self, step_id: str, actual: object) -> AuditEntry:
        """Charge ``actual`` for a reserved step and release the unused hold."""
        record = self._open_step(step_id, "settle")
        charge = to_cents(actual, name="actual")
        if charge > record.hold:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its hold {record.hold}"
            )
        remainder = record.hold - charge
        self._steps[step_id] = StepRecord(step_id, SETTLED, record.hold, charge, remainder)
        self._reserved -= record.hold
        self._settled += charge
        self._released += remainder
        return self._record("settle", step_id, charge, remainder)

    def release(self, step_id: str) -> AuditEntry:
        """Release the full hold of a reserved step without charging it."""
        record = self._open_step(step_id, "release")
        self._steps[step_id] = StepRecord(step_id, RELEASED, record.hold, _ZERO, record.hold)
        self._reserved -= record.hold
        self._released += record.hold
        return self._record("release", step_id, _ZERO, record.hold)

    def _open_step(self, step_id: str, action: str) -> StepRecord:
        record = self.step(step_id)
        if record.state != RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {record.state}")
        return record

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> AuditEntry:
        entry = AuditEntry(
            sequence=len(self._audit) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            released=released,
            snapshot=self.snapshot(),
        )
        self._audit.append(entry)
        return entry
