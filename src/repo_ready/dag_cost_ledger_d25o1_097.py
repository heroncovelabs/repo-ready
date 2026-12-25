"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step runs
it reserves a hold against that cap; when it finishes the hold is settled for
the actual charge and any unused remainder is released back to the budget.
A hold may also be released in full if the step never runs.

Invariant::

    reserved + settled <= cap
    available = cap - reserved - settled

All money is :class:`decimal.Decimal`, rounded half-up to cents on entry;
floats are rejected so every balance is exact and deterministic.  Each
successful operation appends an :class:`AuditEntry` with a monotonically
increasing sequence number and the resulting :class:`BalanceSnapshot`.
Only the Python standard library is used.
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
]

_CENTS = Decimal("0.01")

RESERVED = "reserved"
SETTLED = "settled"
RELEASED = "released"


class LedgerError(ValueError):
    """Raised when an operation would violate the ledger's rules."""


def _to_money(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise LedgerError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise LedgerError(f"{name} must be finite")
    if number < 0:
        raise LedgerError(f"{name} must not be negative")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances of the ledger."""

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
    """One successful ledger operation and the balances after it."""

    seq: int
    action: str
    step_id: str
    amount: Decimal
    snapshot: BalanceSnapshot


@dataclass(frozen=True)
class StepRecord:
    """Lifecycle of one step: its hold, actual charge and released remainder."""

    step_id: str
    status: str
    hold: Decimal
    charged: Decimal = Decimal("0.00")
    released: Decimal = Decimal("0.00")


class WorkflowCostLedger:
    """Track a workflow budget cap, per-step holds, settlements and releases."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _to_money("workflow_cap_usd", workflow_cap_usd)
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._steps: dict[str, StepRecord] = {}
        self._audit: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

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
            available=self._cap - self._reserved - self._settled,
        )

    def reserve(self, step_id: str, amount: Decimal | int | str) -> AuditEntry:
        """Place a hold for ``step_id``; refuse duplicates and over-cap holds."""
        hold = _to_money("amount", amount)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = StepRecord(step_id=step_id, status=RESERVED, hold=hold)
        self._reserved += hold
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: Decimal | int | str) -> AuditEntry:
        """Charge ``actual`` against the step's hold and release the remainder."""
        charge = _to_money("actual", actual)
        record = self._open_step(step_id, "settle")
        if charge > record.hold:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its hold {record.hold}"
            )
        remainder = record.hold - charge
        self._steps[step_id] = StepRecord(
            step_id=step_id, status=SETTLED, hold=record.hold, charged=charge, released=remainder
        )
        self._reserved -= record.hold
        self._settled += charge
        self._released += remainder
        return self._record("settle", step_id, charge)

    def release(self, step_id: str) -> AuditEntry:
        """Cancel the step's hold in full without charging it."""
        record = self._open_step(step_id, "release")
        self._steps[step_id] = StepRecord(
            step_id=step_id, status=RELEASED, hold=record.hold, released=record.hold
        )
        self._reserved -= record.hold
        self._released += record.hold
        return self._record("release", step_id, record.hold)

    def _open_step(self, step_id: str, action: str) -> StepRecord:
        record = self.step(step_id)
        if record.status != RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {record.status}")
        return record

    def _record(self, action: str, step_id: str, amount: Decimal) -> AuditEntry:
        entry = AuditEntry(
            seq=len(self._audit) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            snapshot=self.snapshot(),
        )
        self._audit.append(entry)
        return entry
