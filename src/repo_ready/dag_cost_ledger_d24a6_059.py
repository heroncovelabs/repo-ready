"""Exact-Decimal cost ledger for a multi-step workflow with reservation holds.

Model
-----
A workflow has a fixed budget, ``workflow_cap_usd``.  Before a step runs it
*reserves* a hold against the budget; when it finishes the hold is *settled*
with the actual charge and any unused remainder is released back to the
available budget.  A step that never runs can have its hold *released* in
full.  Each step moves through ``reserved -> settled`` or
``reserved -> released`` exactly once::

    reserved  = sum of open holds
    settled   = sum of actual charges
    released  = sum of returned remainders
    available = cap - reserved - settled

Reservations that would push ``reserved + settled`` past the cap are refused,
as are negative amounts, duplicate step reservations, and settling or
releasing a step that has no open hold.  A settlement may not exceed its hold.

All arithmetic uses :class:`decimal.Decimal`; floats are rejected.  Amounts
are rounded half-up to whole cents on entry so every balance is exact.  Every
successful operation appends an :class:`AuditEntry` with a monotonically
increasing sequence number.  Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Raised when an operation would violate the ledger's invariants."""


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
    released: Decimal
    snapshot: BalanceSnapshot


def _to_cents(name: str, value: object) -> Decimal:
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
    """Budget ledger tracking per-step holds, settlements and releases."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._closed: set[str] = set()
        self._settled = _ZERO
        self._released = _ZERO
        self._audit: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def snapshot(self) -> BalanceSnapshot:
        reserved = sum(self._holds.values(), _ZERO)
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=self._settled,
            released=self._released,
            available=self._cap - reserved - self._settled,
        )

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        hold = _to_cents("amount", amount)
        if step_id in self._holds or step_id in self._closed:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = hold
        return self._record("reserve", step_id, hold, _ZERO)

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        charge = _to_cents("actual", actual)
        hold = self._open_hold(step_id, "settle")
        if charge > hold:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its hold {hold}"
            )
        return self._close(step_id, "settle", charge, hold - charge)

    def release(self, step_id: str) -> BalanceSnapshot:
        hold = self._open_hold(step_id, "release")
        return self._close(step_id, "release", _ZERO, hold)

    def _open_hold(self, step_id: str, action: str) -> Decimal:
        if step_id not in self._holds:
            state = "already closed" if step_id in self._closed else "not reserved"
            raise LedgerError(f"cannot {action} step {step_id!r}: {state}")
        return self._holds[step_id]

    def _close(self, step_id: str, action: str, charge: Decimal, remainder: Decimal) -> BalanceSnapshot:
        del self._holds[step_id]
        self._closed.add(step_id)
        self._settled += charge
        self._released += remainder
        return self._record(action, step_id, charge, remainder)

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> BalanceSnapshot:
        snap = self.snapshot()
        self._audit.append(
            AuditEntry(
                seq=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                snapshot=snap,
            )
        )
        return snap
