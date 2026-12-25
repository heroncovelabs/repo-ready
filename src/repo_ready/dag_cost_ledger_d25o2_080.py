"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` enforces a fixed ``workflow_cap_usd`` budget
across the steps of a workflow.  Each step follows a strict lifecycle::

    reserve(step_id, amount)   -> hold ``amount`` against the cap
    settle(step_id, actual)    -> charge ``actual`` and release the remainder
    release(step_id)           -> cancel the hold and release all of it

Invariants
----------
``available = cap - reserved - settled`` never drops below zero.  A step may be
reserved only once, only a held step may be settled or released, and a
settlement may not exceed its hold.

All amounts are :class:`decimal.Decimal`; floats are rejected.  Inputs are
rounded half-up to whole cents before use, so every balance is exact.  Each
successful operation appends an :class:`AuditEntry` (with a monotonically
increasing sequence number and the resulting :class:`BalanceSnapshot`) to the
audit log.  Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "WorkflowCostLedger",
    "to_cents",
]

CENT = Decimal("0.01")

_HELD = "held"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Raised when an operation would violate a ledger invariant."""


def to_cents(value: object, *, field: str = "amount") -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, (bool, float)) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"{field} must be a Decimal, int or str, not {type(value).__name__}")
    try:
        amount = Decimal(value)
    except InvalidOperation:
        raise LedgerError(f"{field} is not a valid decimal: {value!r}") from None
    if not amount.is_finite():
        raise LedgerError(f"{field} must be finite: {value!r}")
    if amount < 0:
        raise LedgerError(f"{field} must not be negative: {value!r}")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time ledger balances, all in whole cents."""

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
class AuditEntry:
    """One successful ledger operation and the balances it produced."""

    seq: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    snapshot: BalanceSnapshot


class WorkflowCostLedger:
    """Budget ledger holding per-step reservations against a workflow cap."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents(workflow_cap_usd, field="workflow_cap_usd")
        self._holds: dict[str, Decimal] = {}
        self._charges: dict[str, Decimal] = {}
        self._states: dict[str, str] = {}
        self._released = Decimal("0.00")
        self._log: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def snapshot(self) -> BalanceSnapshot:
        reserved = sum(self._holds.values(), Decimal("0.00"))
        settled = sum(self._charges.values(), Decimal("0.00"))
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            released=self._released,
            available=self._cap - reserved - settled,
        )

    def reserve(self, step_id: str, amount: object) -> AuditEntry:
        """Hold ``amount`` for ``step_id``; refuse duplicates and over-commit."""
        hold = to_cents(amount)
        if step_id in self._states:
            raise LedgerError(f"step {step_id!r} already reserved")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = hold
        self._states[step_id] = _HELD
        return self._record("reserve", step_id, hold, Decimal("0.00"))

    def settle(self, step_id: str, actual: object) -> AuditEntry:
        """Charge ``actual`` against the step's hold and release the remainder."""
        charge = to_cents(actual, field="actual")
        hold = self._require_held(step_id, "settle")
        if charge > hold:
            raise LedgerError(
                f"settling {charge} for step {step_id!r} exceeds its reservation {hold}"
            )
        remainder = hold - charge
        del self._holds[step_id]
        self._charges[step_id] = charge
        self._released += remainder
        self._states[step_id] = _SETTLED
        return self._record("settle", step_id, charge, remainder)

    def release(self, step_id: str) -> AuditEntry:
        """Cancel the step's hold and release all of it."""
        hold = self._require_held(step_id, "release")
        del self._holds[step_id]
        self._released += hold
        self._states[step_id] = _RELEASED
        return self._record("release", step_id, Decimal("0.00"), hold)

    def _require_held(self, step_id: str, action: str) -> Decimal:
        state = self._states.get(step_id)
        if state is None:
            raise LedgerError(f"cannot {action} unreserved step {step_id!r}")
        if state != _HELD:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {state}")
        return self._holds[step_id]

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> AuditEntry:
        entry = AuditEntry(
            seq=len(self._log) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            released=released,
            snapshot=self.snapshot(),
        )
        self._log.append(entry)
        return entry
