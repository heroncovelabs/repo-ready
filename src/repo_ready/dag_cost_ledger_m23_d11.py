"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` enforces a workflow budget cap
(``workflow_cap_usd``).  Each step first *reserves* a hold against the cap,
then either *settles* with its actual charge (any unused part of the hold is
released back as a partial refund) or *releases* the whole hold.  At all
times::

    available = cap - reserved - settled

and no operation may drive ``available`` below zero.

All amounts are :class:`decimal.Decimal` rounded half-up to whole cents;
floats are rejected so results are exact and deterministic.  Every successful
operation appends an :class:`AuditEntry` (with a post-operation
:class:`BalanceSnapshot`) to an ordered audit log.  Only the Python standard
library is used.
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

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")

_RESERVED = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Raised when an operation would violate the ledger's invariants."""


def to_cents(name: str, value: object) -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents."""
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


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances of a ledger, all in cents."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    released: Decimal
    available: Decimal

    def to_dict(self) -> dict[str, str]:
        """Return balances as strings in a fixed key order."""
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "released": str(self.released),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger operation and the balances right after it."""

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    snapshot: BalanceSnapshot


class WorkflowCostLedger:
    """Track reservation holds and settled charges against a workflow cap."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._states: dict[str, str] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._audit: list[AuditEntry] = []

    @property
    def available(self) -> Decimal:
        return self._cap - self._reserved - self._settled

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self.available,
        )

    def step_state(self, step_id: str) -> str | None:
        """Return ``"reserved"``, ``"settled"``, ``"released"`` or ``None``."""
        return self._states.get(step_id)

    def reserve(self, step_id: str, amount_usd: object) -> AuditEntry:
        """Place a hold of ``amount_usd`` for a step that has never reserved."""
        amount = to_cents("amount_usd", amount_usd)
        if step_id in self._states:
            raise LedgerError(f"step {step_id!r} already has a reservation ({self._states[step_id]})")
        if amount > self.available:
            raise LedgerError(
                f"reserving {amount} for step {step_id!r} exceeds available budget {self.available}"
            )
        self._holds[step_id] = amount
        self._states[step_id] = _RESERVED
        self._reserved += amount
        return self._record("reserve", step_id, amount, _ZERO)

    def settle(self, step_id: str, actual_usd: object) -> AuditEntry:
        """Charge a reserved step its actual cost and release the unused hold."""
        actual = to_cents("actual_usd", actual_usd)
        hold = self._require_hold(step_id, "settle")
        if actual > hold:
            raise LedgerError(f"actual charge {actual} for step {step_id!r} exceeds its hold {hold}")
        remainder = hold - actual
        self._close_hold(step_id, _SETTLED)
        self._settled += actual
        self._released += remainder
        return self._record("settle", step_id, actual, remainder)

    def release(self, step_id: str) -> AuditEntry:
        """Cancel a reserved step's hold without charging anything."""
        hold = self._require_hold(step_id, "release")
        self._close_hold(step_id, _RELEASED)
        self._released += hold
        return self._record("release", step_id, _ZERO, hold)

    def _require_hold(self, step_id: str, action: str) -> Decimal:
        state = self._states.get(step_id)
        if state is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: it has no reservation")
        if state != _RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: it is already {state}")
        return self._holds[step_id]

    def _close_hold(self, step_id: str, state: str) -> None:
        self._reserved -= self._holds[step_id]
        self._states[step_id] = state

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
