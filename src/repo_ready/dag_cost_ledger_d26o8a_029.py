"""Exact-Decimal cost ledger for multi-step workflows.

A workflow has a fixed budget cap (``workflow_cap_usd``).  Each step first
*reserves* a hold against that cap, then *settles* with its actual charge.
Settlement reconciles the hold: the actual charge moves to ``settled`` and the
unused remainder of the hold is *released* back to ``available``::

    available = cap - reserved - settled

All amounts are :class:`decimal.Decimal` rounded half-up to whole cents;
floats are rejected so results are exact and deterministic.  Every accepted
operation appends an entry to an ordered audit log.  Only the Python standard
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


class LedgerError(ValueError):
    """Raised when an operation would violate a ledger invariant."""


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
        self._settled: dict[str, Decimal] = {}
        self._released = _ZERO
        self._audit: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def snapshot(self) -> BalanceSnapshot:
        reserved = sum(self._holds.values(), _ZERO)
        settled = sum(self._settled.values(), _ZERO)
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            released=self._released,
            available=self._cap - reserved - settled,
        )

    def reserve(self, step_id: str, amount_usd: object) -> BalanceSnapshot:
        """Place a hold of ``amount_usd`` for ``step_id``."""
        amount = to_cents("amount_usd", amount_usd)
        if step_id in self._holds or step_id in self._settled:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if amount > available:
            raise LedgerError(
                f"reserving {amount} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = amount
        return self._record("reserve", step_id, amount, _ZERO)

    def settle(self, step_id: str, actual_usd: object) -> BalanceSnapshot:
        """Settle ``step_id`` at ``actual_usd`` and release the unused hold."""
        actual = to_cents("actual_usd", actual_usd)
        if step_id in self._settled:
            raise LedgerError(f"step {step_id!r} is already settled")
        if step_id not in self._holds:
            raise LedgerError(f"step {step_id!r} has no reservation to settle")
        hold = self._holds[step_id]
        if actual > hold:
            raise LedgerError(
                f"actual charge {actual} for step {step_id!r} exceeds its reservation {hold}"
            )
        del self._holds[step_id]
        self._settled[step_id] = actual
        remainder = hold - actual
        self._released += remainder
        return self._record("settle", step_id, actual, remainder)

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal
    ) -> BalanceSnapshot:
        snapshot = self.snapshot()
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                snapshot=snapshot,
            )
        )
        return snapshot
