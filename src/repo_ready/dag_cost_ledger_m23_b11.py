"""Exact-Decimal workflow cost ledger with reservation holds and reconciliation.

A :class:`CostLedger` has a ``workflow_cap_usd``.  Each step first *reserves*
an amount (a hold), then *settles* with its actual charge; the unused
remainder of the hold is released.  Cancelling a reservation releases it
entirely.  All amounts are :class:`~decimal.Decimal` quantized to cents with
``ROUND_HALF_UP``; floats are rejected.  Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

__all__ = [
    "BalanceSnapshot",
    "CostLedger",
    "InsufficientBudgetError",
    "InvalidTransitionError",
    "LedgerError",
    "to_cents",
]

CENT = Decimal("0.01")
ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Base class for ledger errors."""


class InsufficientBudgetError(LedgerError):
    """Raised when a reservation or settlement would exceed the cap."""


class InvalidTransitionError(LedgerError):
    """Raised for duplicate reservations or settling/cancelling unreserved steps."""


def to_cents(value: Any) -> Decimal:
    """Convert an int/str/Decimal to a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, (bool, float)):
        raise LedgerError("amount must be Decimal, int or str, not %s" % type(value).__name__)
    try:
        amount = value if isinstance(value, Decimal) else Decimal(str(value).strip())
    except (InvalidOperation, ValueError) as exc:
        raise LedgerError("invalid amount: %r" % (value,)) from exc
    if not amount.is_finite():
        raise LedgerError("amount must be finite")
    if amount < 0:
        raise LedgerError("amount must not be negative")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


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


class CostLedger:
    """Tracks cap, holds, settled charges and released remainders."""

    def __init__(self, workflow_cap_usd: Any) -> None:
        self.workflow_cap_usd = to_cents(workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._settled_steps: dict[str, Decimal] = {}
        self._cancelled: set[str] = set()
        self._released = ZERO
        self._log: list[dict[str, Any]] = []

    @property
    def reserved(self) -> Decimal:
        return sum(self._holds.values(), ZERO)

    @property
    def settled(self) -> Decimal:
        return sum(self._settled_steps.values(), ZERO)

    @property
    def released(self) -> Decimal:
        return self._released

    @property
    def available(self) -> Decimal:
        return self.workflow_cap_usd - self.reserved - self.settled

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self.workflow_cap_usd,
            reserved=self.reserved,
            settled=self.settled,
            available=self.available,
        )

    def audit_log(self) -> list[dict[str, Any]]:
        return [dict(entry) for entry in self._log]

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal = ZERO) -> None:
        snap = self.snapshot()
        self._log.append(
            {
                "seq": len(self._log) + 1,
                "action": action,
                "step_id": step_id,
                "amount": str(amount),
                "released": str(released),
                "reserved": str(snap.reserved),
                "settled": str(snap.settled),
                "available": str(snap.available),
            }
        )

    @staticmethod
    def _check_step(step_id: Any) -> str:
        if not isinstance(step_id, str) or not step_id:
            raise LedgerError("step_id must be a non-empty string")
        return step_id

    def reserve(self, step_id: str, amount_usd: Any) -> Decimal:
        step_id = self._check_step(step_id)
        amount = to_cents(amount_usd)
        if step_id in self._holds or step_id in self._settled_steps or step_id in self._cancelled:
            raise InvalidTransitionError("step %r already reserved" % step_id)
        if amount > self.available:
            raise InsufficientBudgetError(
                "reservation %s for %r exceeds available %s" % (amount, step_id, self.available)
            )
        self._holds[step_id] = amount
        self._record("reserve", step_id, amount)
        return amount

    def settle(self, step_id: str, actual_usd: Any) -> Decimal:
        """Settle a held step; returns the released remainder.

        The actual charge may exceed the hold only if the overage fits in the
        available budget.
        """
        step_id = self._check_step(step_id)
        actual = to_cents(actual_usd)
        if step_id not in self._holds:
            raise InvalidTransitionError("step %r has no open reservation" % step_id)
        hold = self._holds[step_id]
        if actual > hold and actual - hold > self.available:
            raise InsufficientBudgetError(
                "charge %s for %r exceeds hold %s and available budget" % (actual, step_id, hold)
            )
        del self._holds[step_id]
        self._settled_steps[step_id] = actual
        released = max(hold - actual, ZERO)
        self._released += released
        self._record("settle", step_id, actual, released)
        return released

    def cancel(self, step_id: str) -> Decimal:
        step_id = self._check_step(step_id)
        if step_id not in self._holds:
            raise InvalidTransitionError("step %r has no open reservation" % step_id)
        hold = self._holds.pop(step_id)
        self._cancelled.add(step_id)
        self._released += hold
        self._record("cancel", step_id, ZERO, hold)
        return hold
