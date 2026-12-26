"""Exact-Decimal workflow cost ledger with reservation holds and reconciliation.

Amounts are USD, accepted as ``Decimal``, ``int`` or ``str`` (floats and bools
are rejected) and rounded half-up to cents.  A step is reserved (hold), then
settled with its actual charge; the unused remainder of the hold is released.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

CENT = Decimal("0.01")


class LedgerError(ValueError):
    """Raised for invalid amounts or invalid ledger transitions."""


def _money(value: Any, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"{name} must be a Decimal, int or str")
    try:
        amount = Decimal(value)
    except InvalidOperation:
        raise LedgerError(f"{name} is not a valid amount") from None
    if not amount.is_finite():
        raise LedgerError(f"{name} must be finite")
    if amount < 0:
        raise LedgerError(f"{name} must not be negative")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


def _fmt(value: Decimal) -> str:
    return format(value, "f")


class CostLedger:
    def __init__(self, workflow_cap_usd: Any) -> None:
        self._cap = _money(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, Decimal] = {}
        self._settled: dict[str, Decimal] = {}
        self._released = Decimal("0.00")
        self._log: list[dict[str, str]] = []

    @property
    def reserved(self) -> Decimal:
        return sum(self._holds.values(), Decimal("0.00"))

    @property
    def settled(self) -> Decimal:
        return sum(self._settled.values(), Decimal("0.00"))

    @property
    def available(self) -> Decimal:
        return self._cap - self.reserved - self.settled

    def _step(self, step_id: Any) -> str:
        if not isinstance(step_id, str) or not step_id:
            raise LedgerError("step_id must be a non-empty string")
        return step_id

    def _record(self, action: str, step_id: str, amount: Decimal) -> None:
        self._log.append(
            {
                "seq": str(len(self._log) + 1),
                "action": action,
                "step_id": step_id,
                "amount_usd": _fmt(amount),
            }
        )

    def reserve(self, step_id: str, amount_usd: Any) -> Decimal:
        step_id = self._step(step_id)
        amount = _money(amount_usd, "amount_usd")
        if step_id in self._holds or step_id in self._settled:
            raise LedgerError(f"step already reserved: {step_id}")
        if amount > self.available:
            raise LedgerError(f"reservation for {step_id} exceeds available budget")
        self._holds[step_id] = amount
        self._record("reserve", step_id, amount)
        return amount

    def settle(self, step_id: str, actual_usd: Any) -> Decimal:
        """Settle a held step; returns the released remainder."""
        step_id = self._step(step_id)
        actual = _money(actual_usd, "actual_usd")
        if step_id not in self._holds:
            raise LedgerError(f"step has no open reservation: {step_id}")
        hold = self._holds[step_id]
        if actual > hold:
            raise LedgerError(f"actual charge for {step_id} exceeds reservation")
        del self._holds[step_id]
        self._settled[step_id] = actual
        remainder = hold - actual
        self._released += remainder
        self._record("settle", step_id, actual)
        if remainder:
            self._record("release", step_id, remainder)
        return remainder

    def release(self, step_id: str) -> Decimal:
        """Cancel an open hold entirely."""
        step_id = self._step(step_id)
        if step_id not in self._holds:
            raise LedgerError(f"step has no open reservation: {step_id}")
        hold = self._holds.pop(step_id)
        self._released += hold
        self._record("release", step_id, hold)
        return hold

    def snapshot(self) -> dict[str, str]:
        return {
            "cap": _fmt(self._cap),
            "reserved": _fmt(self.reserved),
            "settled": _fmt(self.settled),
            "available": _fmt(self.available),
            "released": _fmt(self._released),
        }

    def audit_log(self) -> list[dict[str, str]]:
        return [dict(e) for e in self._log]
