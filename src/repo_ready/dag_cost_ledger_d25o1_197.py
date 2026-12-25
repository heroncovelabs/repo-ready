"""Exact-Decimal workflow cost ledger with reservation holds and reconciliation.

A :class:`CostLedger` has a workflow cap.  Each step first *reserves* a hold,
then *settles* with its actual charge; the unused remainder is released.
All amounts are quantized to cents (ROUND_HALF_UP).  Floats are rejected.
Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

__all__ = ["CENT", "CostLedger", "LedgerError", "Snapshot", "to_cents"]

CENT = Decimal("0.01")


class LedgerError(ValueError):
    """Raised for invalid amounts, over-budget requests or bad transitions."""


def to_cents(value: Any) -> Decimal:
    """Convert ``Decimal``/``int``/``str`` to a finite cent-quantized Decimal."""
    if isinstance(value, (bool, float)):
        raise LedgerError("amount must be Decimal, int or str, not float/bool")
    try:
        dec = Decimal(value)
    except Exception as exc:
        raise LedgerError(f"invalid amount: {value!r}") from exc
    if not dec.is_finite():
        raise LedgerError("amount must be finite")
    return dec.quantize(CENT, rounding=ROUND_HALF_UP)


def _nonneg(value: Any, what: str) -> Decimal:
    dec = to_cents(value)
    if dec < 0:
        raise LedgerError(f"{what} must not be negative")
    return dec


@dataclass(frozen=True)
class Snapshot:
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
    def __init__(self, workflow_cap_usd: Any) -> None:
        self._cap = _nonneg(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, Decimal] = {}
        self._charges: dict[str, Decimal] = {}
        self._released: dict[str, Decimal] = {}
        self._log: list[dict[str, Any]] = []

    @staticmethod
    def _check_step(step_id: Any) -> str:
        if not isinstance(step_id, str) or not step_id:
            raise LedgerError("step_id must be a non-empty string")
        return step_id

    def _record(self, action: str, step_id: str, amount: Decimal, **extra: Any) -> None:
        entry: dict[str, Any] = {
            "seq": len(self._log) + 1,
            "action": action,
            "step_id": step_id,
            "amount": str(amount),
        }
        for key, val in extra.items():
            entry[key] = str(val)
        self._log.append(entry)

    @property
    def reserved(self) -> Decimal:
        return sum(self._holds.values(), Decimal("0.00"))

    @property
    def settled(self) -> Decimal:
        return sum(self._charges.values(), Decimal("0.00"))

    def reserve(self, step_id: str, amount_usd: Any) -> Snapshot:
        step_id = self._check_step(step_id)
        amount = _nonneg(amount_usd, "reservation")
        if step_id in self._holds or step_id in self._charges:
            raise LedgerError(f"step already reserved: {step_id}")
        if amount > self.snapshot().available:
            raise LedgerError(f"reservation for {step_id} exceeds available budget")
        self._holds[step_id] = amount
        self._record("reserve", step_id, amount)
        return self.snapshot()

    def settle(self, step_id: str, actual_usd: Any) -> Snapshot:
        step_id = self._check_step(step_id)
        actual = _nonneg(actual_usd, "actual charge")
        if step_id in self._charges:
            raise LedgerError(f"step already settled: {step_id}")
        if step_id not in self._holds:
            raise LedgerError(f"step not reserved: {step_id}")
        hold = self._holds[step_id]
        if actual > hold:
            raise LedgerError(f"actual charge for {step_id} exceeds reservation")
        del self._holds[step_id]
        self._charges[step_id] = actual
        refund = hold - actual
        self._released[step_id] = refund
        self._record("settle", step_id, actual, released=refund)
        return self.snapshot()

    def release(self, step_id: str) -> Snapshot:
        """Cancel an open hold, returning its full amount to the budget."""
        step_id = self._check_step(step_id)
        if step_id not in self._holds:
            raise LedgerError(f"step not reserved: {step_id}")
        hold = self._holds.pop(step_id)
        self._released[step_id] = hold
        self._record("release", step_id, hold)
        return self.snapshot()

    def snapshot(self) -> Snapshot:
        reserved, settled = self.reserved, self.settled
        return Snapshot(self._cap, reserved, settled, self._cap - reserved - settled)

    def audit_log(self) -> list[dict[str, Any]]:
        return [dict(e) for e in self._log]

    def reconcile(self) -> dict[str, Any]:
        """Report totals; ``open_steps`` lists unsettled holds in sorted order."""
        snap = self.snapshot()
        return {
            **snap.as_dict(),
            "released": str(sum(self._released.values(), Decimal("0.00"))),
            "open_steps": sorted(self._holds),
            "balanced": snap.reserved + snap.settled + snap.available == snap.cap,
        }
