"""Exact-Decimal workflow cost ledger with reservation holds and reconciliation."""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

CENT = Decimal("0.01")


class LedgerError(ValueError):
    """Raised for invalid amounts or invalid ledger transitions."""


def _money(value: Any, name: str) -> Decimal:
    if isinstance(value, bool) or isinstance(value, float) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"{name} must be a Decimal, int or str amount")
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise LedgerError(f"{name} is not a valid amount") from exc
    if not amount.is_finite():
        raise LedgerError(f"{name} must be finite")
    if amount < 0:  # checked before rounding
        raise LedgerError(f"{name} must not be negative")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


def _step(step_id: Any) -> str:
    if not isinstance(step_id, str) or not step_id:
        raise LedgerError("step_id must be a non-empty string")
    return step_id


class CostLedger:
    def __init__(self, workflow_cap_usd: Any) -> None:
        self._cap = _money(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, Decimal] = {}
        self._settled: dict[str, Decimal] = {}
        self._released: dict[str, Decimal] = {}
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

    def _record(self, action: str, step_id: str, amount: Decimal) -> None:
        self._log.append(
            {"seq": str(len(self._log) + 1), "action": action, "step_id": step_id, "amount_usd": str(amount)}
        )

    def reserve(self, step_id: str, amount_usd: Any) -> Decimal:
        step = _step(step_id)
        amount = _money(amount_usd, "amount_usd")
        if step in self._holds or step in self._settled:
            raise LedgerError(f"step already reserved: {step}")
        if amount > self.available:
            raise LedgerError(f"reservation exceeds available budget: {step}")
        self._holds[step] = amount
        self._record("reserve", step, amount)
        return amount

    def settle(self, step_id: str, actual_usd: Any) -> Decimal:
        """Settle actual charge; the unused remainder is released. Returns refund."""
        step = _step(step_id)
        actual = _money(actual_usd, "actual_usd")
        if step not in self._holds:
            raise LedgerError(f"step has no open reservation: {step}")
        held = self._holds[step]
        if actual > held:
            raise LedgerError(f"actual charge exceeds reservation: {step}")
        del self._holds[step]
        refund = held - actual
        self._settled[step] = actual
        self._released[step] = refund
        self._record("settle", step, actual)
        if refund > 0:
            self._record("release", step, refund)
        return refund

    def release(self, step_id: str) -> Decimal:
        """Cancel an open reservation, releasing the whole hold."""
        step = _step(step_id)
        if step not in self._holds:
            raise LedgerError(f"step has no open reservation: {step}")
        held = self._holds.pop(step)
        self._released[step] = held
        self._record("release", step, held)
        return held

    def snapshot(self) -> dict[str, str]:
        return {
            "cap": str(self._cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }

    @property
    def audit_log(self) -> list[dict[str, str]]:
        return [dict(e) for e in self._log]
