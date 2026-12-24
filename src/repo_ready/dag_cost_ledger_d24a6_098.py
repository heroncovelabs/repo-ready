"""Exact-Decimal multi-step workflow cost ledger with reservation holds."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

CENT = Decimal("0.01")


class LedgerError(ValueError):
    """Base error for ledger violations."""


class InvalidAmountError(LedgerError):
    pass


class OverBudgetError(LedgerError):
    pass


class DuplicateReservationError(LedgerError):
    pass


class UnreservedStepError(LedgerError):
    pass


def to_money(value: Any) -> Decimal:
    """Convert to a non-negative Decimal rounded to cents (half-up)."""
    if isinstance(value, (float, bool)):
        raise InvalidAmountError("amounts must be Decimal, int or str, not float/bool")
    try:
        d = Decimal(value)
    except Exception as exc:
        raise InvalidAmountError(f"invalid amount: {value!r}") from exc
    if not d.is_finite():
        raise InvalidAmountError("amount must be finite")
    if d < 0:
        raise InvalidAmountError("amount must not be negative")
    return d.quantize(CENT, rounding=ROUND_HALF_UP)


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
        self._cap = to_money(workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._settled_steps: dict[str, Decimal] = {}
        self._released = Decimal("0.00")
        self._log: list[dict[str, Any]] = []

    @property
    def reserved(self) -> Decimal:
        return sum(self._holds.values(), Decimal("0.00"))

    @property
    def settled(self) -> Decimal:
        return sum(self._settled_steps.values(), Decimal("0.00"))

    @property
    def released(self) -> Decimal:
        return self._released

    def snapshot(self) -> Snapshot:
        reserved, settled = self.reserved, self.settled
        return Snapshot(self._cap, reserved, settled, self._cap - reserved - settled)

    def _record(self, action: str, step: str, amount: Decimal, **extra: Any) -> None:
        entry: dict[str, Any] = {
            "seq": len(self._log) + 1,
            "action": action,
            "step": step,
            "amount": str(amount),
        }
        entry.update(extra)
        entry["balance"] = self.snapshot().as_dict()
        self._log.append(entry)

    @property
    def audit_log(self) -> list[dict[str, Any]]:
        return [dict(e) for e in self._log]

    def reserve(self, step_id: str, amount_usd: Any) -> Snapshot:
        amount = to_money(amount_usd)
        if step_id in self._holds or step_id in self._settled_steps:
            raise DuplicateReservationError(f"step already reserved: {step_id}")
        if amount > self.snapshot().available:
            raise OverBudgetError(f"reservation of {amount} exceeds available budget")
        self._holds[step_id] = amount
        self._record("reserve", step_id, amount)
        return self.snapshot()

    def settle(self, step_id: str, actual_usd: Any) -> Snapshot:
        actual = to_money(actual_usd)
        if step_id not in self._holds:
            raise UnreservedStepError(f"no active reservation for step: {step_id}")
        hold = self._holds[step_id]
        if actual > hold:
            raise OverBudgetError(f"actual {actual} exceeds reservation {hold}")
        del self._holds[step_id]
        self._settled_steps[step_id] = actual
        refund = hold - actual
        self._released += refund
        self._record("settle", step_id, actual, released=str(refund))
        return self.snapshot()

    def release(self, step_id: str) -> Snapshot:
        if step_id not in self._holds:
            raise UnreservedStepError(f"no active reservation for step: {step_id}")
        hold = self._holds.pop(step_id)
        self._released += hold
        self._record("release", step_id, hold)
        return self.snapshot()
