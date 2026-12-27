"""Exact-Decimal workflow cost ledger with reservation holds and reconciliation."""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from typing import Any

CENT = Decimal("0.01")


class LedgerError(ValueError):
    """Raised for invalid amounts or invalid ledger transitions."""


def _to_decimal(value: Any, name: str) -> Decimal:
    if isinstance(value, bool) or isinstance(value, float):
        raise LedgerError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, (int, str)):
        try:
            dec = Decimal(value)
        except Exception as exc:
            raise LedgerError(f"{name} is not a valid decimal: {value!r}") from exc
    else:
        raise LedgerError(f"{name} must be Decimal, int or str")
    if not dec.is_finite():
        raise LedgerError(f"{name} must be finite")
    if dec < 0:  # checked before rounding
        raise LedgerError(f"{name} must not be negative")
    return dec.quantize(CENT, rounding=ROUND_HALF_UP)


class DagCostLedger:
    """Tracks cap, per-step holds, settled charges and released remainders."""

    def __init__(self, workflow_cap_usd: Any) -> None:
        self._cap = _to_decimal(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, Decimal] = {}
        self._settled: dict[str, Decimal] = {}
        self._released: dict[str, Decimal] = {}
        self._log: list[dict[str, str]] = []

    def _check_step(self, step_id: str) -> None:
        if not isinstance(step_id, str) or not step_id:
            raise LedgerError("step_id must be a non-empty string")

    def _reserved_total(self) -> Decimal:
        return sum(self._holds.values(), Decimal("0.00"))

    def _settled_total(self) -> Decimal:
        return sum(self._settled.values(), Decimal("0.00"))

    def _record(self, action: str, step_id: str, amount: Decimal) -> None:
        self._log.append(
            {
                "seq": str(len(self._log) + 1),
                "action": action,
                "step_id": step_id,
                "amount_usd": str(amount),
            }
        )

    def reserve(self, step_id: str, amount_usd: Any) -> None:
        self._check_step(step_id)
        amount = _to_decimal(amount_usd, "amount_usd")
        if step_id in self._holds or step_id in self._settled:
            raise LedgerError(f"duplicate reservation for step {step_id!r}")
        if amount > self.available:
            raise LedgerError(f"reservation of {amount} exceeds available {self.available}")
        self._holds[step_id] = amount
        self._record("reserve", step_id, amount)

    def settle(self, step_id: str, actual_usd: Any) -> Decimal:
        """Settle a step; returns the released remainder (partial refund)."""
        self._check_step(step_id)
        actual = _to_decimal(actual_usd, "actual_usd")
        if step_id not in self._holds:
            raise LedgerError(f"step {step_id!r} has no open reservation")
        hold = self._holds[step_id]
        if actual > hold:
            raise LedgerError(f"actual {actual} exceeds reservation {hold}")
        del self._holds[step_id]
        remainder = hold - actual
        self._settled[step_id] = actual
        self._released[step_id] = remainder
        self._record("settle", step_id, actual)
        if remainder > 0:
            self._record("release", step_id, remainder)
        return remainder

    def release(self, step_id: str) -> Decimal:
        """Cancel an open hold entirely."""
        self._check_step(step_id)
        if step_id not in self._holds:
            raise LedgerError(f"step {step_id!r} has no open reservation")
        hold = self._holds.pop(step_id)
        self._settled[step_id] = Decimal("0.00")
        self._released[step_id] = hold
        self._record("release", step_id, hold)
        return hold

    @property
    def available(self) -> Decimal:
        return self._cap - self._reserved_total() - self._settled_total()

    def snapshot(self) -> dict[str, str]:
        return {
            "cap": str(self._cap),
            "reserved": str(self._reserved_total()),
            "settled": str(self._settled_total()),
            "available": str(self.available),
        }

    @property
    def audit_log(self) -> list[dict[str, str]]:
        return [dict(e) for e in self._log]
