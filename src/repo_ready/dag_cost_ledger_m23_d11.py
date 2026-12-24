"""Exact-Decimal workflow cost ledger with reservation holds and reconciliation."""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

CENT = Decimal("0.01")


class LedgerError(ValueError):
    """Raised for invalid amounts, over-commitment or invalid transitions."""


def _money(value: Any, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"{name} must be a Decimal, int or str, not {type(value).__name__}")
    try:
        dec = Decimal(value)
    except InvalidOperation as exc:
        raise LedgerError(f"{name} is not a valid decimal: {value!r}") from exc
    if not dec.is_finite():
        raise LedgerError(f"{name} must be finite")
    if dec < 0:
        raise LedgerError(f"{name} must not be negative")
    return dec.quantize(CENT, rounding=ROUND_HALF_UP)


class CostLedger:
    """Tracks cap, per-step holds, settled charges and released remainders."""

    def __init__(self, workflow_cap_usd: Any) -> None:
        self._cap = _money(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, Decimal] = {}  # open reservations
        self._settled: dict[str, Decimal] = {}
        self._released: dict[str, Decimal] = {}
        self._known: set[str] = set()
        self._log: list[dict[str, str]] = []

    @staticmethod
    def _check_step(step_id: Any) -> str:
        if not isinstance(step_id, str) or not step_id:
            raise LedgerError("step_id must be a non-empty string")
        return step_id

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> None:
        self._log.append(
            {
                "seq": str(len(self._log) + 1),
                "action": action,
                "step_id": step_id,
                "amount": str(amount),
                "released": str(released),
            }
        )

    @property
    def reserved(self) -> Decimal:
        return sum(self._holds.values(), Decimal("0.00"))

    @property
    def settled(self) -> Decimal:
        return sum(self._settled.values(), Decimal("0.00"))

    @property
    def released(self) -> Decimal:
        return sum(self._released.values(), Decimal("0.00"))

    @property
    def available(self) -> Decimal:
        return self._cap - self.reserved - self.settled

    def reserve(self, step_id: str, amount_usd: Any) -> None:
        step_id = self._check_step(step_id)
        amount = _money(amount_usd, "amount_usd")
        if step_id in self._known:
            raise LedgerError(f"step already reserved: {step_id}")
        if amount > self.available:
            raise LedgerError(
                f"reservation of {amount} for {step_id} exceeds available {self.available}"
            )
        self._known.add(step_id)
        self._holds[step_id] = amount
        self._record("reserve", step_id, amount, Decimal("0.00"))

    def settle(self, step_id: str, actual_usd: Any) -> Decimal:
        """Settle a held step; returns the released remainder."""
        step_id = self._check_step(step_id)
        actual = _money(actual_usd, "actual_usd")
        if step_id not in self._holds:
            raise LedgerError(f"no open reservation for step: {step_id}")
        hold = self._holds[step_id]
        if actual > hold:
            raise LedgerError(f"actual {actual} for {step_id} exceeds reserved {hold}")
        remainder = hold - actual
        del self._holds[step_id]
        self._settled[step_id] = actual
        self._released[step_id] = remainder
        self._record("settle", step_id, actual, remainder)
        return remainder

    def release(self, step_id: str) -> Decimal:
        """Cancel an open hold entirely; returns the released amount."""
        step_id = self._check_step(step_id)
        if step_id not in self._holds:
            raise LedgerError(f"no open reservation for step: {step_id}")
        hold = self._holds.pop(step_id)
        self._released[step_id] = hold
        self._record("release", step_id, Decimal("0.00"), hold)
        return hold

    def snapshot(self) -> dict[str, str]:
        return {
            "cap": str(self._cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }

    def audit_log(self) -> list[dict[str, str]]:
        return [dict(e) for e in self._log]
