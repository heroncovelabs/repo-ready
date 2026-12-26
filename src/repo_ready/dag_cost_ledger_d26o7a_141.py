"""Exact-Decimal workflow cost ledger with reservation holds and reconciliation."""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

CENT = Decimal("0.01")


class LedgerError(ValueError):
    """Raised for invalid amounts or invalid ledger transitions."""


def to_money(value: Any, name: str = "amount") -> Decimal:
    """Convert int/str/Decimal to a Decimal rounded half-up to cents."""
    if isinstance(value, bool) or isinstance(value, float):
        raise LedgerError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    if not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"{name} has unsupported type {type(value).__name__}")
    try:
        d = Decimal(value.strip() if isinstance(value, str) else value)
    except InvalidOperation as exc:
        raise LedgerError(f"{name} is not a valid decimal: {value!r}") from exc
    if not d.is_finite():
        raise LedgerError(f"{name} must be finite")
    if d < 0:
        raise LedgerError(f"{name} must not be negative")
    return d.quantize(CENT, rounding=ROUND_HALF_UP)


class CostLedger:
    def __init__(self, workflow_cap_usd: Any) -> None:
        self._cap = to_money(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, Decimal] = {}
        self._settled_steps: dict[str, Decimal] = {}
        self._released = Decimal("0.00")
        self._log: list[dict[str, Any]] = []
        self._record("open", None, self._cap)

    @staticmethod
    def _check_step(step_id: Any) -> str:
        if not isinstance(step_id, str) or not step_id.strip():
            raise LedgerError("step_id must be a non-empty string")
        return step_id

    @property
    def reserved(self) -> Decimal:
        return sum(self._holds.values(), Decimal("0.00"))

    @property
    def settled(self) -> Decimal:
        return sum(self._settled_steps.values(), Decimal("0.00"))

    @property
    def available(self) -> Decimal:
        return self._cap - self.reserved - self.settled

    def _record(self, action: str, step_id: str | None, amount: Decimal) -> None:
        self._log.append(
            {
                "seq": len(self._log) + 1,
                "action": action,
                "step_id": step_id,
                "amount": str(amount),
            }
        )

    def reserve(self, step_id: str, amount: Any) -> Decimal:
        step_id = self._check_step(step_id)
        amt = to_money(amount)
        if step_id in self._holds or step_id in self._settled_steps:
            raise LedgerError(f"duplicate reservation for step {step_id!r}")
        if amt > self.available:
            raise LedgerError(
                f"reservation {amt} for step {step_id!r} exceeds available {self.available}"
            )
        self._holds[step_id] = amt
        self._record("reserve", step_id, amt)
        return amt

    def settle(self, step_id: str, actual: Any) -> Decimal:
        """Settle a step at its actual charge; returns the released remainder."""
        step_id = self._check_step(step_id)
        act = to_money(actual, "actual")
        if step_id not in self._holds:
            raise LedgerError(f"step {step_id!r} has no open reservation")
        held = self._holds[step_id]
        if act > held:
            raise LedgerError(f"actual {act} exceeds reservation {held} for step {step_id!r}")
        del self._holds[step_id]
        self._settled_steps[step_id] = act
        remainder = held - act
        self._released += remainder
        self._record("settle", step_id, act)
        if remainder > 0:
            self._record("release", step_id, remainder)
        return remainder

    def release(self, step_id: str) -> Decimal:
        """Cancel an open reservation, releasing the full hold."""
        step_id = self._check_step(step_id)
        if step_id not in self._holds:
            raise LedgerError(f"step {step_id!r} has no open reservation")
        held = self._holds.pop(step_id)
        self._released += held
        self._record("release", step_id, held)
        return held

    def snapshot(self) -> dict[str, str]:
        return {
            "cap": str(self._cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "released": str(self._released),
            "available": str(self.available),
        }

    def audit_log(self) -> list[dict[str, Any]]:
        return [dict(e) for e in self._log]
