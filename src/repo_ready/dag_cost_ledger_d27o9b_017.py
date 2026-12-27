"""Exact-Decimal workflow cost ledger with reservation holds and reconciliation.

Money is quantized half-up to cents. Floats are rejected. A step is reserved
once, then either settled (actual charge, remainder released) or released.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

CENT = Decimal("0.01")


class LedgerError(ValueError):
    """Raised for invalid amounts, over-commitment or invalid transitions."""


def _money(value: Any, name: str) -> Decimal:
    if isinstance(value, bool) or isinstance(value, float):
        raise LedgerError(f"{name} must be a Decimal, int or str, not float/bool")
    if not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"{name} has unsupported type")
    try:
        d = Decimal(value)
    except InvalidOperation as exc:
        raise LedgerError(f"{name} is not a valid decimal") from exc
    if not d.is_finite():
        raise LedgerError(f"{name} must be finite")
    if d < 0:
        raise LedgerError(f"{name} must not be negative")
    return d.quantize(CENT, rounding=ROUND_HALF_UP)


class CostLedger:
    def __init__(self, workflow_cap_usd: Any) -> None:
        self._cap = _money(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, Decimal] = {}
        self._settled_steps: dict[str, Decimal] = {}
        self._released_steps: set[str] = set()
        self._released_total = Decimal("0.00")
        self._log: list[dict[str, str]] = []
        self._record("open", "", self._cap)

    @property
    def reserved(self) -> Decimal:
        return sum(self._holds.values(), Decimal("0.00"))

    @property
    def settled(self) -> Decimal:
        return sum(self._settled_steps.values(), Decimal("0.00"))

    @property
    def available(self) -> Decimal:
        return self._cap - self.reserved - self.settled

    def _record(self, action: str, step: str, amount: Decimal) -> None:
        self._log.append(
            {"seq": str(len(self._log) + 1), "action": action, "step": step,
             "amount": str(amount)}
        )

    def _step(self, step_id: Any) -> str:
        if not isinstance(step_id, str) or not step_id:
            raise LedgerError("step_id must be a non-empty string")
        return step_id

    def reserve(self, step_id: str, amount_usd: Any) -> None:
        step = self._step(step_id)
        amount = _money(amount_usd, "amount_usd")
        if step in self._holds or step in self._settled_steps or step in self._released_steps:
            raise LedgerError(f"duplicate reservation for step {step!r}")
        if amount > self.available:
            raise LedgerError(f"reservation of {amount} exceeds available {self.available}")
        self._holds[step] = amount
        self._record("reserve", step, amount)

    def settle(self, step_id: str, actual_usd: Any) -> Decimal:
        """Settle actual charge; returns the released remainder."""
        step = self._step(step_id)
        actual = _money(actual_usd, "actual_usd")
        if step not in self._holds:
            raise LedgerError(f"step {step!r} has no active reservation")
        held = self._holds[step]
        if actual > held:
            raise LedgerError(f"actual {actual} exceeds reservation {held}")
        del self._holds[step]
        self._settled_steps[step] = actual
        remainder = held - actual
        self._released_total += remainder
        self._record("settle", step, actual)
        if remainder > 0:
            self._record("release", step, remainder)
        return remainder

    def release(self, step_id: str) -> Decimal:
        """Release a whole hold without charge."""
        step = self._step(step_id)
        if step not in self._holds:
            raise LedgerError(f"step {step!r} has no active reservation")
        held = self._holds.pop(step)
        self._released_steps.add(step)
        self._released_total += held
        self._record("release", step, held)
        return held

    def snapshot(self) -> dict[str, str]:
        return {
            "cap": str(self._cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
            "released": str(self._released_total),
        }

    def audit_log(self) -> list[dict[str, str]]:
        return [dict(e) for e in self._log]
