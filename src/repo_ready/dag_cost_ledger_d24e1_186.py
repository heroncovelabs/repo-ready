"""Exact-Decimal workflow cost ledger with reservation holds and reconciliation."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Dict, List, Union

CENT = Decimal("0.01")
ZERO = Decimal("0.00")
Amount = Union[Decimal, int, str]


class LedgerError(ValueError):
    """Raised for invalid ledger operations."""


def _money(value: Amount, field: str = "amount") -> Decimal:
    if isinstance(value, (bool, float)):
        raise LedgerError(f"{field} must be Decimal, int or str, not {type(value).__name__}")
    try:
        d = value if isinstance(value, Decimal) else Decimal(value)
    except Exception as exc:
        raise LedgerError(f"invalid {field}: {value!r}") from exc
    if not d.is_finite():
        raise LedgerError(f"{field} must be finite")
    if d < 0:
        raise LedgerError(f"{field} must not be negative")
    return d.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class Snapshot:
    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> Dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }


class CostLedger:
    def __init__(self, workflow_cap_usd: Amount) -> None:
        self.cap = _money(workflow_cap_usd, "workflow_cap_usd")
        self._holds: Dict[str, Decimal] = {}
        self._settled_steps: Dict[str, Decimal] = {}
        self._released: Dict[str, Decimal] = {}
        self._log: List[Dict[str, object]] = []

    @property
    def reserved(self) -> Decimal:
        return sum(self._holds.values(), ZERO)

    @property
    def settled(self) -> Decimal:
        return sum(self._settled_steps.values(), ZERO)

    @property
    def released(self) -> Decimal:
        return sum(self._released.values(), ZERO)

    @property
    def available(self) -> Decimal:
        return self.cap - self.reserved - self.settled

    def snapshot(self) -> Snapshot:
        return Snapshot(self.cap, self.reserved, self.settled, self.available)

    def audit_log(self) -> List[Dict[str, object]]:
        return [dict(e) for e in self._log]

    def _record(self, action: str, step_id: str, amount: Decimal, **extra: Decimal) -> None:
        entry: Dict[str, object] = {
            "seq": len(self._log) + 1,
            "action": action,
            "step_id": step_id,
            "amount": str(amount),
        }
        for k, v in extra.items():
            entry[k] = str(v)
        entry["balance"] = self.snapshot().as_dict()
        self._log.append(entry)

    def reserve(self, step_id: str, amount: Amount) -> Snapshot:
        amt = _money(amount)
        if step_id in self._holds or step_id in self._settled_steps:
            raise LedgerError(f"duplicate reservation for step {step_id!r}")
        if amt > self.available:
            raise LedgerError(f"reservation of {amt} exceeds available budget {self.available}")
        self._holds[step_id] = amt
        self._record("reserve", step_id, amt)
        return self.snapshot()

    def settle(self, step_id: str, actual: Amount) -> Snapshot:
        act = _money(actual, "actual")
        if step_id not in self._holds:
            raise LedgerError(f"step {step_id!r} has no active reservation")
        hold = self._holds[step_id]
        if act > hold:
            raise LedgerError(f"actual charge {act} exceeds reservation {hold}")
        del self._holds[step_id]
        self._settled_steps[step_id] = act
        self._released[step_id] = hold - act
        self._record("settle", step_id, act, released=hold - act)
        return self.snapshot()

    def release(self, step_id: str) -> Snapshot:
        """Cancel a reservation entirely, returning the full hold."""
        if step_id not in self._holds:
            raise LedgerError(f"step {step_id!r} has no active reservation")
        hold = self._holds.pop(step_id)
        self._released[step_id] = hold
        self._record("release", step_id, hold)
        return self.snapshot()
