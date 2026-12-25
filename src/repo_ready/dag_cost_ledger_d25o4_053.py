"""Exact-Decimal multi-step workflow cost ledger with reservation holds."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Dict, List, Union

CENT = Decimal("0.01")
ZERO = Decimal("0.00")
Number = Union[Decimal, int, str]


class LedgerError(ValueError):
    """Base error for ledger violations."""


class InvalidAmountError(LedgerError):
    """Amount is negative, non-finite or not Decimal-compatible."""


class OverBudgetError(LedgerError):
    """Operation would exceed the workflow cap or a reservation."""


class DuplicateReservationError(LedgerError):
    """Step already has a reservation."""


class UnknownStepError(LedgerError):
    """Step has no reservation."""


class InvalidTransitionError(LedgerError):
    """Step is not in a state that allows the operation."""


def to_cents(value: Number) -> Decimal:
    """Convert to a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, (float, bool)):
        raise InvalidAmountError("floats are not allowed; use Decimal or str")
    try:
        amount = value if isinstance(value, Decimal) else Decimal(value)
    except Exception as exc:  # decimal.InvalidOperation, TypeError
        raise InvalidAmountError(f"invalid amount: {value!r}") from exc
    if not amount.is_finite():
        raise InvalidAmountError("amount must be finite")
    if amount < 0:
        raise InvalidAmountError("amount must not be negative")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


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


@dataclass
class _Step:
    held: Decimal
    state: str = "reserved"  # reserved | settled | released
    charged: Decimal = ZERO
    refunded: Decimal = ZERO


class CostLedger:
    def __init__(self, workflow_cap_usd: Number) -> None:
        self.cap = to_cents(workflow_cap_usd)
        self._steps: Dict[str, _Step] = {}
        self._log: List[dict] = []

    @property
    def reserved(self) -> Decimal:
        return sum((s.held for s in self._steps.values() if s.state == "reserved"), ZERO)

    @property
    def settled(self) -> Decimal:
        return sum((s.charged for s in self._steps.values() if s.state == "settled"), ZERO)

    @property
    def available(self) -> Decimal:
        return self.cap - self.reserved - self.settled

    def _record(self, action: str, step_id: str, **amounts: Decimal) -> None:
        entry = {"seq": len(self._log) + 1, "action": action, "step_id": step_id}
        entry.update({k: str(v) for k, v in amounts.items()})
        entry["available"] = str(self.available)
        self._log.append(entry)

    def _held_step(self, step_id: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise UnknownStepError(f"step {step_id!r} has no reservation")
        if step.state != "reserved":
            raise InvalidTransitionError(f"step {step_id!r} is already {step.state}")
        return step

    def reserve(self, step_id: str, amount_usd: Number) -> Decimal:
        amount = to_cents(amount_usd)
        if step_id in self._steps:
            raise DuplicateReservationError(f"step {step_id!r} already reserved")
        if amount > self.available:
            raise OverBudgetError(f"reserving {amount} exceeds available {self.available}")
        self._steps[step_id] = _Step(held=amount)
        self._record("reserve", step_id, amount=amount)
        return amount

    def settle(self, step_id: str, actual_usd: Number) -> Decimal:
        """Settle a step at its actual cost; returns the released remainder."""
        actual = to_cents(actual_usd)
        step = self._held_step(step_id)
        if actual > step.held:
            raise OverBudgetError(
                f"actual {actual} exceeds reservation {step.held} for {step_id!r}"
            )
        refund = step.held - actual
        step.state = "settled"
        step.charged = actual
        step.refunded = refund
        self._record("settle", step_id, charged=actual, released=refund)
        return refund

    def release(self, step_id: str) -> Decimal:
        """Cancel a reservation, releasing the whole hold."""
        step = self._held_step(step_id)
        step.state = "released"
        step.refunded = step.held
        self._record("release", step_id, released=step.held)
        return step.held

    def snapshot(self) -> Snapshot:
        return Snapshot(self.cap, self.reserved, self.settled, self.available)

    def audit_log(self) -> List[dict]:
        return [dict(e) for e in self._log]

    def step_state(self, step_id: str) -> str:
        step = self._steps.get(step_id)
        if step is None:
            raise UnknownStepError(f"step {step_id!r} has no reservation")
        return step.state
