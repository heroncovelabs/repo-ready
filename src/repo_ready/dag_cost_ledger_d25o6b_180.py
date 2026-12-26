"""Exact-Decimal workflow cost ledger with reservation holds and reconciliation.

A :class:`CostLedger` enforces ``workflow_cap_usd``.  Each step first places a
reservation hold, then settles with its actual charge; the unused remainder is
released.  Money is rounded half-up to cents; floats are rejected.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

CENT = Decimal("0.01")


class LedgerError(ValueError):
    """Base class for ledger refusals."""


class InvalidAmountError(LedgerError):
    """Amount is not a non-negative Decimal-compatible value."""


class OverBudgetError(LedgerError):
    """Reservation or settlement would exceed the workflow cap."""


class InvalidTransitionError(LedgerError):
    """Step operation is not valid in the step's current state."""


def to_money(value: object) -> Decimal:
    """Convert int/str/Decimal to a non-negative cent-rounded Decimal."""
    if isinstance(value, (bool, float)):
        raise InvalidAmountError("amount must be Decimal, int or str, not float/bool")
    try:
        amount = value if isinstance(value, Decimal) else Decimal(str(value))
    except Exception as exc:
        raise InvalidAmountError(f"invalid amount: {value!r}") from exc
    if not amount.is_finite():
        raise InvalidAmountError("amount must be finite")
    amount = amount.quantize(CENT, rounding=ROUND_HALF_UP)
    if amount < 0:
        raise InvalidAmountError("amount must not be negative")
    return amount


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


@dataclass(frozen=True)
class AuditEntry:
    seq: int
    action: str
    step: str
    amount: Decimal
    released: Decimal
    snapshot: Snapshot


class CostLedger:
    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_money(workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._settled_steps: dict[str, Decimal] = {}
        self._settled = Decimal("0.00")
        self._log: list[AuditEntry] = []

    @property
    def reserved(self) -> Decimal:
        return sum(self._holds.values(), Decimal("0.00"))

    def snapshot(self) -> Snapshot:
        reserved = self.reserved
        return Snapshot(
            cap=self._cap,
            reserved=reserved,
            settled=self._settled,
            available=self._cap - reserved - self._settled,
        )

    def audit_log(self) -> list[AuditEntry]:
        return list(self._log)

    def _record(self, action: str, step: str, amount: Decimal, released: Decimal) -> None:
        self._log.append(
            AuditEntry(len(self._log) + 1, action, step, amount, released, self.snapshot())
        )

    def reserve(self, step: str, amount_usd: object) -> Snapshot:
        amount = to_money(amount_usd)
        if step in self._holds or step in self._settled_steps:
            raise InvalidTransitionError(f"step {step!r} already reserved")
        if amount > self.snapshot().available:
            raise OverBudgetError(f"reservation {amount} for {step!r} exceeds available")
        self._holds[step] = amount
        self._record("reserve", step, amount, Decimal("0.00"))
        return self.snapshot()

    def settle(self, step: str, actual_usd: object) -> Decimal:
        """Settle a held step; return the released remainder."""
        actual = to_money(actual_usd)
        if step not in self._holds:
            raise InvalidTransitionError(f"step {step!r} has no active reservation")
        hold = self._holds[step]
        if actual > hold:
            raise OverBudgetError(f"actual {actual} exceeds reservation {hold} for {step!r}")
        del self._holds[step]
        self._settled_steps[step] = actual
        self._settled += actual
        released = hold - actual
        self._record("settle", step, actual, released)
        return released

    def release(self, step: str) -> Decimal:
        """Cancel a hold without charge; return the released amount."""
        if step not in self._holds:
            raise InvalidTransitionError(f"step {step!r} has no active reservation")
        hold = self._holds.pop(step)
        self._record("release", step, Decimal("0.00"), hold)
        return hold

    def reconcile(self) -> Snapshot:
        """Require all holds closed; reserved must be zero."""
        if self._holds:
            raise InvalidTransitionError("open reservations: " + ", ".join(sorted(self._holds)))
        return self.snapshot()
