"""Exact-Decimal workflow cost ledger with reservation holds and reconciliation."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from typing import Dict, List, Union

CENT = Decimal("0.01")
ZERO = Decimal("0.00")
Number = Union[Decimal, int, str]


class LedgerError(ValueError):
    """Base error for invalid ledger operations."""


class OverBudgetError(LedgerError):
    """Raised when a reservation or settlement would exceed the cap."""


class InvalidTransitionError(LedgerError):
    """Raised for duplicate reservations or settling unreserved/settled steps."""


def to_cents(value: Number) -> Decimal:
    """Convert to a Decimal quantized to cents (ROUND_HALF_UP); floats are refused."""
    if isinstance(value, (float, bool)):
        raise TypeError("floats are not allowed; use Decimal, int or str")
    try:
        amount = value if isinstance(value, Decimal) else Decimal(value)
    except Exception as exc:
        raise LedgerError(f"invalid amount: {value!r}") from exc
    if not amount.is_finite():
        raise LedgerError(f"invalid amount: {value!r}")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class AuditEntry:
    seq: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal = ZERO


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
class CostLedger:
    workflow_cap_usd: Number
    _holds: Dict[str, Decimal] = field(default_factory=dict, init=False)
    _settled_steps: Dict[str, Decimal] = field(default_factory=dict, init=False)
    _log: List[AuditEntry] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        cap = to_cents(self.workflow_cap_usd)
        if cap < 0:
            raise LedgerError("workflow cap must not be negative")
        self.workflow_cap_usd = cap

    @property
    def reserved(self) -> Decimal:
        return sum(self._holds.values(), ZERO)

    @property
    def settled(self) -> Decimal:
        return sum(self._settled_steps.values(), ZERO)

    @property
    def available(self) -> Decimal:
        return self.workflow_cap_usd - self.reserved - self.settled

    def _record(self, action: str, step_id: str, amount: Decimal,
                released: Decimal = ZERO) -> None:
        self._log.append(AuditEntry(len(self._log) + 1, action, step_id, amount, released))

    @staticmethod
    def _check_step(step_id: str) -> None:
        if not isinstance(step_id, str) or not step_id:
            raise LedgerError("step_id must be a non-empty string")

    def reserve(self, step_id: str, amount: Number) -> Snapshot:
        self._check_step(step_id)
        amt = to_cents(amount)
        if amt < 0:
            raise LedgerError("reservation amount must not be negative")
        if step_id in self._holds or step_id in self._settled_steps:
            raise InvalidTransitionError(f"step already reserved: {step_id}")
        if amt > self.available:
            raise OverBudgetError(
                f"reservation {amt} for {step_id} exceeds available {self.available}"
            )
        self._holds[step_id] = amt
        self._record("reserve", step_id, amt)
        return self.snapshot()

    def settle(self, step_id: str, actual: Number) -> Snapshot:
        self._check_step(step_id)
        amt = to_cents(actual)
        if amt < 0:
            raise LedgerError("settlement amount must not be negative")
        if step_id not in self._holds:
            raise InvalidTransitionError(f"step has no open reservation: {step_id}")
        hold = self._holds[step_id]
        # An overrun beyond the hold may only draw on uncommitted budget.
        if amt > hold and amt - hold > self.available:
            raise OverBudgetError(
                f"settlement {amt} for {step_id} exceeds hold {hold} and available budget"
            )
        del self._holds[step_id]
        self._settled_steps[step_id] = amt
        self._record("settle", step_id, amt, max(hold - amt, ZERO))
        return self.snapshot()

    def release(self, step_id: str) -> Snapshot:
        """Cancel an open reservation, returning the whole hold."""
        self._check_step(step_id)
        if step_id not in self._holds:
            raise InvalidTransitionError(f"step has no open reservation: {step_id}")
        hold = self._holds.pop(step_id)
        self._record("release", step_id, ZERO, hold)
        return self.snapshot()

    def snapshot(self) -> Snapshot:
        return Snapshot(self.workflow_cap_usd, self.reserved, self.settled, self.available)

    def audit_log(self) -> List[AuditEntry]:
        return list(self._log)
