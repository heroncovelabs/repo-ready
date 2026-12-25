"""Exact-Decimal workflow cost ledger with reservation holds.

A :class:`CostLedger` enforces a ``workflow_cap_usd`` budget.  Each step first
reserves a hold, then settles with its actual charge; the unused remainder is
released.  All amounts are :class:`~decimal.Decimal` quantized to cents.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

CENT = Decimal("0.01")
ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Base class for ledger failures."""


class InvalidAmountError(LedgerError):
    """Amount is negative, non-finite or not a valid number."""


class OverBudgetError(LedgerError):
    """A reservation or settlement would exceed the workflow cap."""


class DuplicateReservationError(LedgerError):
    """The step already has a reservation."""


class InvalidTransitionError(LedgerError):
    """The step is not in a state allowing the requested operation."""


def to_money(value: object) -> Decimal:
    """Convert ``value`` to a non-negative cent-quantized Decimal."""
    if isinstance(value, (float, bool)):
        raise InvalidAmountError(f"unsupported amount type: {type(value).__name__}")
    try:
        amount = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise InvalidAmountError(f"invalid amount: {value!r}") from exc
    if not amount.is_finite():
        raise InvalidAmountError(f"invalid amount: {value!r}")
    if amount < 0:
        raise InvalidAmountError(f"negative amount: {value!r}")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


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
    released: Decimal = ZERO

    def as_dict(self) -> dict[str, object]:
        return {
            "seq": self.seq,
            "action": self.action,
            "step": self.step,
            "amount": str(self.amount),
            "released": str(self.released),
        }


class CostLedger:
    def __init__(self, workflow_cap_usd: object) -> None:
        self.cap = to_money(workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._settled_steps: dict[str, Decimal] = {}
        self._released: dict[str, Decimal] = {}
        self._log: list[AuditEntry] = []

    @property
    def reserved(self) -> Decimal:
        return sum(self._holds.values(), ZERO)

    @property
    def settled(self) -> Decimal:
        return sum(self._settled_steps.values(), ZERO)

    @property
    def available(self) -> Decimal:
        return self.cap - self.reserved - self.settled

    def snapshot(self) -> Snapshot:
        return Snapshot(self.cap, self.reserved, self.settled, self.available)

    def audit_log(self) -> list[AuditEntry]:
        return list(self._log)

    def released_total(self) -> Decimal:
        return sum(self._released.values(), ZERO)

    def _record(self, action: str, step: str, amount: Decimal, released: Decimal = ZERO) -> None:
        self._log.append(AuditEntry(len(self._log) + 1, action, step, amount, released))

    def reserve(self, step: str, amount: object) -> Snapshot:
        value = to_money(amount)
        if step in self._holds or step in self._settled_steps:
            raise DuplicateReservationError(f"step already reserved: {step}")
        if value > self.available:
            raise OverBudgetError(f"reservation {value} exceeds available {self.available}")
        self._holds[step] = value
        self._record("reserve", step, value)
        return self.snapshot()

    def settle(self, step: str, actual: object) -> Snapshot:
        if step in self._settled_steps:
            raise InvalidTransitionError(f"step already settled: {step}")
        if step not in self._holds:
            raise InvalidTransitionError(f"step not reserved: {step}")
        value = to_money(actual)
        hold = self._holds[step]
        if value - hold > self.available:
            raise OverBudgetError(f"charge {value} exceeds hold {hold} and available budget")
        released = max(hold - value, ZERO)
        del self._holds[step]
        self._settled_steps[step] = value
        self._released[step] = released
        self._record("settle", step, value, released)
        return self.snapshot()

    def release(self, step: str) -> Snapshot:
        """Cancel an unsettled reservation, returning the full hold."""
        if step not in self._holds:
            raise InvalidTransitionError(f"step not reserved: {step}")
        hold = self._holds.pop(step)
        self._record("release", step, ZERO, hold)
        return self.snapshot()
