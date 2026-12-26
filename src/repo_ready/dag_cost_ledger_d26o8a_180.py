"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`CostLedger` tracks one workflow budget cap in USD.  Each step first
places a reservation *hold* for its estimated cost; when the step finishes it
is *settled* with its actual charge, and any part of the hold that was not
charged is released back to the budget (a partial refund).  A hold may also be
released outright without any charge.

All money is :class:`decimal.Decimal` quantized to whole cents with
``ROUND_HALF_UP``.  Floats are refused because their binary value is inexact.
Inputs may be ``Decimal``, ``int`` or ``str``.

Invariants:

- ``reserved + settled <= cap`` at all times; a reservation or settlement that
  would break this is refused and leaves the ledger unchanged.
- A step id can be reserved only once in the lifetime of the ledger.
- Only a step with an open hold can be settled or released.

Every accepted action appends an :class:`AuditEntry` with a sequence number
starting at 1, so the log order is the order of events.  The balance is
reported as a :class:`BalanceSnapshot` where ``available = cap - reserved -
settled``.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "CostLedger",
    "DuplicateStepError",
    "LedgerError",
    "OverBudgetError",
    "UnreservedStepError",
    "to_cents",
]

CENT = Decimal("0.01")
ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Base class for every rejected ledger operation."""


class OverBudgetError(LedgerError):
    """A reservation or settlement would exceed the cap or its hold."""


class DuplicateStepError(LedgerError):
    """A step id was already reserved once in this ledger."""


class UnreservedStepError(LedgerError):
    """A step has no open hold, so it cannot be settled or released."""


def to_cents(value: object, field: str = "amount") -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded to whole cents.

    Accepts ``Decimal``, ``int`` or ``str``; rejects ``bool`` and ``float``
    with :class:`TypeError`.  Rounds half up to 0.01.  Raises
    :class:`LedgerError` for malformed, non-finite or negative values.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(
            f"{field} must be a Decimal, int or str, got {type(value).__name__}"
        )
    try:
        amount = value if isinstance(value, Decimal) else Decimal(value)
    except (InvalidOperation, ValueError):
        raise LedgerError(f"{field} is not a valid decimal amount: {value!r}") from None
    if not amount.is_finite():
        raise LedgerError(f"{field} must be finite, got {value!r}")
    if amount < 0:
        raise LedgerError(f"{field} must not be negative, got {value!r}")
    try:
        return amount.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise LedgerError(f"{field} is too large: {value!r}") from None


def _step_key(step_id: object) -> str:
    if not isinstance(step_id, str):
        raise TypeError(f"step_id must be a str, got {type(step_id).__name__}")
    key = step_id.strip()
    if not key:
        raise LedgerError("step_id must not be empty")
    return key


@dataclass(frozen=True)
class BalanceSnapshot:
    """Cap, open holds, settled charges and remaining budget, in USD."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        """Return the balances as fixed two-decimal strings, in a stable order."""
        return {
            "cap": f"{self.cap:.2f}",
            "reserved": f"{self.reserved:.2f}",
            "settled": f"{self.settled:.2f}",
            "available": f"{self.available:.2f}",
        }


@dataclass(frozen=True)
class AuditEntry:
    """One accepted ledger action; ``action`` is reserve, settle, refund or release."""

    seq: int
    action: str
    step_id: str
    amount: Decimal


class CostLedger:
    """Budget ledger for one workflow; see the module docstring for the rules."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, Decimal] = {}
        self._charges: dict[str, Decimal] = {}
        self._seen: set[str] = set()
        self._released = ZERO
        self._log: list[AuditEntry] = []

    def _record(self, action: str, step_id: str, amount: Decimal) -> None:
        self._log.append(AuditEntry(len(self._log) + 1, action, step_id, amount))

    @property
    def reserved(self) -> Decimal:
        """Sum of the open holds."""
        return sum(self._holds.values(), ZERO)

    @property
    def settled(self) -> Decimal:
        """Sum of the actual charges booked so far."""
        return sum(self._charges.values(), ZERO)

    @property
    def released(self) -> Decimal:
        """Total of hold remainders returned to the budget."""
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """All accepted actions, oldest first."""
        return tuple(self._log)

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        reserved = self.reserved
        settled = self.settled
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            available=self._cap - reserved - settled,
        )

    def reserve(self, step_id: str, amount: object) -> Decimal:
        """Place a hold of ``amount`` for a new step and return the held amount.

        Raises :class:`DuplicateStepError` if the step was ever reserved, and
        :class:`OverBudgetError` if the hold would exceed the remaining budget.
        """
        key = _step_key(step_id)
        cents = to_cents(amount)
        if key in self._seen:
            raise DuplicateStepError(f"step {key!r} is already reserved")
        if self.reserved + self.settled + cents > self._cap:
            raise OverBudgetError(
                f"reserving {cents} for {key!r} exceeds the workflow cap {self._cap}"
            )
        self._seen.add(key)
        self._holds[key] = cents
        self._record("reserve", key, cents)
        return cents

    def settle(self, step_id: str, actual: object) -> Decimal:
        """Charge ``actual`` against the hold of ``step_id``.

        The unused part of the hold is released.  Returns the released
        remainder.  Raises :class:`UnreservedStepError` if the step has no open
        hold and :class:`OverBudgetError` if ``actual`` exceeds the hold.
        """
        key = _step_key(step_id)
        if key not in self._holds:
            raise UnreservedStepError(f"step {key!r} has no open reservation")
        cents = to_cents(actual, "actual")
        hold = self._holds[key]
        if cents > hold:
            raise OverBudgetError(f"actual {cents} for {key!r} exceeds its hold {hold}")
        del self._holds[key]
        self._charges[key] = cents
        self._record("settle", key, cents)
        remainder = hold - cents
        if remainder > 0:
            self._released += remainder
            self._record("refund", key, remainder)
        return remainder

    def release(self, step_id: str) -> Decimal:
        """Cancel the open hold of ``step_id`` without charging; return its amount."""
        key = _step_key(step_id)
        if key not in self._holds:
            raise UnreservedStepError(f"step {key!r} has no open reservation")
        hold = self._holds.pop(key)
        self._released += hold
        self._record("release", key, hold)
        return hold
