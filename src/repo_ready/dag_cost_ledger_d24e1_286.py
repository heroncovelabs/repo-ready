"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Every amount is a :class:`decimal.Decimal` quantized to whole cents using
``ROUND_HALF_UP``; floats are refused so no binary rounding error can enter
the books.

Model
-----
The workflow has a budget cap. Each step places a reservation hold before it
runs, and the hold must fit in what is still available::

    available = cap - reserved - settled

When a step settles, its actual charge replaces the hold and any remainder
(``hold - actual``) is released back to the budget. A step may also be
released outright (cancelled) without a charge.

Every mutation appends an :class:`AuditEntry`; :meth:`CostLedger.reconcile`
re-derives the balances from the per-step holds and checks them.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Dict, Tuple, Union

CENT = Decimal("0.01")
ZERO = Decimal("0.00")

RESERVED = "reserved"
SETTLED = "settled"
RELEASED = "released"

AmountLike = Union[Decimal, int, str]


class LedgerError(ValueError):
    """Base class for all ledger refusals."""


class NegativeAmountError(LedgerError):
    """An amount or cap was negative."""


class DuplicateStepError(LedgerError):
    """A step already has (or had) a reservation."""


class UnreservedStepError(LedgerError):
    """The step has no reservation to settle or release."""


class OverBudgetError(LedgerError):
    """The operation would commit more than the workflow cap allows."""


class InvalidTransitionError(LedgerError):
    """The step is not in a state that permits the operation."""


def to_cents(value: AmountLike, name: str = "amount") -> Decimal:
    """Return ``value`` as a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(
            f"{name} must be Decimal, int or str, not {type(value).__name__}"
        )
    if isinstance(value, str):
        try:
            number = Decimal(value.strip())
        except InvalidOperation:
            raise LedgerError(f"{name} is not a decimal number: {value!r}") from None
    else:
        number = Decimal(value)
    if not number.is_finite():
        raise LedgerError(f"{name} must be finite")
    if number < 0:
        raise NegativeAmountError(f"{name} must not be negative: {value}")
    try:
        cents = number.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise LedgerError(f"{name} is too large: {value}") from None
    return ZERO if cents == 0 else cents


@dataclass
class _Hold:
    amount: Decimal
    status: str
    actual: Decimal = ZERO


@dataclass(frozen=True)
class AuditEntry:
    seq: int
    action: str
    step_id: str
    amount: Decimal
    available_after: Decimal


class CostLedger:
    """Track a workflow budget cap, per-step holds, settlements and releases."""

    def __init__(self, workflow_cap_usd: AmountLike) -> None:
        self._cap = to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._holds: Dict[str, _Hold] = {}
        self._reserved = ZERO
        self._settled = ZERO
        self._released = ZERO
        self._log: list = []

    # ----------------------------------------------------------- helpers
    @property
    def available(self) -> Decimal:
        return self._cap - self._reserved - self._settled

    @staticmethod
    def _check_step_id(step_id: str) -> None:
        if not isinstance(step_id, str) or not step_id:
            raise LedgerError("step_id must be a non-empty string")

    def _get_hold(self, step_id: str, status: str) -> _Hold:
        self._check_step_id(step_id)
        hold = self._holds.get(step_id)
        if hold is None:
            raise UnreservedStepError(f"step {step_id!r} has no reservation")
        if hold.status != status:
            raise InvalidTransitionError(
                f"step {step_id!r} is {hold.status}, expected {status}"
            )
        return hold

    def _record(self, action: str, step_id: str, amount: Decimal) -> None:
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                available_after=self.available,
            )
        )

    # --------------------------------------------------------- mutations
    def reserve(self, step_id: str, amount: AmountLike) -> Decimal:
        """Place a hold of ``amount`` for ``step_id``; refuse over-commitment."""
        self._check_step_id(step_id)
        hold_amount = to_cents(amount, "amount")
        if step_id in self._holds:
            raise DuplicateStepError(f"step {step_id!r} already has a reservation")
        if hold_amount > self.available:
            raise OverBudgetError(
                f"reserve {hold_amount} for {step_id!r} exceeds available {self.available}"
            )
        self._holds[step_id] = _Hold(amount=hold_amount, status=RESERVED)
        self._reserved += hold_amount
        self._record("reserve", step_id, hold_amount)
        return hold_amount

    def settle(self, step_id: str, actual: AmountLike) -> Decimal:
        """Charge ``actual`` against the hold; the remainder is released."""
        charge = to_cents(actual, "actual")
        hold = self._get_hold(step_id, RESERVED)
        if charge > hold.amount:
            raise OverBudgetError(
                f"actual {charge} exceeds reservation {hold.amount} for {step_id!r}"
            )
        remainder = hold.amount - charge
        hold.status = SETTLED
        hold.actual = charge
        self._reserved -= hold.amount
        self._settled += charge
        self._released += remainder
        self._record("settle", step_id, charge)
        if remainder > 0:
            self._record("release", step_id, remainder)
        return charge

    def release(self, step_id: str) -> Decimal:
        """Cancel the hold for ``step_id`` without charging anything."""
        hold = self._get_hold(step_id, RESERVED)
        hold.status = RELEASED
        self._reserved -= hold.amount
        self._released += hold.amount
        self._record("release", step_id, hold.amount)
        return hold.amount

    # ------------------------------------------------------------- views
    def snapshot(self) -> Dict[str, str]:
        """Deterministic balances, each formatted with two decimal places."""
        return {
            "cap": f"{self._cap:.2f}",
            "reserved": f"{self._reserved:.2f}",
            "settled": f"{self._settled:.2f}",
            "available": f"{self.available:.2f}",
        }

    @property
    def audit_log(self) -> Tuple[AuditEntry, ...]:
        return tuple(self._log)

    def reconcile(self) -> Dict[str, str]:
        """Re-derive every balance from the holds; raise LedgerError on mismatch."""
        reserved = sum((h.amount for h in self._holds.values() if h.status == RESERVED), ZERO)
        settled = sum((h.actual for h in self._holds.values() if h.status == SETTLED), ZERO)
        released = sum(
            (
                h.amount - h.actual if h.status == SETTLED
                else h.amount if h.status == RELEASED
                else ZERO
                for h in self._holds.values()
            ),
            ZERO,
        )
        if (reserved, settled, released) != (self._reserved, self._settled, self._released):
            raise LedgerError("ledger reconciliation failed: balances disagree with holds")
        if self._reserved + self._settled > self._cap:
            raise LedgerError("ledger reconciliation failed: cap exceeded")
        return self.snapshot()
