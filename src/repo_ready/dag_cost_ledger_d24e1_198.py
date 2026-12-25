"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Model
-----
A :class:`WorkflowCostLedger` tracks one workflow budget.  Each step places a
reservation hold before it runs and later settles with its actual charge::

    reserved  = sum of holds on steps that are not yet settled
    settled   = sum of actual charges on settled steps
    available = workflow_cap_usd - reserved - settled

Settling a step with an actual charge below its hold releases the remainder
(a partial refund) back to the budget.  Settling above the hold is refused.

All money is :class:`decimal.Decimal` quantized to cents with half-up rounding.
Floats are rejected so results are exact and deterministic.  Every mutation
appends an ordered :class:`AuditEntry`.  Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Dict, List, Optional, Tuple, Union

CENT = Decimal("0.01")

AmountInput = Union[Decimal, int, str]


class LedgerError(ValueError):
    """Base class for all ledger errors."""


class InvalidAmountError(LedgerError):
    """An amount is not a finite, non-negative money value."""


class DuplicateReservationError(LedgerError):
    """A step already holds a reservation in this ledger."""


class UnreservedStepError(LedgerError):
    """A step was settled without a reservation."""


class InvalidTransitionError(LedgerError):
    """A step was moved through an invalid state change."""


class OverBudgetError(LedgerError):
    """An operation would exceed the workflow cap or the step's hold."""


def to_cents(value: AmountInput, name: str = "amount") -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents.

    ``float`` and ``bool`` inputs are rejected with :class:`TypeError`.
    Negative, non-finite or unparseable values raise :class:`InvalidAmountError`.
    """
    if isinstance(value, bool) or isinstance(value, float):
        raise TypeError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, (int, str)):
        try:
            dec = Decimal(value)
        except (InvalidOperation, ValueError) as exc:
            raise InvalidAmountError(f"{name} is not a valid amount: {value!r}") from exc
    else:
        raise TypeError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    if not dec.is_finite():
        raise InvalidAmountError(f"{name} must be finite: {value!r}")
    if dec < 0:
        raise InvalidAmountError(f"{name} must not be negative: {value!r}")
    return dec.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances of a workflow budget, all in cents."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> Dict[str, str]:
        """Return the snapshot as an ordered mapping of fixed-point strings."""
        return {
            "cap": f"{self.cap:.2f}",
            "reserved": f"{self.reserved:.2f}",
            "settled": f"{self.settled:.2f}",
            "available": f"{self.available:.2f}",
        }


@dataclass(frozen=True)
class AuditEntry:
    """One ordered ledger event."""

    seq: int
    action: str
    step_id: Optional[str]
    amount: Decimal
    released: Decimal = Decimal("0.00")


@dataclass
class _Hold:
    reserved: Decimal
    settled: Optional[Decimal] = None
    released: Decimal = Decimal("0.00")


class WorkflowCostLedger:
    """Budget ledger for one multi-step workflow."""

    def __init__(self, workflow_cap_usd: AmountInput) -> None:
        self._cap = to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._holds: Dict[str, _Hold] = {}
        self._log: List[AuditEntry] = []

    @property
    def workflow_cap_usd(self) -> Decimal:
        return self._cap

    @property
    def audit_log(self) -> Tuple[AuditEntry, ...]:
        """Ordered, immutable copy of the audit log."""
        return tuple(self._log)

    @staticmethod
    def _check_step(step_id: str) -> str:
        if not isinstance(step_id, str) or not step_id:
            raise LedgerError("step_id must be a non-empty string")
        return step_id

    def _append(self, action: str, step_id: Optional[str], amount: Decimal,
                released: Decimal = Decimal("0.00")) -> None:
        self._log.append(AuditEntry(len(self._log) + 1, action, step_id, amount, released))

    def _reserved_total(self) -> Decimal:
        total = Decimal("0.00")
        for hold in self._holds.values():
            if hold.settled is None:
                total += hold.reserved
        return total

    def _settled_total(self) -> Decimal:
        total = Decimal("0.00")
        for hold in self._holds.values():
            if hold.settled is not None:
                total += hold.settled
        return total

    def reserve(self, step_id: str, amount: AmountInput) -> Decimal:
        """Place a hold of ``amount`` for ``step_id``.

        Raises :class:`DuplicateReservationError` if the step already has a hold
        and :class:`OverBudgetError` if the hold exceeds the available budget.
        """
        self._check_step(step_id)
        hold_amount = to_cents(amount)
        if step_id in self._holds:
            raise DuplicateReservationError(f"step {step_id!r} is already reserved")
        available = self._cap - self._reserved_total() - self._settled_total()
        if hold_amount > available:
            raise OverBudgetError(
                f"reserving {hold_amount} for {step_id!r} exceeds available {available}"
            )
        self._holds[step_id] = _Hold(reserved=hold_amount)
        self._append("reserve", step_id, hold_amount)
        return hold_amount

    def settle(self, step_id: str, actual: AmountInput) -> Decimal:
        """Settle ``step_id`` with its ``actual`` charge.

        The unused part of the hold is released.  Returns the released amount.
        Raises :class:`UnreservedStepError` if the step has no reservation,
        :class:`InvalidTransitionError` if it was already settled, and
        :class:`OverBudgetError` if ``actual`` exceeds the hold.
        """
        self._check_step(step_id)
        charge = to_cents(actual, "actual")
        hold = self._holds.get(step_id)
        if hold is None:
            raise UnreservedStepError(f"step {step_id!r} has no reservation")
        if hold.settled is not None:
            raise InvalidTransitionError(f"step {step_id!r} is already settled")
        if charge > hold.reserved:
            raise OverBudgetError(
                f"actual {charge} exceeds reservation {hold.reserved} for {step_id!r}"
            )
        released = hold.reserved - charge
        hold.settled = charge
        hold.released = released
        self._append("settle", step_id, charge, released)
        return released

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        reserved = self._reserved_total()
        settled = self._settled_total()
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            available=self._cap - reserved - settled,
        )
