"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` owns one workflow budget cap.  Each step first
places a *hold* (a reservation of budget), then *settles* with its actual
charge.  Settlement releases any unused remainder of the hold.

Rules
-----
* All money is :class:`decimal.Decimal`, quantized to cents with
  ROUND_HALF_UP.  Floats, booleans and non-finite values are rejected.
* ``reserve`` is refused when the hold exceeds the free budget
  (``available``).
* ``settle`` with a charge at or below the hold releases the remainder.
* ``settle`` with a charge above the hold is accepted only when the excess
  fits in the free budget; the excess is then counted in the ledger.
  Otherwise it is refused and the ledger is left unchanged.
* Invalid transitions (duplicate reservation, settling an unreserved or
  already settled step, negative amounts) are refused and leave the ledger
  unchanged.

Balances
--------
With ``reserved`` = open holds and ``settled`` = actual charges::

    available = cap - reserved - settled

Reconciliation identity (exact, always)::

    holds_total + excess_total = settled + released_total + reserved

where ``holds_total`` is the sum of every hold ever placed and
``excess_total`` the sum of accepted overages.

Every accepted operation appends an :class:`AuditEntry` with a sequence
number, so the log is ordered and deterministic.  Only the standard library
is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Union

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "InvalidTransitionError",
    "LedgerError",
    "ReconciliationReport",
    "WorkflowCostLedger",
]

CENT = Decimal("0.01")

MoneyInput = Union[Decimal, int, str]


class LedgerError(ValueError):
    """Base class for all ledger refusals."""


class BudgetExceededError(LedgerError):
    """An operation would commit more than the free workflow budget."""


class InvalidTransitionError(LedgerError):
    """An operation is not valid for the step's current state."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances, all cent-quantized Decimals."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One accepted ledger operation.

    ``action`` is ``"reserve"`` or ``"settle"``.  For ``reserve`` the
    ``amount`` is the hold.  For ``settle`` the ``amount`` is the actual
    charge, ``released`` is the unused remainder refunded and ``excess`` is
    the overage beyond the hold.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal = Decimal("0.00")
    excess: Decimal = Decimal("0.00")


@dataclass(frozen=True)
class ReconciliationReport:
    """Result of checking the ledger identity."""

    holds_total: Decimal
    excess_total: Decimal
    settled: Decimal
    released: Decimal
    reserved: Decimal
    difference: Decimal
    within_cap: bool

    @property
    def balanced(self) -> bool:
        return self.difference == Decimal("0.00") and self.within_cap


def _money(value: object, name: str, *, allow_zero: bool = True) -> Decimal:
    """Validate and quantize a money amount to cents (ROUND_HALF_UP)."""
    if isinstance(value, bool) or isinstance(value, float):
        raise TypeError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    if isinstance(value, Decimal):
        amount = value
    elif isinstance(value, (int, str)):
        try:
            amount = Decimal(value)
        except (InvalidOperation, ValueError) as exc:
            raise LedgerError(f"{name} is not a valid amount: {value!r}") from exc
    else:
        raise TypeError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    if not amount.is_finite():
        raise LedgerError(f"{name} must be finite")
    if amount < 0:
        raise LedgerError(f"{name} must not be negative: {amount}")
    if not allow_zero and amount == 0:
        raise LedgerError(f"{name} must be positive")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


def _step_id(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LedgerError("step_id must be a non-empty string")
    return value


@dataclass
class WorkflowCostLedger:
    """Budget ledger for one multi-step workflow."""

    workflow_cap_usd: MoneyInput
    _cap: Decimal = field(init=False)
    _holds: dict[str, Decimal] = field(default_factory=dict, init=False)
    _seen: set[str] = field(default_factory=set, init=False)
    _settled: Decimal = field(default=Decimal("0.00"), init=False)
    _holds_total: Decimal = field(default=Decimal("0.00"), init=False)
    _released_total: Decimal = field(default=Decimal("0.00"), init=False)
    _excess_total: Decimal = field(default=Decimal("0.00"), init=False)
    _log: list[AuditEntry] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self._cap = _money(self.workflow_cap_usd, "workflow_cap_usd")

    # -- balances -----------------------------------------------------------

    @property
    def reserved(self) -> Decimal:
        """Sum of open holds."""
        return sum(self._holds.values(), Decimal("0.00")).quantize(CENT)

    @property
    def settled(self) -> Decimal:
        return self._settled

    @property
    def available(self) -> Decimal:
        """Free budget: cap minus open holds minus settled charges."""
        return self._cap - self.reserved - self._settled

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self.reserved,
            settled=self._settled,
            available=self.available,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    # -- transitions --------------------------------------------------------

    def reserve(self, step_id: str, amount: MoneyInput) -> BalanceSnapshot:
        """Place a hold for ``step_id``; refused if it exceeds the free budget."""
        step = _step_id(step_id)
        hold = _money(amount, "amount")
        if step in self._seen:
            raise InvalidTransitionError(f"step {step!r} already has a reservation")
        if hold > self.available:
            raise BudgetExceededError(
                f"hold {hold} for step {step!r} exceeds available {self.available}"
            )
        self._holds[step] = hold
        self._seen.add(step)
        self._holds_total += hold
        self._log.append(AuditEntry(len(self._log) + 1, "reserve", step, hold))
        return self.snapshot()

    def settle(self, step_id: str, charge: MoneyInput) -> BalanceSnapshot:
        """Settle an open hold with the actual ``charge``.

        A charge below the hold refunds the remainder.  A charge above the
        hold is accepted only if the excess fits in the free budget.
        """
        step = _step_id(step_id)
        actual = _money(charge, "charge")
        if step not in self._holds:
            raise InvalidTransitionError(f"step {step!r} has no open reservation")
        hold = self._holds[step]
        if actual <= hold:
            released = hold - actual
            excess = Decimal("0.00")
        else:
            released = Decimal("0.00")
            excess = actual - hold
            # available still counts this step's hold, so the excess must fit
            # in what remains after the hold is consumed.
            if excess > self.available:
                raise BudgetExceededError(
                    f"excess {excess} for step {step!r} exceeds free budget {self.available}"
                )
        del self._holds[step]
        self._settled += actual
        self._released_total += released
        self._excess_total += excess
        self._log.append(AuditEntry(len(self._log) + 1, "settle", step, actual, released, excess))
        return self.snapshot()

    # -- reconciliation -----------------------------------------------------

    def reconcile(self) -> ReconciliationReport:
        """Check ``holds + excess = settled + released + still on hold``."""
        zero = Decimal("0.00")
        lhs = self._holds_total + self._excess_total
        rhs = self._settled + self._released_total + self.reserved
        within_cap = self._settled + self.reserved <= self._cap
        return ReconciliationReport(
            holds_total=self._holds_total,
            excess_total=self._excess_total,
            settled=self._settled,
            released=self._released_total,
            reserved=self.reserved,
            difference=(lhs - rhs).quantize(CENT) if lhs != rhs else zero,
            within_cap=within_cap,
        )
