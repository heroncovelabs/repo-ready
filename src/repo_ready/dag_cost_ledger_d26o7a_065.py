"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` tracks one workflow budget cap.  Each step first
places a *hold* (a reservation) for its estimated cost, and later *settles*
with the actual charge.  Holds count against the cap while open.

Model
-----
For a cap ``C`` the ledger keeps these balances::

    reserved  = sum of holds on steps that are not yet settled   (open holds)
    settled   = sum of actual charges                             (settled)
    available = C - reserved - settled

Settling a step with actual charge ``c`` against hold ``h``:

* ``c <= h``: the step's remainder ``h - c`` is released back to the budget.
* ``c > h``: the excess ``c - h`` is accepted only when ``available`` (the
  free budget once the hold itself is discounted) covers it.  The excess is
  recorded in :attr:`WorkflowCostLedger.excess_total`.

Reconciliation invariant, checked by :meth:`WorkflowCostLedger.reconcile`::

    holds_total + excess_total == settled + released + reserved

where ``holds_total`` is the sum of every hold ever placed.

Rules
-----
* All amounts are :class:`decimal.Decimal` (``int`` and ``str`` are accepted
  and converted).  Floats and booleans are rejected.  Amounts are rounded
  half-up to whole cents.  Negative and non-finite amounts are rejected.
* A step can be reserved once; a second reservation for the same step id is
  refused even after it settled.  Only an open reservation can be settled,
  and only once.
* Successful operations are appended to an ordered audit log.  Refused
  operations raise and leave no trace.

Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Dict, List, Tuple

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "InvalidAmountError",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "ReconciliationReport",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")


class LedgerError(Exception):
    """Base class for all ledger refusals."""


class InvalidAmountError(LedgerError, ValueError):
    """An amount or identifier has the wrong type, sign or form."""


class OverBudgetError(LedgerError):
    """An operation would commit more than the workflow cap allows."""


class InvalidTransitionError(LedgerError):
    """A step operation is not allowed in the step's current state."""


def _to_cents(name: str, value: object) -> Decimal:
    """Convert *value* to a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise InvalidAmountError(
            f"{name} must be a Decimal, int or str, got {type(value).__name__}"
        )
    try:
        number = Decimal(value)
    except (InvalidOperation, ValueError):
        raise InvalidAmountError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise InvalidAmountError(f"{name} must be finite: {value!r}")
    if number < 0:
        raise InvalidAmountError(f"{name} must not be negative: {value!r}")
    try:
        return number.quantize(_CENTS, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise InvalidAmountError(f"{name} is too large: {value!r}") from None


def _step_id(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvalidAmountError(f"step_id must be a non-empty string, got {value!r}")
    return value


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances of a ledger, all rounded to cents."""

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


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger operation, in the order it happened."""

    sequence: int
    action: str  # "reserve" or "settle"
    step_id: str
    amount: Decimal  # the hold for "reserve"; the actual charge for "settle"
    released: Decimal  # refund of the hold remainder (settle only)
    excess: Decimal  # charge above the hold (settle only)


@dataclass(frozen=True)
class ReconciliationReport:
    """Result of checking the ledger's conservation invariant."""

    holds_total: Decimal
    excess_total: Decimal
    settled: Decimal
    released: Decimal
    reserved: Decimal
    difference: Decimal  # (holds_total + excess_total) - (settled + released + reserved)

    @property
    def balanced(self) -> bool:
        return self.difference == 0


@dataclass
class _Step:
    hold: Decimal
    settled: Decimal | None = None


@dataclass
class WorkflowCostLedger:
    """Budget ledger for one workflow with a fixed cap in USD."""

    workflow_id: str
    workflow_cap_usd: Decimal | int | str
    _cap: Decimal = field(init=False)
    _steps: Dict[str, _Step] = field(init=False, default_factory=dict)
    _log: List[AuditEntry] = field(init=False, default_factory=list)
    _holds_total: Decimal = field(init=False, default=Decimal("0.00"))
    _settled_total: Decimal = field(init=False, default=Decimal("0.00"))
    _released_total: Decimal = field(init=False, default=Decimal("0.00"))
    _excess_total: Decimal = field(init=False, default=Decimal("0.00"))
    _reserved_total: Decimal = field(init=False, default=Decimal("0.00"))

    def __post_init__(self) -> None:
        if not isinstance(self.workflow_id, str) or not self.workflow_id.strip():
            raise InvalidAmountError("workflow_id must be a non-empty string")
        self._cap = _to_cents("workflow_cap_usd", self.workflow_cap_usd)

    # -- state ---------------------------------------------------------------

    @property
    def cap(self) -> Decimal:
        return self._cap

    @property
    def settled_total(self) -> Decimal:
        return self._settled_total

    @property
    def released_total(self) -> Decimal:
        return self._released_total

    @property
    def excess_total(self) -> Decimal:
        return self._excess_total

    @property
    def holds_total(self) -> Decimal:
        return self._holds_total

    @property
    def reserved_total(self) -> Decimal:
        """Sum of open (unsettled) holds."""
        return self._reserved_total

    @property
    def available(self) -> Decimal:
        return self._cap - self._reserved_total - self._settled_total

    @property
    def audit_log(self) -> Tuple[AuditEntry, ...]:
        return tuple(self._log)

    def step_state(self, step_id: str) -> str | None:
        """Return ``"reserved"``, ``"settled"`` or ``None`` if never reserved."""
        step = self._steps.get(step_id)
        if step is None:
            return None
        return "settled" if step.settled is not None else "reserved"

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved_total,
            settled=self._settled_total,
            available=self.available,
        )

    # -- transitions ---------------------------------------------------------

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold for *step_id*; refused if it exceeds the free budget."""
        step_id = _step_id(step_id)
        hold = _to_cents("amount", amount)
        if step_id in self._steps:
            raise InvalidTransitionError(f"step {step_id!r} is already reserved")
        if hold > self.available:
            raise OverBudgetError(
                f"hold {hold} for step {step_id!r} exceeds available {self.available}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._holds_total += hold
        self._reserved_total += hold
        self._log.append(
            AuditEntry(len(self._log) + 1, "reserve", step_id, hold, Decimal("0.00"), Decimal("0.00"))
        )
        return self.snapshot()

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Settle an open hold with the actual charge, refunding any remainder.

        A charge above the hold is accepted only if the free budget covers the
        excess; otherwise :class:`OverBudgetError` is raised.
        """
        step_id = _step_id(step_id)
        charge = _to_cents("actual", actual)
        step = self._steps.get(step_id)
        if step is None:
            raise InvalidTransitionError(f"step {step_id!r} has no reservation to settle")
        if step.settled is not None:
            raise InvalidTransitionError(f"step {step_id!r} is already settled")

        if charge <= step.hold:
            released = step.hold - charge
            excess = Decimal("0.00")
        else:
            released = Decimal("0.00")
            excess = charge - step.hold
            # Free budget with this step's own hold discounted from reserved.
            free = self.available + step.hold
            if charge > free:
                raise OverBudgetError(
                    f"charge {charge} for step {step_id!r} exceeds hold {step.hold} "
                    f"by {excess}, but only {self.available} is free"
                )

        step.settled = charge
        self._reserved_total -= step.hold
        self._settled_total += charge
        self._released_total += released
        self._excess_total += excess
        self._log.append(
            AuditEntry(len(self._log) + 1, "settle", step_id, charge, released, excess)
        )
        return self.snapshot()

    # -- checks --------------------------------------------------------------

    def reconcile(self) -> ReconciliationReport:
        """Check ``holds + excess == settled + released + still on hold``."""
        left = self._holds_total + self._excess_total
        right = self._settled_total + self._released_total + self._reserved_total
        return ReconciliationReport(
            holds_total=self._holds_total,
            excess_total=self._excess_total,
            settled=self._settled_total,
            released=self._released_total,
            reserved=self._reserved_total,
            difference=left - right,
        )
