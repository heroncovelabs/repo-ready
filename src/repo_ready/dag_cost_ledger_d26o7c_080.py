"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Model
-----
A :class:`CostLedger` is created with a workflow budget cap.  Each step first
places a reservation hold for its estimated cost (:meth:`CostLedger.reserve`)
and later settles with its actual charge (:meth:`CostLedger.settle`).  Settling
charges the actual amount and releases the unused remainder of the hold back to
the budget (a partial refund)::

    reserved   = sum of open holds
    settled    = sum of actual settled charges
    available  = cap - reserved - settled

Every amount is a :class:`decimal.Decimal`, rounded half-up to whole cents.
Floats are rejected so results are exact and deterministic.  Only the Python
standard library is used.

Every successful transition appends an :class:`AuditEntry`; refused operations
raise a :class:`LedgerError` subclass and leave the ledger unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

CENT = Decimal("0.01")
ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Base class for all refused ledger operations."""


class NegativeAmountError(LedgerError):
    """An amount (cap, reservation or settlement) was negative."""


class DuplicateStepError(LedgerError):
    """A step already holds a reservation or has been settled."""


class UnreservedStepError(LedgerError):
    """A settlement referenced a step that has no open reservation."""


class InvalidTransitionError(LedgerError):
    """An operation is not allowed in the step's current state."""


class OverBudgetError(LedgerError):
    """An operation would exceed the workflow cap or the step's hold."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances of a ledger, all rounded to cents."""

    cap_usd: Decimal
    reserved_usd: Decimal
    settled_usd: Decimal
    available_usd: Decimal

    def as_dict(self) -> dict[str, str]:
        """Return the balances as fixed two-decimal strings, in a stable order."""
        return {
            "cap_usd": str(self.cap_usd),
            "reserved_usd": str(self.reserved_usd),
            "settled_usd": str(self.settled_usd),
            "available_usd": str(self.available_usd),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger transition.  ``seq`` starts at 1 and increases."""

    seq: int
    action: str
    step_id: str
    amount_usd: Decimal


def _to_cents(value: object, name: str) -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, bool) or isinstance(value, float):
        raise TypeError(
            f"{name} must be a Decimal, int or str, not {type(value).__name__}"
        )
    if isinstance(value, Decimal):
        amount = value
    elif isinstance(value, int):
        amount = Decimal(value)
    elif isinstance(value, str):
        try:
            amount = Decimal(value.strip())
        except InvalidOperation:
            raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    else:
        raise TypeError(
            f"{name} must be a Decimal, int or str, not {type(value).__name__}"
        )
    if not amount.is_finite():
        raise ValueError(f"{name} must be a finite number")
    if amount < 0:
        raise NegativeAmountError(f"{name} must not be negative: {amount}")
    try:
        return amount.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise ValueError(f"{name} is too large: {amount}") from None


def _check_step_id(step_id: object) -> str:
    if not isinstance(step_id, str) or not step_id.strip():
        raise ValueError("step_id must be a non-empty string")
    return step_id


class CostLedger:
    """Track a workflow's cap, step holds, settled charges and releases."""

    def __init__(self, workflow_id: str, workflow_cap_usd: object) -> None:
        if not isinstance(workflow_id, str) or not workflow_id.strip():
            raise ValueError("workflow_id must be a non-empty string")
        self.workflow_id = workflow_id
        self.workflow_cap_usd = _to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, Decimal] = {}
        self._settled: dict[str, Decimal] = {}
        self._reserved = ZERO
        self._settled_total = ZERO
        self._released_total = ZERO
        self._audit: list[AuditEntry] = []

    @property
    def reserved_usd(self) -> Decimal:
        return self._reserved

    @property
    def settled_usd(self) -> Decimal:
        return self._settled_total

    @property
    def released_usd(self) -> Decimal:
        return self._released_total

    @property
    def available_usd(self) -> Decimal:
        return self.workflow_cap_usd - self._reserved - self._settled_total

    @property
    def holds(self) -> dict[str, Decimal]:
        """Copy of the open reservation holds, in reservation order."""
        return dict(self._holds)

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap_usd=self.workflow_cap_usd,
            reserved_usd=self._reserved,
            settled_usd=self._settled_total,
            available_usd=self.available_usd,
        )

    def reserve(self, step_id: str, amount_usd: object) -> Decimal:
        """Place a hold for ``step_id``; refuse duplicates and over-commitment."""
        step_id = _check_step_id(step_id)
        amount = _to_cents(amount_usd, "amount_usd")
        if step_id in self._holds or step_id in self._settled:
            raise DuplicateStepError(f"step {step_id!r} already has a reservation")
        if amount > self.available_usd:
            raise OverBudgetError(
                f"reserving {amount} for {step_id!r} exceeds available "
                f"{self.available_usd} (cap {self.workflow_cap_usd})"
            )
        self._holds[step_id] = amount
        self._reserved += amount
        self._append("reserve", step_id, amount)
        return amount

    def settle(self, step_id: str, actual_usd: object) -> Decimal:
        """Charge the actual cost of a reserved step and refund the remainder.

        Returns the released (refunded) amount.
        """
        step_id = _check_step_id(step_id)
        actual = _to_cents(actual_usd, "actual_usd")
        if step_id not in self._holds:
            if step_id in self._settled:
                raise InvalidTransitionError(f"step {step_id!r} is already settled")
            raise UnreservedStepError(f"step {step_id!r} has no reservation")
        hold = self._holds[step_id]
        if actual > hold:
            raise OverBudgetError(
                f"actual {actual} for {step_id!r} exceeds its hold {hold}"
            )
        released = hold - actual
        del self._holds[step_id]
        self._settled[step_id] = actual
        self._reserved -= hold
        self._settled_total += actual
        self._append("settle", step_id, actual)
        if released > 0:
            self._released_total += released
            self._append("release", step_id, released)
        return released

    def _append(self, action: str, step_id: str, amount: Decimal) -> None:
        self._audit.append(
            AuditEntry(
                seq=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount_usd=amount,
            )
        )
