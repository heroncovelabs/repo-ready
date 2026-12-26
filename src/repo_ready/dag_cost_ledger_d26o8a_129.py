"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` tracks one workflow budget cap.  Each step first
places a *reservation hold* for its estimated cost; when the step finishes it is
*settled* with its actual cost, and any remainder of the hold is released back
to the budget (a partial refund).  A hold can also be cancelled outright with
:meth:`WorkflowCostLedger.release`.

All money values are :class:`decimal.Decimal` quantized to whole cents using
ROUND_HALF_UP.  Floats are rejected so that no binary rounding error can enter
the books.  Accepted inputs are ``Decimal``, ``int`` and ``str`` (for example
``"12.345"`` becomes ``12.35``).

Invariants kept after every operation::

    available = cap - reserved - settled   (never negative)
    reserved  = sum of active holds
    settled   = sum of settled actual charges

Every successful mutation appends one :class:`AuditEntry` with a sequence
number starting at 1, so the audit log is ordered and reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "DuplicateReservationError",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "UnknownStepError",
    "WorkflowCostLedger",
    "to_cents",
]

CENT = Decimal("0.01")


class LedgerError(ValueError):
    """Base class for every ledger refusal."""


class OverBudgetError(LedgerError):
    """A reservation or settlement would exceed the workflow budget."""


class DuplicateReservationError(LedgerError):
    """A step already holds, or has already settled, a reservation."""


class UnknownStepError(LedgerError):
    """The step has no active reservation."""


class InvalidTransitionError(LedgerError):
    """The requested transition is not allowed for the step's state."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Budget position in whole cents: ``available = cap - reserved - settled``."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One ledger mutation; ``seq`` is 1-based and strictly increasing."""

    seq: int
    action: str
    step_id: str
    amount: Decimal


def to_cents(value: object, field: str = "amount") -> Decimal:
    """Convert ``value`` to a Decimal quantized to whole cents (ROUND_HALF_UP).

    Accepts ``Decimal``, ``int`` (not ``bool``) and ``str``.  Raises
    :class:`TypeError` for other types (including ``float``) and
    :class:`ValueError` for unparsable or non-finite values.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{field} must be a Decimal, int or str, got {type(value).__name__}")
    if isinstance(value, str):
        try:
            number = Decimal(value.strip())
        except InvalidOperation:
            raise ValueError(f"{field} is not a valid decimal: {value!r}") from None
    else:
        number = Decimal(value)
    if not number.is_finite():
        raise ValueError(f"{field} must be finite, got {value!r}")
    return number.quantize(CENT, rounding=ROUND_HALF_UP)


def _amount(value: object, field: str) -> Decimal:
    number = to_cents(value, field)
    if number < 0:
        raise ValueError(f"{field} must not be negative, got {value!r}")
    return number


def _step_id(step_id: object) -> str:
    if not isinstance(step_id, str):
        raise TypeError(f"step_id must be a str, got {type(step_id).__name__}")
    if not step_id.strip():
        raise ValueError("step_id must not be empty")
    return step_id.strip()


class WorkflowCostLedger:
    """Budget ledger for one workflow with per-step holds and settlements."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _amount(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, Decimal] = {}
        self._settlements: dict[str, Decimal] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._log: list[AuditEntry] = []

    @property
    def cap(self) -> Decimal:
        return self._cap

    @property
    def released_total(self) -> Decimal:
        """Sum of every hold amount handed back (settlement remainders and cancels)."""
        return self._released

    def _available(self) -> Decimal:
        return self._cap - self._reserved - self._settled

    def _record(self, action: str, step_id: str, amount: Decimal) -> None:
        self._log.append(AuditEntry(len(self._log) + 1, action, step_id, amount))

    def reserve(self, step_id: object, amount_usd: object) -> Decimal:
        """Place a hold of ``amount_usd`` for ``step_id``; returns the hold.

        Raises :class:`DuplicateReservationError` if the step already holds or
        settled a reservation, and :class:`OverBudgetError` if the hold would
        push reserved plus settled spend past the cap.
        """
        step = _step_id(step_id)
        amount = _amount(amount_usd, "amount_usd")
        if step in self._holds or step in self._settlements:
            raise DuplicateReservationError(f"step {step!r} already has a reservation")
        if amount > self._available():
            raise OverBudgetError(
                f"reserving {amount} for {step!r} exceeds available {self._available()}"
            )
        self._holds[step] = amount
        self._reserved += amount
        self._record("reserve", step, amount)
        return amount

    def settle(self, step_id: object, actual_usd: object) -> Decimal:
        """Settle ``step_id`` at ``actual_usd``; the rest of its hold is released.

        Returns the released remainder.  Raises :class:`UnknownStepError` when
        the step has no active hold, :class:`InvalidTransitionError` when it was
        already settled, and :class:`OverBudgetError` when ``actual_usd`` is
        larger than the hold.
        """
        step = _step_id(step_id)
        actual = _amount(actual_usd, "actual_usd")
        if step in self._settlements:
            raise InvalidTransitionError(f"step {step!r} is already settled")
        if step not in self._holds:
            raise UnknownStepError(f"step {step!r} has no reservation to settle")
        hold = self._holds[step]
        if actual > hold:
            raise OverBudgetError(f"actual {actual} for {step!r} exceeds its hold {hold}")
        released = hold - actual
        del self._holds[step]
        self._reserved -= hold
        self._settlements[step] = actual
        self._settled += actual
        self._record("settle", step, actual)
        if released:
            self._released += released
            self._record("release", step, released)
        return released

    def release(self, step_id: object) -> Decimal:
        """Cancel the active hold of ``step_id`` without any charge; returns it."""
        step = _step_id(step_id)
        if step in self._settlements:
            raise InvalidTransitionError(f"step {step!r} is already settled")
        if step not in self._holds:
            raise UnknownStepError(f"step {step!r} has no reservation to release")
        hold = self._holds.pop(step)
        self._reserved -= hold
        self._released += hold
        self._record("release", step, hold)
        return hold

    def snapshot(self) -> BalanceSnapshot:
        """Return the current cap, reserved, settled and available amounts."""
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self._available(),
        )

    def audit_log(self) -> list[AuditEntry]:
        """Return a copy of the ordered audit entries."""
        return list(self._log)
