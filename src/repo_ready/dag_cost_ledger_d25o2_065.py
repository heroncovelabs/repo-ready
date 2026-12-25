"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`CostLedger` tracks one workflow budget cap in USD.  Each step first
places a reservation hold for its estimated cost (:meth:`CostLedger.reserve`).
When the step finishes, :meth:`CostLedger.settle` records the actual charge;
any part of the hold that was not used is released back to the budget (a
partial refund).  :meth:`CostLedger.release` cancels a hold entirely.

Rules:

- All money is a :class:`decimal.Decimal` quantized to whole cents with
  ``ROUND_HALF_UP``.  ``float`` inputs are refused because they are inexact.
- Holds plus settled charges may never exceed the cap, so a reservation
  larger than the available balance is refused.
- A step can be reserved once.  It can be settled or released only while its
  hold is open, and an actual charge may not exceed its hold.
- Every successful transition appends an :class:`AuditEntry`; the log is
  ordered by sequence number and :meth:`CostLedger.reconcile` replays it to
  check the current balances.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Union

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "CostLedger",
    "InvalidTransitionError",
    "LedgerError",
    "ReconciliationReport",
    "to_cents",
]

CENT = Decimal("0.01")
ZERO = Decimal("0.00")

AmountInput = Union[str, int, Decimal]


class LedgerError(ValueError):
    """Base class for every error raised by the cost ledger."""


class BudgetExceededError(LedgerError):
    """A reservation or charge would push the workflow past its cap."""


class InvalidTransitionError(LedgerError):
    """A step operation is not allowed in the step's current state."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Workflow balances in USD; ``available = cap - reserved - settled``."""

    cap_usd: Decimal
    reserved_usd: Decimal
    settled_usd: Decimal
    available_usd: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger transition.

    ``action`` is ``"reserve"``, ``"settle"`` or ``"release"``.  For
    ``"settle"`` the amount is the actual charge; for ``"release"`` it is the
    amount returned to the budget.
    """

    sequence: int
    action: str
    step_id: str
    amount_usd: Decimal


@dataclass(frozen=True)
class ReconciliationReport:
    """Result of replaying the audit log against the current balances."""

    matches: bool
    replayed: BalanceSnapshot
    current: BalanceSnapshot
    released_usd: Decimal


def to_cents(value: AmountInput, field: str = "amount") -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents.

    Accepts ``str``, ``int`` and ``Decimal``.  Raises :class:`TypeError` for
    other types (including ``float`` and ``bool``) and :class:`ValueError` for
    malformed, non-finite or negative values.
    """
    if isinstance(value, bool) or not isinstance(value, (str, int, Decimal)):
        raise TypeError(
            f"{field} must be a str, int or Decimal, got {type(value).__name__}"
        )
    text = value.strip() if isinstance(value, str) else value
    try:
        amount = Decimal(text)
    except (InvalidOperation, ValueError):
        raise ValueError(f"{field} is not a valid decimal amount: {value!r}") from None
    if not amount.is_finite():
        raise ValueError(f"{field} must be finite, got {value!r}")
    if amount < 0:
        raise ValueError(f"{field} must not be negative, got {value!r}")
    try:
        return amount.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise ValueError(f"{field} is too large: {value!r}") from None


def _step_id(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"step_id must be a str, got {type(value).__name__}")
    step = value.strip()
    if not step:
        raise ValueError("step_id must not be empty")
    return step


class CostLedger:
    """Budget ledger for one multi-step workflow."""

    def __init__(self, workflow_cap_usd: AmountInput) -> None:
        self._cap = to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, Decimal] = {}
        self._settled: dict[str, Decimal] = {}
        self._released = ZERO
        self._log: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Audit entries in the order they happened."""
        return tuple(self._log)

    @property
    def released_usd(self) -> Decimal:
        """Total USD returned to the budget by settlements and releases."""
        return self._released

    def snapshot(self) -> BalanceSnapshot:
        """Return the current cap, reserved, settled and available USD."""
        reserved = sum(self._holds.values(), ZERO)
        settled = sum(self._settled.values(), ZERO)
        return BalanceSnapshot(
            cap_usd=self._cap,
            reserved_usd=reserved,
            settled_usd=settled,
            available_usd=self._cap - reserved - settled,
        )

    def reserve(self, step_id: str, amount_usd: AmountInput) -> Decimal:
        """Place a hold of ``amount_usd`` for ``step_id`` and return it.

        Raises :class:`InvalidTransitionError` if the step already has a hold
        or was already settled, and :class:`BudgetExceededError` if the amount
        is larger than the available balance.
        """
        step = _step_id(step_id)
        amount = to_cents(amount_usd, "amount_usd")
        if step in self._holds or step in self._settled:
            raise InvalidTransitionError(f"step {step!r} is already reserved")
        available = self.snapshot().available_usd
        if amount > available:
            raise BudgetExceededError(
                f"reservation {amount} for step {step!r} exceeds available {available}"
            )
        self._holds[step] = amount
        self._record("reserve", step, amount)
        return amount

    def settle(self, step_id: str, actual_usd: AmountInput) -> Decimal:
        """Record the actual charge for a reserved step.

        The unused part of the hold is released back to the budget.  Returns
        the released remainder.  Raises :class:`InvalidTransitionError` if the
        step has no open hold, and :class:`BudgetExceededError` if the actual
        charge is larger than the hold.
        """
        step = self._open_hold(step_id, "settle")
        actual = to_cents(actual_usd, "actual_usd")
        hold = self._holds[step]
        if actual > hold:
            raise BudgetExceededError(
                f"actual {actual} for step {step!r} exceeds its hold {hold}"
            )
        del self._holds[step]
        self._settled[step] = actual
        self._record("settle", step, actual)
        remainder = hold - actual
        if remainder > ZERO:
            self._released += remainder
            self._record("release", step, remainder)
        return remainder

    def release(self, step_id: str) -> Decimal:
        """Cancel the open hold of ``step_id`` and return the released amount."""
        step = self._open_hold(step_id, "release")
        hold = self._holds.pop(step)
        self._released += hold
        self._record("release", step, hold)
        return hold

    def reconcile(self) -> ReconciliationReport:
        """Replay the audit log and compare it with the current balances."""
        open_holds: dict[str, Decimal] = {}
        settled: dict[str, Decimal] = {}
        released = ZERO
        for entry in self._log:
            if entry.action == "reserve":
                open_holds[entry.step_id] = entry.amount_usd
            elif entry.action == "settle":
                open_holds.pop(entry.step_id, None)
                settled[entry.step_id] = entry.amount_usd
            elif entry.action == "release":
                open_holds.pop(entry.step_id, None)
                released += entry.amount_usd
        replayed_reserved = sum(open_holds.values(), ZERO)
        replayed_settled = sum(settled.values(), ZERO)
        replayed = BalanceSnapshot(
            cap_usd=self._cap,
            reserved_usd=replayed_reserved,
            settled_usd=replayed_settled,
            available_usd=self._cap - replayed_reserved - replayed_settled,
        )
        current = self.snapshot()
        matches = replayed == current and released == self._released
        return ReconciliationReport(
            matches=matches,
            replayed=replayed,
            current=current,
            released_usd=released,
        )

    def _open_hold(self, step_id: str, action: str) -> str:
        step = _step_id(step_id)
        if step not in self._holds:
            if step in self._settled:
                raise InvalidTransitionError(
                    f"cannot {action} step {step!r}: it is already settled"
                )
            raise InvalidTransitionError(
                f"cannot {action} step {step!r}: it has no reservation"
            )
        return step

    def _record(self, action: str, step: str, amount: Decimal) -> None:
        self._log.append(
            AuditEntry(
                sequence=len(self._log) + 1,
                action=action,
                step_id=step,
                amount_usd=amount,
            )
        )
