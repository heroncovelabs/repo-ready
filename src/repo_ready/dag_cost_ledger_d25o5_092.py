"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Lifecycle
---------
Each step moves through ``reserve`` then ``settle``, once each::

    reserve(step_id, amount)   places a hold against the workflow cap
    settle(step_id, actual)    replaces the hold with the actual charge

On settlement the unused part of the hold (``hold - actual``) is released back
to the available balance.  An actual charge above the hold is accepted only if
the excess fits in the available balance, so ``reserved + settled`` never
exceeds the cap.  A refused operation leaves balances and audit log unchanged.

Amounts
-------
Amounts are ``Decimal``, ``int`` or numeric ``str`` values; floats are rejected.
Charges and holds are rounded half-up to cents.  The cap is rounded down to
cents, so commitments never exceed the cap as given.  Only the Python standard
library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_HALF_UP, Context, Decimal, InvalidOperation, localcontext

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "DuplicateReservationError",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")
# Private context so the caller's decimal precision cannot make sums inexact.
_CONTEXT = Context(prec=100)


class LedgerError(ValueError):
    """Base class for operations the ledger refuses."""


class OverBudgetError(LedgerError):
    """The operation would commit more than the workflow cap."""


class DuplicateReservationError(LedgerError):
    """The step has already been reserved."""


class InvalidTransitionError(LedgerError):
    """The step is not in a state that allows the operation."""


def _to_cents(name: str, value: object, rounding: str = ROUND_HALF_UP) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    with localcontext(_CONTEXT):
        try:
            number = Decimal(value)
        except InvalidOperation:
            raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
        if not number.is_finite():
            raise ValueError(f"{name} must be finite")
        if number < 0:
            raise ValueError(f"{name} must not be negative")
        try:
            # copy_abs turns a negative zero into a plain zero.
            return number.copy_abs().quantize(_CENTS, rounding=rounding)
        except InvalidOperation:
            raise ValueError(f"{name} is too large to hold in cents") from None


def _check_step_id(step_id: object) -> None:
    if not isinstance(step_id, str):
        raise TypeError(f"step_id must be a str, got {type(step_id).__name__}")
    if not step_id:
        raise ValueError("step_id must not be empty")


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances at one point in time.

    ``reserved`` is the total of unsettled holds and ``available`` is
    ``cap - reserved - settled``.
    """

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-friendly dict with amounts as two-decimal strings."""
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger operation.

    ``amount`` is the hold for ``"reserve"`` and the actual charge for
    ``"settle"``.  ``released`` is the unused hold returned by a settlement.
    ``balance`` is the snapshot taken after the operation.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot

    def to_dict(self) -> dict:
        """Return a JSON-friendly dict with amounts as two-decimal strings."""
        return {
            "sequence": self.sequence,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "released": str(self.released),
            "balance": self.balance.to_dict(),
        }


class WorkflowCostLedger:
    """Track holds, settled charges and released remainders under a cap."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd, ROUND_DOWN)
        self._holds: dict[str, Decimal] = {}
        self._charges: dict[str, Decimal] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._log: list[AuditEntry] = []

    @property
    def released_usd(self) -> Decimal:
        """Total unused hold amounts released by settlements."""
        return self._released

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        with localcontext(_CONTEXT):
            available = self._cap - self._reserved - self._settled
        return BalanceSnapshot(self._cap, self._reserved, self._settled, available)

    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Return the successful operations in the order they happened."""
        return tuple(self._log)

    def reserve(self, step_id: str, amount_usd: Decimal | int | str) -> AuditEntry:
        """Place a hold of ``amount_usd`` for ``step_id``.

        Raises ``DuplicateReservationError`` if the step was ever reserved
        (settled or not) and ``OverBudgetError`` if the hold exceeds the
        available balance.
        """
        _check_step_id(step_id)
        amount = _to_cents("amount_usd", amount_usd)
        if step_id in self._holds or step_id in self._charges:
            raise DuplicateReservationError(f"step {step_id!r} is already reserved")
        available = self.snapshot().available
        if amount > available:
            raise OverBudgetError(
                f"cannot reserve {amount} for step {step_id!r}: only {available} available"
            )
        self._holds[step_id] = amount
        with localcontext(_CONTEXT):
            self._reserved += amount
        return self._record("reserve", step_id, amount, _ZERO)

    def settle(self, step_id: str, actual_usd: Decimal | int | str) -> AuditEntry:
        """Settle the hold of ``step_id`` with the charge ``actual_usd``.

        Raises ``InvalidTransitionError`` if the step was never reserved or is
        already settled, and ``OverBudgetError`` if the charge exceeds the hold
        by more than the available balance.
        """
        _check_step_id(step_id)
        actual = _to_cents("actual_usd", actual_usd)
        if step_id in self._charges:
            raise InvalidTransitionError(f"step {step_id!r} is already settled")
        if step_id not in self._holds:
            raise InvalidTransitionError(f"step {step_id!r} has no reservation to settle")
        hold = self._holds[step_id]
        available = self.snapshot().available
        with localcontext(_CONTEXT):
            limit = hold + available
        if actual > limit:
            raise OverBudgetError(
                f"cannot settle {actual} for step {step_id!r}: at most {limit} allowed"
            )
        del self._holds[step_id]
        self._charges[step_id] = actual
        with localcontext(_CONTEXT):
            released = max(hold - actual, _ZERO)
            self._reserved -= hold
            self._settled += actual
            self._released += released
        return self._record("settle", step_id, actual, released)

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> AuditEntry:
        entry = AuditEntry(
            len(self._log) + 1, action, step_id, amount, released, self.snapshot()
        )
        self._log.append(entry)
        return entry
