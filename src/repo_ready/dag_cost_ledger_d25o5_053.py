"""Cost ledger for a multi-step workflow with reservation holds.

Each step first *reserves* a hold against the workflow cap and later *settles*
it with the actual charge::

    available = cap - reserved - settled
    released  = max(hold - actual, 0)

``reserved`` is the total of outstanding (unsettled) holds.  An actual charge
may exceed its hold only if the excess fits in ``available``, so committed
money never passes the cap.  A step can be reserved once and settled once.

Amounts are ``Decimal``, ``int`` or numeric ``str`` values (floats are
rejected) and are rounded half-up to cents on entry.  All arithmetic uses
:class:`decimal.Decimal` in a private context, so results are exact and do not
depend on the caller's decimal context.  A refused operation leaves the ledger
and its audit log unchanged.  Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import (
    MAX_EMAX,
    MAX_PREC,
    MIN_EMIN,
    ROUND_HALF_UP,
    Context,
    Decimal,
    InvalidOperation,
    localcontext,
)

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "DuplicateReservationError",
    "LedgerError",
    "OverBudgetError",
    "UnreservedStepError",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")
_EXACT = Context(prec=MAX_PREC, Emax=MAX_EMAX, Emin=MIN_EMIN)


class LedgerError(ValueError):
    """Base class for refused ledger operations."""


class OverBudgetError(LedgerError):
    """The operation would commit more than the workflow cap."""


class DuplicateReservationError(LedgerError):
    """The step has already been reserved (whether or not it has settled)."""


class UnreservedStepError(LedgerError):
    """The step has no outstanding reservation to settle."""


def _to_cents(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    with localcontext(_EXACT):
        try:
            number = Decimal(value)
        except InvalidOperation:
            raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
        if not number.is_finite():
            raise ValueError(f"{name} must be finite")
        if number < 0:
            raise ValueError(f"{name} must not be negative")
        # copy_abs turns a negative zero into a plain zero.
        return number.quantize(_CENTS, rounding=ROUND_HALF_UP).copy_abs()


def _check_step_id(step_id: object) -> None:
    if not isinstance(step_id, str):
        raise TypeError(f"step_id must be a str, got {type(step_id).__name__}")
    if not step_id:
        raise ValueError("step_id must not be empty")


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances of the workflow at one point in time, in cents precision."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def to_dict(self) -> dict[str, str]:
        """Return the balances as two-decimal strings in a fixed key order."""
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
    ``"settle"``.  ``released`` is the unused part of the hold returned on
    settlement (zero for reservations).  ``balance`` is the state afterwards.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready mapping with a fixed key order."""
        return {
            "sequence": self.sequence,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "released": str(self.released),
            "balance": self.balance.to_dict(),
        }


class WorkflowCostLedger:
    """Track holds, settled charges and released remainders under one cap.

    Raises ``TypeError`` for an amount of an unsupported type and
    ``ValueError`` for a negative, non-finite or unparsable amount.
    """

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._seen: set[str] = set()
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._log: list[AuditEntry] = []

    @property
    def released(self) -> Decimal:
        """Total unused hold amounts returned by settlements so far."""
        return self._released

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        with localcontext(_EXACT):
            available = self._cap - self._reserved - self._settled
        return BalanceSnapshot(self._cap, self._reserved, self._settled, available)

    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Return all successful operations in the order they happened."""
        return tuple(self._log)

    def reserve(self, step_id: str, amount_usd: Decimal | int | str) -> AuditEntry:
        """Place a hold for ``step_id``.

        Raises ``DuplicateReservationError`` if the step was reserved before and
        ``OverBudgetError`` if the hold exceeds the available balance.
        """
        _check_step_id(step_id)
        amount = _to_cents("amount_usd", amount_usd)
        if step_id in self._seen:
            raise DuplicateReservationError(f"step {step_id!r} is already reserved")
        available = self.snapshot().available
        if amount > available:
            raise OverBudgetError(
                f"cannot reserve {amount} for step {step_id!r}: only {available} available"
            )
        with localcontext(_EXACT):
            self._reserved += amount
        self._holds[step_id] = amount
        self._seen.add(step_id)
        return self._record("reserve", step_id, amount, _ZERO)

    def settle(self, step_id: str, actual_usd: Decimal | int | str) -> AuditEntry:
        """Replace the hold for ``step_id`` with its actual charge.

        Raises ``UnreservedStepError`` if there is no outstanding hold and
        ``OverBudgetError`` if a charge above the hold does not fit under the cap.
        """
        _check_step_id(step_id)
        actual = _to_cents("actual_usd", actual_usd)
        if step_id not in self._holds:
            raise UnreservedStepError(f"step {step_id!r} has no outstanding reservation")
        hold = self._holds[step_id]
        available = self.snapshot().available
        with localcontext(_EXACT):
            if actual - hold > available:
                raise OverBudgetError(
                    f"cannot settle {actual} for step {step_id!r}: "
                    f"hold {hold} plus available {available} is not enough"
                )
            released = max(hold - actual, _ZERO)
            self._reserved -= hold
            self._settled += actual
            self._released += released
        del self._holds[step_id]
        return self._record("settle", step_id, actual, released)

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> AuditEntry:
        entry = AuditEntry(len(self._log) + 1, action, step_id, amount, released, self.snapshot())
        self._log.append(entry)
        return entry
