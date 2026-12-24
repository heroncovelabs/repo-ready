"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` holds a reservation for each step before it runs
and reconciles the hold against the actual charge when the step settles::

    reserved  = sum of holds that have not been settled
    settled   = sum of actual charges
    available = cap - reserved - settled

Settling a step removes its whole hold, records the actual charge and releases
any unused remainder back to ``available``.  A charge larger than its hold is
accepted only if the excess fits in ``available``, so ``reserved + settled``
never exceeds the cap.  A refused operation leaves the ledger unchanged and
adds no audit entry.

Amounts are ``Decimal``, ``int`` or numeric ``str`` values; floats are
rejected.  Charges and holds are rounded half-up to cents.  The cap is rounded
down to cents so that rounding can never raise the budget.  Only the Python
standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_HALF_UP, Context, Decimal, InvalidOperation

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
# A private context keeps results independent of the caller's decimal settings.
_CONTEXT = Context(prec=100)


class LedgerError(ValueError):
    """Base class for refused ledger operations."""


class OverBudgetError(LedgerError):
    """The operation would commit more than the workflow cap."""


class DuplicateReservationError(LedgerError):
    """The step has already been reserved."""


class UnreservedStepError(LedgerError):
    """The step has no open reservation to settle."""


def _to_cents(name: str, value: object, rounding: str = ROUND_HALF_UP) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"{name} must be finite")
    if number < 0:
        raise ValueError(f"{name} must not be negative")
    try:
        cents = number.quantize(_CENTS, rounding=rounding, context=_CONTEXT)
    except InvalidOperation:
        raise ValueError(f"{name} is too large") from None
    # Drops the sign of a negative zero.
    return cents.copy_abs()


def _check_step_id(step_id: object) -> None:
    if not isinstance(step_id, str):
        raise TypeError(f"step_id must be a str, got {type(step_id).__name__}")
    if not step_id:
        raise ValueError("step_id must not be empty")


@dataclass(frozen=True)
class BalanceSnapshot:
    """Ledger balances at one point in time, in USD."""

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

    ``amount`` is the hold for a ``"reserve"`` entry and the actual charge for
    a ``"settle"`` entry.  ``released`` is the unused part of the hold returned
    by a settlement.  ``balance`` is the snapshot taken after the operation.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable form of the entry."""
        return {
            "sequence": self.sequence,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "released": str(self.released),
            "balance": self.balance.to_dict(),
        }


class WorkflowCostLedger:
    """Track one workflow's budget across step reservations and settlements."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd, ROUND_DOWN)
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._holds: dict[str, Decimal] = {}
        self._seen: set[str] = set()
        self._log: list[AuditEntry] = []

    @property
    def released_usd(self) -> Decimal:
        """Total unused hold amounts released by settlements."""
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Entries for successful operations, oldest first."""
        return tuple(self._log)

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        committed = _CONTEXT.add(self._reserved, self._settled)
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=_CONTEXT.subtract(self._cap, committed),
        )

    def reserve(self, step_id: str, amount_usd: Decimal | int | str) -> AuditEntry:
        """Hold ``amount_usd`` for a step.

        Raises ``DuplicateReservationError`` if the step was ever reserved
        (settled or not) and ``OverBudgetError`` if the hold exceeds the
        available balance.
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
        self._seen.add(step_id)
        self._holds[step_id] = amount
        self._reserved = _CONTEXT.add(self._reserved, amount)
        return self._record("reserve", step_id, amount, _ZERO)

    def settle(self, step_id: str, actual_usd: Decimal | int | str) -> AuditEntry:
        """Charge a reserved step and release any unused part of its hold.

        Raises ``UnreservedStepError`` if the step has no open reservation and
        ``OverBudgetError`` if the charge exceeds the hold by more than the
        available balance.
        """
        _check_step_id(step_id)
        actual = _to_cents("actual_usd", actual_usd)
        if step_id not in self._holds:
            raise UnreservedStepError(f"step {step_id!r} has no open reservation")
        hold = self._holds[step_id]
        limit = _CONTEXT.add(hold, self.snapshot().available)
        if actual > limit:
            raise OverBudgetError(
                f"cannot settle {actual} for step {step_id!r}: only {limit} covered"
            )
        released = max(_CONTEXT.subtract(hold, actual), _ZERO)
        del self._holds[step_id]
        self._reserved = _CONTEXT.subtract(self._reserved, hold)
        self._settled = _CONTEXT.add(self._settled, actual)
        self._released = _CONTEXT.add(self._released, released)
        return self._record("settle", step_id, actual, released)

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> AuditEntry:
        entry = AuditEntry(
            sequence=len(self._log) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            released=released,
            balance=self.snapshot(),
        )
        self._log.append(entry)
        return entry
