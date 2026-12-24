"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` holds one budget cap (``workflow_cap_usd``).
Each step goes through two transitions, at most once each::

    reserve(step_id, amount)  ->  settle(step_id, actual)

``reserve`` places a hold against the cap.  ``settle`` replaces the hold with
the actual charge and releases any unused remainder.  A charge larger than its
hold is accepted only if the extra fits in the available budget, so that::

    reserved + settled <= cap
    available = cap - reserved - settled

Here ``reserved`` counts outstanding (unsettled) holds only.

Amounts are ``Decimal``, ``int`` or numeric ``str`` values; floats are
rejected.  Holds and charges are rounded half-up to whole cents on entry.  The
cap is rounded down, so it never exceeds what the caller set.  All budget
checks use the rounded values.  A refused operation leaves the balances
and the audit log unchanged.  Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import (
    MAX_PREC,
    ROUND_DOWN,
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
    "ReservationStateError",
    "UnknownReservationError",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")
# Unlimited precision keeps sums exact and ignores the caller's decimal context.
_EXACT = Context(prec=MAX_PREC)


class LedgerError(ValueError):
    """Base class for refused ledger operations."""


class OverBudgetError(LedgerError):
    """The operation would commit more than the workflow cap."""


class DuplicateReservationError(LedgerError):
    """The step already has a reservation, outstanding or settled."""


class UnknownReservationError(LedgerError):
    """The step being settled was never reserved."""


class ReservationStateError(LedgerError):
    """The step being settled has already been settled."""


def _to_cents(name: str, value: object, rounding: str = ROUND_HALF_UP) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    with localcontext(_EXACT):
        try:
            number = Decimal(value)
            if not number.is_finite():
                raise ValueError(f"{name} must be finite")
            if number < 0:
                raise ValueError(f"{name} must not be negative")
            cents = number.quantize(_CENTS, rounding=rounding)
        except InvalidOperation:
            raise ValueError(f"{name} is not a valid decimal amount: {value!r}") from None
    # Normalizes "-0" so that it never renders as "-0.00".
    return cents if cents else _ZERO


def _check_step_id(step_id: object) -> None:
    if not isinstance(step_id, str):
        raise TypeError(f"step_id must be a str, got {type(step_id).__name__}")
    if not step_id:
        raise ValueError("step_id must not be empty")


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances at one point in time, each in whole cents."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        """Return the balances as strings, in a fixed key order."""
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful transition.

    ``sequence`` starts at 1.  ``action`` is ``"reserve"`` or ``"settle"``.
    ``amount`` is the hold placed or the actual charge.  ``released`` is the
    unused part of the hold returned to the budget.  ``balance`` is the state
    after the transition.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot

    def as_dict(self) -> dict[str, object]:
        """Return the entry as plain values, in a fixed key order."""
        return {
            "sequence": self.sequence,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "released": str(self.released),
            "balance": self.balance.as_dict(),
        }


class WorkflowCostLedger:
    """Reservation holds and settlements against one workflow budget cap."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        """Create an empty ledger.

        A sub-cent cap is rounded down to whole cents.  Raises ``TypeError`` for floats or other types and ``ValueError`` for a
        negative, non-finite or unparsable cap.
        """
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd, ROUND_DOWN)
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._holds: dict[str, Decimal] = {}
        self._charges: dict[str, Decimal] = {}
        self._log: list[AuditEntry] = []

    @property
    def released(self) -> Decimal:
        """Total of the unused hold remainders released by settlements."""
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Successful transitions, oldest first."""
        return tuple(self._log)

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        with localcontext(_EXACT):
            available = self._cap - self._reserved - self._settled
        return BalanceSnapshot(self._cap, self._reserved, self._settled, available)

    def reserve(self, step_id: str, amount: Decimal | int | str) -> AuditEntry:
        """Hold ``amount`` for ``step_id``.

        Raises ``DuplicateReservationError`` if the step was already reserved
        and ``OverBudgetError`` if the hold exceeds the available budget.
        Invalid arguments raise ``TypeError`` or ``ValueError``.
        """
        _check_step_id(step_id)
        hold = _to_cents("amount", amount)
        if step_id in self._holds or step_id in self._charges:
            raise DuplicateReservationError(f"step {step_id!r} is already reserved")
        available = self.snapshot().available
        if hold > available:
            raise OverBudgetError(
                f"cannot reserve {hold} for step {step_id!r}: only {available} available"
            )
        with localcontext(_EXACT):
            self._reserved += hold
        self._holds[step_id] = hold
        return self._record("reserve", step_id, hold, _ZERO)

    def settle(self, step_id: str, actual: Decimal | int | str) -> AuditEntry:
        """Charge ``actual`` for ``step_id`` and release the rest of its hold.

        Raises ``UnknownReservationError`` if the step was never reserved,
        ``ReservationStateError`` if it was already settled and
        ``OverBudgetError`` if a charge above the hold does not fit in the
        available budget (the hold then stays in place).  Invalid arguments
        raise ``TypeError`` or ``ValueError``.
        """
        _check_step_id(step_id)
        charge = _to_cents("actual", actual)
        if step_id in self._charges:
            raise ReservationStateError(f"step {step_id!r} is already settled")
        if step_id not in self._holds:
            raise UnknownReservationError(f"step {step_id!r} was never reserved")
        hold = self._holds[step_id]
        available = self.snapshot().available
        with localcontext(_EXACT):
            limit = hold + available
            if charge > limit:
                raise OverBudgetError(
                    f"cannot settle {charge} for step {step_id!r}: at most {limit} fits the cap"
                )
            released = hold - charge if hold > charge else _ZERO
            self._reserved -= hold
            self._settled += charge
            self._released += released
        del self._holds[step_id]
        self._charges[step_id] = charge
        return self._record("settle", step_id, charge, released)

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> AuditEntry:
        entry = AuditEntry(
            len(self._log) + 1, action, step_id, amount, released, self.snapshot()
        )
        self._log.append(entry)
        return entry
