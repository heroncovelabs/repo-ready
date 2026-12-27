"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A step first reserves a hold against the workflow cap, then settles with its
actual charge.  Settling releases the whole hold; whatever the charge did not
use becomes available again::

    available = workflow_cap_usd - reserved - settled

An actual charge may exceed its hold only if the excess fits in the available
balance, so ``reserved + settled`` never passes the cap.

Amounts accept ``Decimal``, ``int`` or numeric ``str`` values; floats are
rejected.  Holds and charges are rounded half-up to cents on entry, and the
rounded value is what gets checked against the balance.  The cap is rounded
down to cents, so it never exceeds the supplied value.  A refused operation changes
neither the balances nor the audit log.  Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import (
    MAX_EMAX,
    MAX_PREC,
    MIN_EMIN,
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
    "UnreservedStepError",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")
# Unbounded precision so the caller's decimal context can never round a balance.
_EXACT = Context(prec=MAX_PREC, Emax=MAX_EMAX, Emin=MIN_EMIN, rounding=ROUND_HALF_UP)


class LedgerError(ValueError):
    """Base class for refused ledger transitions."""


class OverBudgetError(LedgerError):
    """The operation would commit more than the workflow cap."""


class DuplicateReservationError(LedgerError):
    """The step already has a reservation, open or settled."""


class UnreservedStepError(LedgerError):
    """The step has no open reservation to settle."""


def _to_cents(name: str, value: object, rounding: str = ROUND_HALF_UP) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        with localcontext(_EXACT):
            number = Decimal(value)
            if not number.is_finite():
                raise ValueError(f"{name} must be finite")
            if number < 0:
                raise ValueError(f"{name} must not be negative")
            # copy_abs turns an accepted negative zero into plain zero.
            return number.copy_abs().quantize(_CENTS, rounding=rounding)
    except InvalidOperation:
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from None


def _check_step_id(step_id: object) -> None:
    if not isinstance(step_id, str):
        raise TypeError(f"step_id must be a str, got {type(step_id).__name__}")
    if not step_id:
        raise ValueError("step_id must not be empty")


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances at one point in time, all in cents."""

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
    """One successful transition.

    ``amount`` is the hold for ``"reserve"`` and the actual charge for
    ``"settle"``.  ``released`` is the unused part of the hold (zero for a
    reservation or an overrun).  ``balance`` is the state after the transition.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable form with a fixed key order."""
        return {
            "sequence": self.sequence,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "released": str(self.released),
            "balance": self.balance.to_dict(),
        }


class WorkflowCostLedger:
    """Track holds, settled charges and released remainders under one cap."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd, ROUND_DOWN)
        self._holds: dict[str, Decimal] = {}
        self._charges: dict[str, Decimal] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._log: list[AuditEntry] = []

    @property
    def released(self) -> Decimal:
        """Total unused hold amounts returned by settlements."""
        return self._released

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        with localcontext(_EXACT):
            available = self._cap - self._reserved - self._settled
        return BalanceSnapshot(self._cap, self._reserved, self._settled, available)

    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Return the successful transitions, oldest first."""
        return tuple(self._log)

    def reserve(self, step_id: str, amount_usd: Decimal | int | str) -> AuditEntry:
        """Place a hold for ``step_id``.

        Raises ``DuplicateReservationError`` if the step was ever reserved and
        ``OverBudgetError`` if the hold exceeds the available balance.
        """
        _check_step_id(step_id)
        amount = _to_cents("amount_usd", amount_usd)
        if step_id in self._holds or step_id in self._charges:
            raise DuplicateReservationError(f"step {step_id!r} is already reserved")
        available = self.snapshot().available
        if amount > available:
            raise OverBudgetError(
                f"reserving {amount} for step {step_id!r} exceeds available {available}"
            )
        self._holds[step_id] = amount
        with localcontext(_EXACT):
            self._reserved += amount
        return self._record("reserve", step_id, amount, _ZERO)

    def settle(self, step_id: str, actual_usd: Decimal | int | str) -> AuditEntry:
        """Charge the actual cost of a reserved step and release its hold.

        Raises ``UnreservedStepError`` if the step has no open reservation and
        ``OverBudgetError`` if an overrun exceeds the available balance; in the
        latter case the hold stays open.
        """
        _check_step_id(step_id)
        actual = _to_cents("actual_usd", actual_usd)
        if step_id not in self._holds:
            reason = "is already settled" if step_id in self._charges else "was never reserved"
            raise UnreservedStepError(f"step {step_id!r} {reason}")
        hold = self._holds[step_id]
        available = self.snapshot().available
        with localcontext(_EXACT):
            if actual - hold > available:
                raise OverBudgetError(
                    f"settling {actual} for step {step_id!r} exceeds its hold {hold} "
                    f"plus available {available}"
                )
            released = max(hold - actual, _ZERO)
            self._reserved -= hold
            self._settled += actual
            self._released += released
        del self._holds[step_id]
        self._charges[step_id] = actual
        return self._record("settle", step_id, actual, released)

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> AuditEntry:
        entry = AuditEntry(
            len(self._log) + 1, action, step_id, amount, released, self.snapshot()
        )
        self._log.append(entry)
        return entry
