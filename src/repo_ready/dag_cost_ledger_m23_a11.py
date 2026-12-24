"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`CostLedger` is opened with a workflow budget cap.  Each step first
places a reservation hold and later settles its actual charge, which releases
any unused remainder of the hold::

    available = cap - reserved - settled

``reserved`` covers only holds that are still open.  A step may be reserved
once and settled once.  A charge above its hold is accepted only when the
excess fits in the available balance, so ``reserved + settled`` never exceeds
the cap.  A refused operation leaves balances and the audit log unchanged.

Amounts are ``Decimal``, ``int`` or numeric ``str`` values; floats are
rejected.  Reservations and charges are rounded half-up to cents.  The cap is
rounded down to cents so that rounding can never raise the budget.  Only the
Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_HALF_UP, Context, Decimal, InvalidOperation, localcontext

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "CostLedger",
    "DuplicateReservationError",
    "LedgerError",
    "NegativeAmountError",
    "StepRecord",
    "UnreservedStepError",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")
_PRECISION = 1000


class LedgerError(ValueError):
    """Base class for refused ledger operations."""


class NegativeAmountError(LedgerError):
    """An amount or the workflow cap is negative."""


class BudgetExceededError(LedgerError):
    """A reservation or charge would commit more than the workflow cap."""


class DuplicateReservationError(LedgerError):
    """The step has already been reserved, whether or not it has settled."""


class UnreservedStepError(LedgerError):
    """The step has no open reservation to settle."""


def _to_cents(name: str, value: object, rounding: str = ROUND_HALF_UP) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    with localcontext(Context(prec=_PRECISION)):
        try:
            number = Decimal(value)
        except InvalidOperation:
            raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
        if not number.is_finite():
            raise ValueError(f"{name} must be finite")
        if number < 0:
            raise NegativeAmountError(f"{name} must not be negative")
        try:
            # copy_abs turns a negative zero into a plain zero.
            return number.copy_abs().quantize(_CENTS, rounding=rounding)
        except InvalidOperation:
            raise ValueError(f"{name} is too large") from None


def _check_step_id(step_id: object) -> None:
    if not isinstance(step_id, str):
        raise TypeError(f"step_id must be a str, got {type(step_id).__name__}")
    if not step_id:
        raise ValueError("step_id must not be empty")


@dataclass(frozen=True)
class BalanceSnapshot:
    """Workflow balances at one point in time, all in USD cents precision."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def to_dict(self) -> dict[str, str]:
        """Return the balances as two-decimal strings in a fixed key order."""
        return {
            "cap": f"{self.cap:f}",
            "reserved": f"{self.reserved:f}",
            "settled": f"{self.settled:f}",
            "available": f"{self.available:f}",
        }


@dataclass(frozen=True)
class StepRecord:
    """State of one step.

    ``reserved`` is the amount originally held.  ``settled`` is ``None`` while
    the hold is open.  ``released`` is the unused part of the hold.
    """

    step_id: str
    reserved: Decimal
    settled: Decimal | None = None
    released: Decimal = _ZERO


@dataclass(frozen=True)
class AuditEntry:
    """One successful operation.

    ``sequence`` starts at 1.  ``action`` is ``"reserve"`` or ``"settle"``.
    ``amount`` is the hold or the actual charge, ``released`` the remainder
    freed by a settlement, and ``balance`` the snapshot after the operation.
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
            "amount": f"{self.amount:f}",
            "released": f"{self.released:f}",
            "balance": self.balance.to_dict(),
        }


class CostLedger:
    """Reservation and settlement ledger bounded by ``workflow_cap_usd``."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd, ROUND_DOWN)
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._steps: dict[str, StepRecord] = {}
        self._log: list[AuditEntry] = []

    @property
    def released(self) -> Decimal:
        """Total of all hold remainders released by settlements."""
        return self._released

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        with localcontext(Context(prec=_PRECISION)):
            available = self._cap - self._reserved - self._settled
        return BalanceSnapshot(self._cap, self._reserved, self._settled, available)

    def steps(self) -> tuple[StepRecord, ...]:
        """Return the step records in reservation order."""
        return tuple(self._steps.values())

    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Return the audit entries in the order the operations happened."""
        return tuple(self._log)

    def reserve(self, step_id: str, amount: Decimal | int | str) -> AuditEntry:
        """Place a hold for ``step_id``.

        Raises ``DuplicateReservationError`` if the step was reserved before,
        ``NegativeAmountError`` for a negative amount and
        ``BudgetExceededError`` if the hold exceeds the available balance.
        """
        _check_step_id(step_id)
        hold = _to_cents("amount", amount)
        if step_id in self._steps:
            raise DuplicateReservationError(f"step {step_id!r} is already reserved")
        available = self.snapshot().available
        if hold > available:
            raise BudgetExceededError(
                f"cannot reserve {hold:f} for step {step_id!r}: only {available:f} available"
            )
        with localcontext(Context(prec=_PRECISION)):
            self._reserved += hold
        self._steps[step_id] = StepRecord(step_id, hold)
        return self._record("reserve", step_id, hold, _ZERO)

    def settle(self, step_id: str, actual: Decimal | int | str) -> AuditEntry:
        """Charge the actual cost of ``step_id`` and close its hold.

        Raises ``UnreservedStepError`` if the step has no open hold,
        ``NegativeAmountError`` for a negative charge and
        ``BudgetExceededError`` if the charge above the hold exceeds the
        available balance.  The hold stays open after a refusal.
        """
        _check_step_id(step_id)
        charge = _to_cents("actual", actual)
        record = self._steps.get(step_id)
        if record is None or record.settled is not None:
            raise UnreservedStepError(f"step {step_id!r} has no open reservation")
        available = self.snapshot().available
        with localcontext(Context(prec=_PRECISION)):
            limit = record.reserved + available
            if charge > limit:
                raise BudgetExceededError(
                    f"cannot settle {charge:f} for step {step_id!r}: at most {limit:f} allowed"
                )
            released = max(record.reserved - charge, _ZERO)
            self._reserved -= record.reserved
            self._settled += charge
            self._released += released
        self._steps[step_id] = StepRecord(step_id, record.reserved, charge, released)
        return self._record("settle", step_id, charge, released)

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> AuditEntry:
        entry = AuditEntry(
            len(self._log) + 1, action, step_id, amount, released, self.snapshot()
        )
        self._log.append(entry)
        return entry
