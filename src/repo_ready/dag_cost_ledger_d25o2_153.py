"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`CostLedger` has a fixed budget cap.  Each step first places a
reservation hold and is later settled once with its actual charge::

    available = cap - reserved - settled

``reserved`` is the sum of holds not yet settled and ``settled`` is the sum of
actual charges.  Settling removes the step's hold, books the actual charge and
releases any unused remainder back to ``available``.  An actual charge above
the hold is booked only if the excess fits in ``available``, so
``reserved + settled`` never exceeds the cap.

All arithmetic uses :class:`decimal.Decimal`; floats are rejected.  Reserved
and actual amounts are rounded half-up to cents on entry.  The cap is rounded
down, so it is never raised above the value supplied.  A failed operation
changes neither the balances nor the audit log.  Only the Python standard
library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from decimal import MAX_PREC, ROUND_DOWN, ROUND_HALF_UP,Decimal, InvalidOperation, localcontext

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "CostLedger",
    "DuplicateReservationError",
    "LedgerError",
    "OverBudgetError",
    "UnreservedStepError",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Base class for refused ledger operations."""


class OverBudgetError(LedgerError):
    """The operation would commit more than the workflow cap."""


class DuplicateReservationError(LedgerError):
    """The step has already been reserved (whether or not it is settled)."""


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
    with localcontext() as context:
        context.prec = MAX_PREC
        try:
            # copy_abs turns a "-0" input into a plain zero.
            return number.copy_abs().quantize(_CENTS, rounding=rounding)
        except InvalidOperation:
            raise ValueError(f"{name} is too large") from None


def _check_step_id(step_id: object) -> None:
    if not isinstance(step_id, str):
        raise TypeError(f"step_id must be a str, got {type(step_id).__name__}")


def _as_dict(record: object) -> dict:
    result = {}
    for item in fields(record):
        value = getattr(record, item.name)
        result[item.name] = str(value) if isinstance(value, Decimal) else value
    return result


@dataclass(frozen=True)
class BalanceSnapshot:
    """Ledger balances at one point in time, in USD."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def to_dict(self) -> dict:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        return _as_dict(self)


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger operation and the balances right after it.

    ``amount`` is the hold placed (``"reserve"``) or the actual charge
    (``"settle"``).  ``released`` is the unused part of the hold returned by a
    settlement, and zero otherwise.  ``sequence`` starts at 1.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def to_dict(self) -> dict:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        return _as_dict(self)


class CostLedger:
    """Budget ledger with per-step reservation holds and settlement.

    Amounts accept ``Decimal``, ``int`` or numeric ``str`` values.  They raise
    ``TypeError`` for floats or other types and ``ValueError`` for negative,
    non-finite or unparsable values.
    """

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd, ROUND_DOWN)
        self._holds: dict[str, Decimal] = {}
        self._reserved_steps: set[str] = set()
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._log: list[AuditEntry] = []

    @property
    def released(self) -> Decimal:
        """Total unused hold remainders released by settlements."""
        return self._released

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        with localcontext() as context:
            context.prec = MAX_PREC
            available = self._cap - self._reserved - self._settled
        return BalanceSnapshot(self._cap, self._reserved, self._settled, available)

    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Return the successful operations in the order they happened."""
        return tuple(self._log)

    def reserve(self, step_id: str, amount_usd: Decimal | int | str) -> AuditEntry:
        """Place a hold for ``step_id``.

        Raises :class:`DuplicateReservationError` if the step was ever reserved
        and :class:`OverBudgetError` if the hold exceeds the available balance.
        """
        _check_step_id(step_id)
        amount = _to_cents("amount_usd", amount_usd)
        if step_id in self._reserved_steps:
            raise DuplicateReservationError(f"step {step_id!r} is already reserved")
        available = self.snapshot().available
        if amount > available:
            raise OverBudgetError(
                f"cannot reserve {amount} for step {step_id!r}: only {available} available"
            )
        with localcontext() as context:
            context.prec = MAX_PREC
            self._reserved += amount
        self._holds[step_id] = amount
        self._reserved_steps.add(step_id)
        return self._record("reserve", step_id, amount, _ZERO)

    def settle(self, step_id: str, actual_usd: Decimal | int | str) -> AuditEntry:
        """Book the actual charge for a reserved step and close its hold.

        Raises :class:`UnreservedStepError` if the step has no open hold and
        :class:`OverBudgetError` if the charge exceeds the hold plus the
        available balance; the hold then stays open.
        """
        _check_step_id(step_id)
        actual = _to_cents("actual_usd", actual_usd)
        if step_id not in self._holds:
            raise UnreservedStepError(f"step {step_id!r} has no open reservation")
        hold = self._holds[step_id]
        with localcontext() as context:
            context.prec = MAX_PREC
            limit = hold + self.snapshot().available
            if actual > limit:
                raise OverBudgetError(
                    f"cannot settle {actual} for step {step_id!r}: only {limit} available"
                )
            released = max(hold - actual, _ZERO)
            self._reserved -= hold
            self._settled += actual
            self._released += released
        del self._holds[step_id]
        return self._record("settle", step_id, actual, released)

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> AuditEntry:
        balances = self.snapshot()
        entry = AuditEntry(
            sequence=len(self._log) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            released=released,
            cap=balances.cap,
            reserved=balances.reserved,
            settled=balances.settled,
            available=balances.available,
        )
        self._log.append(entry)
        return entry
