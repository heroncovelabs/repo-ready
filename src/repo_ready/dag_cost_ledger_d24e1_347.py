"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` enforces one budget cap across the steps of a
workflow.  Each step first places a reservation hold and is later settled with
its actual charge::

    reserve(step, amount)  requires  amount <= available
    settle(step, actual)   removes the hold, records the charge and releases
                           max(hold - actual, 0) back to the budget
    available              = cap - reserved - settled

A charge may exceed its hold only if the excess fits in ``available``, so
``reserved + settled`` never passes the cap.  A step can be reserved once and
settled once.  A refused operation leaves balances and audit log unchanged.

Amounts are ``Decimal``, ``int`` or numeric ``str`` values; floats are
rejected.  Each amount is rounded half-up to cents on entry, and all further
arithmetic is exact and independent of the caller's decimal context.  Only the
Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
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
    "BudgetExceededError",
    "DuplicateReservationError",
    "LedgerError",
    "UnreservedStepError",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")
_EXACT = Context(prec=MAX_PREC, Emax=MAX_EMAX, Emin=MIN_EMIN)


class LedgerError(ValueError):
    """Base class for refused ledger operations."""


class BudgetExceededError(LedgerError):
    """The operation would commit more than the workflow cap."""


class DuplicateReservationError(LedgerError):
    """The step already has a reservation, open or settled."""


class UnreservedStepError(LedgerError):
    """The step has no open reservation to settle."""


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
        # copy_abs turns a "-0" input into plain zero.
        return number.copy_abs().quantize(_CENTS, rounding=ROUND_HALF_UP)


def _check_step_id(step_id: object) -> None:
    if not isinstance(step_id, str):
        raise TypeError(f"step_id must be a str, got {type(step_id).__name__}")
    if not step_id:
        raise ValueError("step_id must not be empty")


def _as_strings(record: object) -> dict:
    result = {}
    for item in fields(record):
        value = getattr(record, item.name)
        result[item.name] = str(value) if isinstance(value, Decimal) else value
    return result


@dataclass(frozen=True)
class BalanceSnapshot:
    """Workflow balances at one point in time, in USD."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def to_dict(self) -> dict:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        return _as_strings(self)


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger operation and the balances that followed it.

    ``action`` is ``"reserve"`` or ``"settle"``; ``amount`` is the hold or the
    actual charge; ``released`` is the unused part of the hold.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def to_dict(self) -> dict:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        return _as_strings(self)


class WorkflowCostLedger:
    """Reservation holds and settlements against one workflow budget cap."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        """Open a ledger.

        Raises ``TypeError`` for unsupported types and ``ValueError`` for a
        negative, non-finite or non-numeric cap.
        """
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._charges: dict[str, Decimal] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._log: list[AuditEntry] = []

    @property
    def released_usd(self) -> Decimal:
        """Total unused hold amounts returned to the budget by settlements."""
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Successful operations in the order they happened."""
        return tuple(self._log)

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        with localcontext(_EXACT):
            available = self._cap - self._reserved - self._settled
        return BalanceSnapshot(self._cap, self._reserved, self._settled, available)

    def reserve(self, step_id: str, amount_usd: Decimal | int | str) -> AuditEntry:
        """Place a hold for ``step_id``.

        Raises :class:`DuplicateReservationError` if the step was reserved
        before and :class:`BudgetExceededError` if the hold exceeds the
        available budget.
        """
        _check_step_id(step_id)
        amount = _to_cents("amount_usd", amount_usd)
        if step_id in self._holds or step_id in self._charges:
            raise DuplicateReservationError(f"step {step_id!r} is already reserved")
        available = self.snapshot().available
        if amount > available:
            raise BudgetExceededError(
                f"cannot reserve {amount} for step {step_id!r}: only {available} available"
            )
        with localcontext(_EXACT):
            self._reserved += amount
        self._holds[step_id] = amount
        return self._record("reserve", step_id, amount, _ZERO)

    def settle(self, step_id: str, actual_usd: Decimal | int | str) -> AuditEntry:
        """Replace the hold on ``step_id`` with its actual charge.

        Raises :class:`UnreservedStepError` if the step has no open hold and
        :class:`BudgetExceededError` if the charge exceeds the hold by more
        than the available budget.
        """
        _check_step_id(step_id)
        actual = _to_cents("actual_usd", actual_usd)
        if step_id not in self._holds:
            raise UnreservedStepError(f"step {step_id!r} has no open reservation")
        hold = self._holds[step_id]
        available = self.snapshot().available
        with localcontext(_EXACT):
            limit = hold + available
            if actual > limit:
                raise BudgetExceededError(
                    f"cannot settle {actual} for step {step_id!r}: at most {limit} allowed"
                )
            released = max(hold - actual, _ZERO)
            self._reserved -= hold
            self._settled += actual
            self._released += released
        del self._holds[step_id]
        self._charges[step_id] = actual
        return self._record("settle", step_id, actual, released)

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal
    ) -> AuditEntry:
        balances = self.snapshot()
        entry = AuditEntry(
            sequence=len(self._log) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            released=released,
            reserved=balances.reserved,
            settled=balances.settled,
            available=balances.available,
        )
        self._log.append(entry)
        return entry
