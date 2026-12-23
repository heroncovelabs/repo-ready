"""Exact-``Decimal`` cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` enforces one budget cap across the steps of a
workflow.  Each step first places a reservation hold and is later reconciled by
settling its actual charge, which releases any unused part of the hold.

Every amount must be a finite, non-negative :class:`~decimal.Decimal`.  The
workflow cap is rounded down to whole cents, so it never exceeds the value
supplied.  Reservation and settlement amounts are rounded to whole cents with
``ROUND_HALF_UP`` before they are checked against the budget or recorded.
Arithmetic uses a private context, so results do not depend
on the caller's decimal context.

A settlement may exceed its reservation only if the excess fits in the
available balance.  A step id can be reserved once and settled once.  A refused
operation changes neither the balances nor the audit log.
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
)

CENT = Decimal("0.01")
_ZERO = Decimal("0.00")
_CONTEXT = Context(prec=MAX_PREC, Emax=MAX_EMAX, Emin=MIN_EMIN, rounding=ROUND_HALF_UP)


class LedgerError(ValueError):
    """Base class for refused ledger operations."""


class NegativeAmountError(LedgerError):
    """An amount was below zero."""


class OverBudgetError(LedgerError):
    """An operation would commit more than the workflow cap."""


class DuplicateReservationError(LedgerError):
    """A reservation was requested for a step id that was already reserved."""


class UnreservedStepError(LedgerError):
    """A settlement was requested for a step without an open reservation."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances at one point in time, all in whole cents.

    ``reserved`` is the total of open holds, ``settled`` the total of actual
    charges, and ``available`` equals ``cap - reserved - settled``.
    """

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger operation.

    ``sequence`` starts at 1 and ``action`` is ``"reserve"`` or ``"settle"``.
    ``amount`` is the hold placed or the actual charge, ``released`` is the
    unused hold returned to the budget (zero for reservations), and
    ``balance`` is the snapshot taken after the operation.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot


class WorkflowCostLedger:
    """Track reservation holds and settled charges against a workflow cap."""

    def __init__(self, workflow_cap_usd: Decimal) -> None:
        """Create an empty ledger.

        Raises ``TypeError`` if the cap is not a ``Decimal``,
        ``NegativeAmountError`` if it is negative and ``ValueError`` if it is
        not finite.
        """
        # Rounding the cap down keeps commitments within the value supplied.
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd, ROUND_DOWN)
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._holds: dict[str, Decimal] = {}
        self._seen: set[str] = set()
        self._log: list[AuditEntry] = []

    @property
    def released_usd(self) -> Decimal:
        """Return the total of unused holds released by settlements."""
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Return the successful operations in the order they happened."""
        return tuple(self._log)

    def holds(self) -> tuple[tuple[str, Decimal], ...]:
        """Return open ``(step_id, amount)`` holds sorted by step id."""
        return tuple(sorted(self._holds.items()))

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        committed = _CONTEXT.add(self._reserved, self._settled)
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=_CONTEXT.subtract(self._cap, committed),
        )

    def reserve(self, step_id: str, amount_usd: Decimal) -> AuditEntry:
        """Place a hold of ``amount_usd`` for ``step_id``.

        Raises ``TypeError`` for a wrongly typed argument, ``ValueError`` for an
        empty step id or non-finite amount, ``NegativeAmountError``,
        ``DuplicateReservationError`` or ``OverBudgetError``.
        """
        _require_step_id(step_id)
        amount = _to_cents("amount_usd", amount_usd)
        if step_id in self._seen:
            raise DuplicateReservationError(f"step {step_id!r} was already reserved")
        available = self.snapshot().available
        if amount > available:
            raise OverBudgetError(
                f"reserving {amount} for step {step_id!r} exceeds available {available}"
            )
        self._seen.add(step_id)
        self._holds[step_id] = amount
        self._reserved = _CONTEXT.add(self._reserved, amount)
        return self._record("reserve", step_id, amount, _ZERO)

    def settle(self, step_id: str, actual_usd: Decimal) -> AuditEntry:
        """Replace the hold for ``step_id`` with its actual charge.

        Raises ``TypeError`` for a wrongly typed argument, ``ValueError`` for an
        empty step id or non-finite amount, ``NegativeAmountError``,
        ``UnreservedStepError`` or ``OverBudgetError``.  The hold stays open
        when the settlement is refused.
        """
        _require_step_id(step_id)
        actual = _to_cents("actual_usd", actual_usd)
        if step_id not in self._holds:
            raise UnreservedStepError(f"step {step_id!r} has no open reservation")
        held = self._holds[step_id]
        limit = _CONTEXT.add(self.snapshot().available, held)
        if actual > limit:
            raise OverBudgetError(f"settling {actual} for step {step_id!r} exceeds limit {limit}")
        released = _CONTEXT.subtract(held, actual) if held > actual else _ZERO
        del self._holds[step_id]
        self._reserved = _CONTEXT.subtract(self._reserved, held)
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


def _require_step_id(step_id: object) -> None:
    if not isinstance(step_id, str):
        raise TypeError("step_id must be a str")
    if not step_id:
        raise ValueError("step_id must not be empty")


def _to_cents(name: str, value: object, rounding: str = ROUND_HALF_UP) -> Decimal:
    if not isinstance(value, Decimal):
        raise TypeError(f"{name} must be a Decimal")
    if not value.is_finite():
        raise ValueError(f"{name} must be finite")
    if value < 0:
        raise NegativeAmountError(f"{name} must be non-negative")
    # copy_abs turns a negative zero into a plain zero.
    return value.copy_abs().quantize(CENT, rounding=rounding, context=_CONTEXT)
