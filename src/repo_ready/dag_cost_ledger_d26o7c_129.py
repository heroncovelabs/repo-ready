"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` enforces one budget cap across the steps of a
workflow.  Each step first places a reservation hold and is later settled for
its actual charge; any unused part of the hold is released back to the budget.

Every amount must be a finite, non-negative :class:`~decimal.Decimal` and is
held in whole cents.  Step amounts are rounded half-up; the cap is rounded down
so that rounding can never raise it.  A settlement may exceed its hold only
when the excess fits in the available budget.

Refused operations raise and leave both the balances and the audit log
unchanged.  The ledger reads no clock and uses no randomness, so the same calls
always produce the same snapshots and log entries.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_HALF_UP, Context, Decimal, InvalidOperation

CENT = Decimal("0.01")
_ZERO = Decimal("0.00")

#: Private context so results never depend on the caller's decimal settings.
_CONTEXT = Context(prec=100)


class LedgerError(ValueError):
    """Base class for refused ledger amounts and operations."""


class NegativeAmountError(LedgerError):
    """An amount is below zero."""


class OverBudgetError(LedgerError):
    """An operation would commit more than the workflow cap."""


class DuplicateReservationError(LedgerError):
    """A step was reserved more than once."""


class UnreservedStepError(LedgerError):
    """A step without an open reservation hold was settled."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances at one point in time.

    ``available`` is always ``cap - reserved - settled``.
    """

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

    ``sequence`` counts from 1.  ``action`` is ``"reserve"`` or ``"settle"``,
    ``amount`` is the hold or the actual charge, ``released`` is the unused
    remainder returned by a settlement, and ``balance`` is the snapshot taken
    after the operation.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot


class WorkflowCostLedger:
    """Track holds, charges and released remainders under a workflow cap."""

    def __init__(self, workflow_cap_usd: Decimal) -> None:
        """Create a ledger capped at ``workflow_cap_usd``.

        Raises ``TypeError`` if the cap is not a ``Decimal``,
        ``NegativeAmountError`` if it is negative and ``LedgerError`` if it is
        not finite or too large to hold in cents.
        """
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd, ROUND_DOWN)
        self._holds: dict[str, Decimal] = {}
        self._charges: dict[str, Decimal] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._log: list[AuditEntry] = []

    @property
    def released(self) -> Decimal:
        """Total unused hold amounts released by settlements."""
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Successful operations in the order they happened."""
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

    def reserve(self, step_id: str, amount: Decimal) -> AuditEntry:
        """Place a hold of ``amount`` for ``step_id``.

        A step can be reserved only once, even after it has been settled.
        Raises ``DuplicateReservationError``, ``OverBudgetError``, or the
        amount and step id errors described for the ledger.
        """
        _require_step_id(step_id)
        hold = _to_cents("amount", amount, ROUND_HALF_UP)
        if step_id in self._holds or step_id in self._charges:
            raise DuplicateReservationError(f"step {step_id!r} is already reserved")
        available = self.snapshot().available
        if hold > available:
            raise OverBudgetError(
                f"cannot reserve {hold} for step {step_id!r}: only {available} available"
            )
        self._holds[step_id] = hold
        self._reserved = _CONTEXT.add(self._reserved, hold)
        return self._record("reserve", step_id, hold, _ZERO)

    def settle(self, step_id: str, actual: Decimal) -> AuditEntry:
        """Charge ``actual`` against the open hold of ``step_id``.

        The hold is closed and any unused remainder is released.  Raises
        ``UnreservedStepError`` if the step has no open hold (never reserved or
        already settled), ``OverBudgetError`` if the excess over the hold does
        not fit in the available budget (the hold then stays open), or the
        amount and step id errors described for the ledger.
        """
        _require_step_id(step_id)
        charge = _to_cents("actual", actual, ROUND_HALF_UP)
        if step_id not in self._holds:
            raise UnreservedStepError(f"step {step_id!r} has no open reservation")
        hold = self._holds[step_id]
        limit = _CONTEXT.add(hold, self.snapshot().available)
        if charge > limit:
            raise OverBudgetError(
                f"cannot settle {charge} for step {step_id!r}: only {limit} available"
            )
        remainder = max(_CONTEXT.subtract(hold, charge), _ZERO)
        del self._holds[step_id]
        self._charges[step_id] = charge
        self._reserved = _CONTEXT.subtract(self._reserved, hold)
        self._settled = _CONTEXT.add(self._settled, charge)
        self._released = _CONTEXT.add(self._released, remainder)
        return self._record("settle", step_id, charge, remainder)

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
        raise LedgerError("step_id must not be empty")


def _to_cents(name: str, value: object, rounding: str) -> Decimal:
    if not isinstance(value, Decimal):
        raise TypeError(f"{name} must be a Decimal")
    if not value.is_finite():
        raise LedgerError(f"{name} must be finite")
    if value < 0:
        raise NegativeAmountError(f"{name} must not be negative")
    try:
        cents = value.quantize(CENT, rounding=rounding, context=_CONTEXT)
    except InvalidOperation:
        raise LedgerError(f"{name} is too large") from None
    # copy_abs turns a negative zero into a plain zero.
    return cents.copy_abs()
