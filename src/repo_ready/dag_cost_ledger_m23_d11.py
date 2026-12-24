"""Exact-``Decimal`` cost ledger for multi-step (DAG) workflows.

:class:`DagCostLedger` enforces one workflow-wide cap.  Each step first places a
reservation hold and is later settled once with its actual charge; settlement
releases the whole hold, records the charge and returns any unused remainder to
the available balance.

Amounts may be given as ``Decimal``, ``int`` or decimal ``str``; ``float`` and
``bool`` are refused.  Holds and charges are rounded to whole cents with
``ROUND_HALF_UP``.  The cap is rounded down so that rounding can never raise it.
A charge larger than its hold is accepted only if the excess fits in the
available balance, so ``reserved + settled`` never exceeds the cap.

A refused operation leaves both the balances and the audit log unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_HALF_UP, Context, Decimal, InvalidOperation

CENT = Decimal("0.01")
#: Amounts must be below this bound so that all arithmetic stays exact.
MAX_AMOUNT = Decimal("1E+30")

_ZERO = Decimal("0.00")
# A private context keeps results independent of the caller's decimal settings.
_CONTEXT = Context(prec=50)


class LedgerError(ValueError):
    """Base class for refused ledger operations."""


class OverBudgetError(LedgerError):
    """The operation would commit more than the workflow cap."""


class DuplicateReservationError(LedgerError):
    """The step already has a reservation, open or settled."""


class UnreservedStepError(LedgerError):
    """The step has no open reservation to settle."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances in whole cents; ``available = cap - reserved - settled``."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One successful operation.

    ``sequence`` starts at 1.  ``action`` is ``"reserve"`` or ``"settle"``.
    ``amount`` is the hold placed or the actual charge.  ``released`` is the
    unused part of the hold returned by a settlement (otherwise ``0.00``).
    ``balance`` is the snapshot taken after the operation.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot


class DagCostLedger:
    """Reservation and settlement ledger for one workflow.

    Invalid amount or step id types raise ``TypeError``; negative, non-finite,
    unparsable or oversized amounts and empty step ids raise ``ValueError``.
    """

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd, ROUND_DOWN)
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._holds: dict[str, Decimal] = {}
        self._settled_charges: dict[str, Decimal] = {}
        self._entries: list[AuditEntry] = []

    def reserve(self, step_id: str, amount_usd: Decimal | int | str) -> AuditEntry:
        """Place a hold for ``step_id``.

        Raises :class:`DuplicateReservationError` if the step was ever reserved
        and :class:`OverBudgetError` if the hold exceeds the available balance.
        """
        _require_step_id(step_id)
        amount = _to_cents("amount_usd", amount_usd, ROUND_HALF_UP)
        if step_id in self._holds or step_id in self._settled_charges:
            raise DuplicateReservationError(f"step {step_id!r} is already reserved")
        available = self.snapshot().available
        if amount > available:
            raise OverBudgetError(
                f"cannot reserve {amount} for step {step_id!r}: only {available} available"
            )
        self._holds[step_id] = amount
        self._reserved = _CONTEXT.add(self._reserved, amount)
        return self._record("reserve", step_id, amount, _ZERO)

    def settle(self, step_id: str, actual_usd: Decimal | int | str) -> AuditEntry:
        """Reconcile the open hold of ``step_id`` with its actual charge.

        Raises :class:`UnreservedStepError` if there is no open hold and
        :class:`OverBudgetError` if the charge exceeds the hold plus the
        available balance; the hold then stays open.
        """
        _require_step_id(step_id)
        actual = _to_cents("actual_usd", actual_usd, ROUND_HALF_UP)
        if step_id not in self._holds:
            raise UnreservedStepError(f"step {step_id!r} has no open reservation")
        hold = self._holds[step_id]
        limit = _CONTEXT.add(hold, self.snapshot().available)
        if actual > limit:
            raise OverBudgetError(
                f"cannot settle {actual} for step {step_id!r}: at most {limit} is covered"
            )
        released = max(_CONTEXT.subtract(hold, actual), _ZERO)
        del self._holds[step_id]
        self._settled_charges[step_id] = actual
        self._reserved = _CONTEXT.subtract(self._reserved, hold)
        self._settled = _CONTEXT.add(self._settled, actual)
        self._released = _CONTEXT.add(self._released, released)
        return self._record("settle", step_id, actual, released)

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        committed = _CONTEXT.add(self._reserved, self._settled)
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=_CONTEXT.subtract(self._cap, committed),
        )

    @property
    def released(self) -> Decimal:
        """Total unused hold remainders released by settlements."""
        return self._released

    @property
    def holds(self) -> dict[str, Decimal]:
        """Copy of the open holds, in reservation order."""
        return dict(self._holds)

    @property
    def settled_charges(self) -> dict[str, Decimal]:
        """Copy of the actual charges, in settlement order."""
        return dict(self._settled_charges)

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """All successful operations, oldest first."""
        return tuple(self._entries)

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> AuditEntry:
        entry = AuditEntry(
            sequence=len(self._entries) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            released=released,
            balance=self.snapshot(),
        )
        self._entries.append(entry)
        return entry


def _require_step_id(step_id: object) -> None:
    if not isinstance(step_id, str):
        raise TypeError("step_id must be a str")
    if not step_id:
        raise ValueError("step_id must not be empty")


def _to_cents(name: str, value: object, rounding: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str")
    try:
        amount = Decimal(value)
    except InvalidOperation:
        raise ValueError(f"{name} is not a valid decimal number") from None
    if not amount.is_finite():
        raise ValueError(f"{name} must be finite")
    if amount < 0:
        raise ValueError(f"{name} must be non-negative")
    if amount >= MAX_AMOUNT:
        raise ValueError(f"{name} must be less than {MAX_AMOUNT}")
    # copy_abs turns an accepted negative zero into plain zero.
    return amount.copy_abs().quantize(CENT, rounding=rounding, context=_CONTEXT)
