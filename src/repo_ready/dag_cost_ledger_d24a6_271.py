"""Exact-Decimal cost ledger for multi-step workflows.

:class:`WorkflowCostLedger` holds budget for a step with ``reserve`` and later
reconciles that hold against the actual charge with ``settle``.  Any unused part
of the hold is released back to the available balance.  A charge above the hold
is accepted only when the available balance covers the excess, so reserved plus
settled money never exceeds the workflow cap.

All amounts must be ``Decimal`` instances and are kept in whole cents: holds and
charges round half up, while the cap rounds down so that rounding can never
raise it.  A refused operation raises and leaves the ledger unchanged.  The
caller's decimal context is never consulted.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_HALF_UP, Context, Decimal, InvalidOperation

CENT = Decimal("0.01")
ZERO = Decimal("0.00")

_CONTEXT = Context(prec=1000)


class LedgerError(ValueError):
    """Base class for refused ledger operations."""


class NegativeAmountError(LedgerError):
    """An amount was below zero."""


class BudgetExceededError(LedgerError):
    """An operation would commit more than the workflow cap."""


class DuplicateReservationError(LedgerError):
    """A step was reserved more than once."""


class UnreservedStepError(LedgerError):
    """A step without an open reservation was settled."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances in whole cents; ``available`` is ``cap - reserved - settled``."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One successful operation and the balances that resulted from it.

    ``sequence`` starts at 1, ``action`` is ``"reserve"`` or ``"settle"``,
    ``amount`` is the hold or the actual charge, and ``released`` is the unused
    part of the hold returned by this operation.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balances: BalanceSnapshot


class WorkflowCostLedger:
    """Track holds, charges and released remainders against a workflow cap."""

    def __init__(self, workflow_cap_usd: Decimal) -> None:
        """Open a ledger.

        Raises ``TypeError`` if the cap is not a ``Decimal``,
        ``NegativeAmountError`` if it is negative and ``ValueError`` if it is
        not finite or too large to express in cents.
        """
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd, ROUND_DOWN)
        self._reserved = ZERO
        self._settled = ZERO
        self._released = ZERO
        self._holds: dict[str, Decimal] = {}
        self._step_ids: set[str] = set()
        self._log: list[AuditEntry] = []

    @property
    def released(self) -> Decimal:
        """Total of the unused hold amounts released by settlements."""
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Successful operations in the order they were applied."""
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

    def reserve(self, step_id: str, amount_usd: Decimal) -> AuditEntry:
        """Place a hold of ``amount_usd`` for ``step_id``.

        A step can be reserved only once, even after it has been settled.
        Raises ``TypeError`` or ``ValueError`` for invalid arguments,
        ``DuplicateReservationError`` for a repeated step and
        ``BudgetExceededError`` if the hold exceeds the available balance.
        """
        _require_step_id(step_id)
        amount = _to_cents("amount_usd", amount_usd, ROUND_HALF_UP)
        if step_id in self._step_ids:
            raise DuplicateReservationError(f"step {step_id!r} was already reserved")
        available = self.snapshot().available
        if amount > available:
            raise BudgetExceededError(
                f"reserving {amount} for step {step_id!r} exceeds available {available}"
            )
        self._step_ids.add(step_id)
        self._holds[step_id] = amount
        self._reserved = _CONTEXT.add(self._reserved, amount)
        return self._record("reserve", step_id, amount, ZERO)

    def settle(self, step_id: str, actual_usd: Decimal) -> AuditEntry:
        """Reconcile the hold for ``step_id`` with its actual charge.

        Raises ``TypeError`` or ``ValueError`` for invalid arguments,
        ``UnreservedStepError`` if the step has no open hold (never reserved or
        already settled) and ``BudgetExceededError`` if a charge above the hold
        is not covered by the available balance.  The hold stays open when the
        charge is refused.
        """
        _require_step_id(step_id)
        actual = _to_cents("actual_usd", actual_usd, ROUND_HALF_UP)
        if step_id not in self._holds:
            raise UnreservedStepError(f"step {step_id!r} has no open reservation")
        hold = self._holds[step_id]
        limit = _CONTEXT.add(hold, self.snapshot().available)
        if actual > limit:
            raise BudgetExceededError(
                f"settling {actual} for step {step_id!r} exceeds the limit {limit}"
            )
        released = max(_CONTEXT.subtract(hold, actual), ZERO)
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
            balances=self.snapshot(),
        )
        self._log.append(entry)
        return entry


def _require_step_id(step_id: object) -> None:
    if not isinstance(step_id, str):
        raise TypeError("step_id must be a str")
    if not step_id:
        raise ValueError("step_id must not be empty")


def _to_cents(name: str, value: object, rounding: str) -> Decimal:
    if not isinstance(value, Decimal):
        raise TypeError(f"{name} must be a Decimal")
    if not value.is_finite():
        raise ValueError(f"{name} must be finite")
    if value < 0:
        raise NegativeAmountError(f"{name} must be non-negative")
    try:
        cents = value.quantize(CENT, rounding=rounding, context=_CONTEXT)
    except InvalidOperation:
        raise ValueError(f"{name} is too large to express in cents") from None
    # Adding zero turns a negative zero into a positive one.
    return _CONTEXT.add(cents, ZERO)
