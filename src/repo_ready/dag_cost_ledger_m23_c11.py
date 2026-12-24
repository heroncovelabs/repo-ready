"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`CostLedger` enforces one workflow budget cap.  Each step first places a
reservation hold, then settles it once with the actual charge::

    available = cap - reserved - settled

Settlement removes the whole hold, adds the actual charge to ``settled`` and
releases any unused remainder.  A charge above its hold is accepted only when
the excess fits in ``available``, so ``reserved + settled`` never exceeds the
cap.

Amounts are ``Decimal``, ``int`` or numeric ``str`` values; floats are rejected.
Step charges and holds are rounded half-up to cents, while the cap is rounded
down so that rounding never raises the budget.  A refused operation raises and
leaves both the balances and the audit log unchanged.  Only the Python standard
library is used.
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
    "CostLedger",
    "DuplicateReservationError",
    "LedgerError",
    "OverBudgetError",
    "UnreservedStepError",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")
# Unlimited precision keeps sums and differences exact for any amount size and
# independent of the caller's decimal context.
_EXACT = Context(prec=MAX_PREC)


class LedgerError(ValueError):
    """Base class for refused ledger operations."""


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
        number = Decimal(value)
    except InvalidOperation:
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"{name} must be finite")
    if number < 0:
        raise ValueError(f"{name} must not be negative")
    with localcontext(_EXACT):
        # copy_abs turns a negative zero into zero.
        return number.copy_abs().quantize(_CENTS, rounding=rounding)


def _check_step_id(step_id: object) -> None:
    if not isinstance(step_id, str):
        raise TypeError(f"step_id must be a str, got {type(step_id).__name__}")
    if not step_id:
        raise ValueError("step_id must not be empty")


@dataclass(frozen=True)
class BalanceSnapshot:
    """Workflow balances at one point in time, all in cents."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def to_dict(self) -> dict[str, str]:
        """Return the balances as fixed-point strings in a stable key order."""
        return {
            "cap": format(self.cap, "f"),
            "reserved": format(self.reserved, "f"),
            "settled": format(self.settled, "f"),
            "available": format(self.available, "f"),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger operation.

    ``action`` is ``"reserve"`` or ``"settle"``.  ``amount`` is the hold placed
    or the actual charge, ``released`` is the unused part of the hold returned
    by a settlement, and ``balances`` are those after the operation.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balances: BalanceSnapshot

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable form of the entry."""
        return {
            "sequence": self.sequence,
            "action": self.action,
            "step_id": self.step_id,
            "amount": format(self.amount, "f"),
            "released": format(self.released, "f"),
            "balances": self.balances.to_dict(),
        }


class CostLedger:
    """Reservation holds and settlements against one workflow cap.

    Raises ``TypeError`` for floats or other unsupported types and ``ValueError``
    for negative, non-finite or unparsable amounts and empty step ids.
    """

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd, ROUND_DOWN)
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._holds: dict[str, Decimal] = {}
        self._step_ids: set[str] = set()
        self._log: list[AuditEntry] = []

    @property
    def released(self) -> Decimal:
        """Total unused hold remainders released by settlements."""
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Successful operations, oldest first."""
        return tuple(self._log)

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        with localcontext(_EXACT):
            available = self._cap - self._reserved - self._settled
        return BalanceSnapshot(self._cap, self._reserved, self._settled, available)

    def reserve(self, step_id: str, amount_usd: Decimal | int | str) -> AuditEntry:
        """Place a hold for ``step_id``.

        Raises :class:`DuplicateReservationError` if the step was ever reserved
        and :class:`OverBudgetError` if the hold exceeds the available budget.
        """
        _check_step_id(step_id)
        amount = _to_cents("amount_usd", amount_usd)
        if step_id in self._step_ids:
            raise DuplicateReservationError(f"step {step_id!r} is already reserved")
        available = self.snapshot().available
        if amount > available:
            raise OverBudgetError(
                f"cannot reserve {amount:f} for step {step_id!r}: only {available:f} available"
            )
        with localcontext(_EXACT):
            self._reserved += amount
        self._holds[step_id] = amount
        self._step_ids.add(step_id)
        return self._record("reserve", step_id, amount, _ZERO)

    def settle(self, step_id: str, actual_usd: Decimal | int | str) -> AuditEntry:
        """Reconcile the open hold of ``step_id`` with its actual charge.

        Raises :class:`UnreservedStepError` if the step has no open hold and
        :class:`OverBudgetError` if a charge above the hold does not fit in the
        available budget; the hold then stays open.
        """
        _check_step_id(step_id)
        actual = _to_cents("actual_usd", actual_usd)
        if step_id not in self._holds:
            raise UnreservedStepError(f"step {step_id!r} has no open reservation")
        hold = self._holds[step_id]
        available = self.snapshot().available
        with localcontext(_EXACT):
            if actual - hold > available:
                raise OverBudgetError(
                    f"cannot settle {actual:f} for step {step_id!r}: "
                    f"hold {hold:f} plus available {available:f} is not enough"
                )
            released = hold - actual if hold > actual else _ZERO
            self._reserved -= hold
            self._settled += actual
            self._released += released
        del self._holds[step_id]
        return self._record("settle", step_id, actual, released)

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> AuditEntry:
        entry = AuditEntry(
            len(self._log) + 1, action, step_id, amount, released, self.snapshot()
        )
        self._log.append(entry)
        return entry
