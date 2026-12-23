"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`CostLedger` holds one workflow budget cap.  Each step first places a
reservation hold and is later settled with its actual charge; any unused part of
the hold is released back to the available balance.  An actual charge above the
hold is accepted only when the excess fits in the available balance, so reserved
plus settled never exceeds the cap.

Amounts must be :class:`~decimal.Decimal` and are kept in whole cents.
Reservations and charges are rounded half up; the cap is rounded down so that
rounding never raises the budget.  A refused operation leaves balances and the
audit log unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_HALF_UP, Context, Decimal, InvalidOperation

CENT = Decimal("0.01")
ZERO = Decimal("0.00")

ACTION_RESERVE = "reserve"
ACTION_SETTLE = "settle"

# Private context so results do not depend on the caller's decimal settings.
_CONTEXT = Context(prec=100)


class LedgerError(ValueError):
    """Base class for refused ledger operations."""


class NegativeAmountError(LedgerError):
    """An amount was below zero."""


class BudgetExceededError(LedgerError):
    """An operation would commit more than the workflow cap."""


class DuplicateReservationError(LedgerError):
    """A step that already has a reservation (open or settled) was reserved."""


class UnreservedStepError(LedgerError):
    """A step without an open reservation was settled."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances in cents at one point in time.

    ``reserved`` is the total of open holds, ``settled`` the total of actual
    charges and ``available`` equals ``cap - reserved - settled``.
    """

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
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

    ``sequence`` starts at 1.  ``amount`` is the hold placed or the actual charge
    settled, ``released`` is the unused part of a hold returned by a settlement
    (zero for reservations) and ``balance`` is the state after the operation.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable form with a fixed key order."""
        return {
            "sequence": self.sequence,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "released": str(self.released),
            "balance": self.balance.as_dict(),
        }


class CostLedger:
    """Reservation and settlement ledger for a single workflow."""

    def __init__(self, workflow_cap_usd: Decimal) -> None:
        """Open a ledger with a budget of ``workflow_cap_usd``.

        Raises ``TypeError`` if the cap is not a ``Decimal``,
        ``NegativeAmountError`` if it is negative and ``ValueError`` if it is
        not finite or too large to hold in cents.
        """
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd, ROUND_DOWN)
        self._reserved = ZERO
        self._settled = ZERO
        self._released = ZERO
        self._holds: dict[str, Decimal] = {}
        self._settled_steps: set[str] = set()
        self._log: list[AuditEntry] = []

    @property
    def released(self) -> Decimal:
        """Total of unused hold amounts released by settlements."""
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

        Raises ``TypeError`` or ``ValueError`` for an invalid argument,
        ``NegativeAmountError`` for a negative amount,
        ``DuplicateReservationError`` if the step was reserved before and
        ``BudgetExceededError`` if the hold exceeds the available balance.
        """
        _require_step_id(step_id)
        amount = _to_cents("amount_usd", amount_usd, ROUND_HALF_UP)
        if step_id in self._holds or step_id in self._settled_steps:
            raise DuplicateReservationError(f"step {step_id!r} is already reserved")
        available = self.snapshot().available
        if amount > available:
            raise BudgetExceededError(
                f"reserving {amount} for step {step_id!r} exceeds available {available}"
            )
        self._holds[step_id] = amount
        self._reserved = _CONTEXT.add(self._reserved, amount)
        return self._record(ACTION_RESERVE, step_id, amount, ZERO)

    def settle(self, step_id: str, actual_usd: Decimal) -> AuditEntry:
        """Close the hold for ``step_id`` with the actual charge ``actual_usd``.

        Raises ``TypeError`` or ``ValueError`` for an invalid argument,
        ``NegativeAmountError`` for a negative amount, ``UnreservedStepError``
        if the step has no open hold and ``BudgetExceededError`` if the charge
        exceeds the hold plus the available balance.
        """
        _require_step_id(step_id)
        actual = _to_cents("actual_usd", actual_usd, ROUND_HALF_UP)
        if step_id not in self._holds:
            raise UnreservedStepError(f"step {step_id!r} has no open reservation")
        hold = self._holds[step_id]
        limit = _CONTEXT.add(hold, self.snapshot().available)
        if actual > limit:
            raise BudgetExceededError(
                f"settling {actual} for step {step_id!r} exceeds hold plus available {limit}"
            )
        released = max(_CONTEXT.subtract(hold, actual), ZERO)
        del self._holds[step_id]
        self._settled_steps.add(step_id)
        self._reserved = _CONTEXT.subtract(self._reserved, hold)
        self._settled = _CONTEXT.add(self._settled, actual)
        self._released = _CONTEXT.add(self._released, released)
        return self._record(ACTION_SETTLE, step_id, actual, released)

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
        raise ValueError("step_id must be non-empty")


def _to_cents(name: str, value: object, rounding: str) -> Decimal:
    if not isinstance(value, Decimal):
        raise TypeError(f"{name} must be a Decimal")
    if not value.is_finite():
        raise ValueError(f"{name} must be finite")
    if value < 0:
        raise NegativeAmountError(f"{name} must be non-negative")
    try:
        cents = value.quantize(CENT, rounding=rounding, context=_CONTEXT)
    except InvalidOperation as exc:
        raise ValueError(f"{name} is too large") from exc
    # copy_abs turns a negative zero into "0.00".
    return cents.copy_abs()
