"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`CostLedger` tracks one workflow budget:

- ``workflow_cap_usd``: the total budget the workflow may commit;
- per-step reservation holds, placed with :meth:`CostLedger.reserve`;
- actual settled charges, recorded with :meth:`CostLedger.settle`, which
  refunds the part of the hold that was not spent (the released remainder);
- :meth:`CostLedger.release` cancels an open hold in full.

All money is :class:`decimal.Decimal`, quantized to whole cents with
``ROUND_HALF_UP``.  Floats are rejected so that no binary rounding error can
enter the books.  Invalid operations raise a :class:`LedgerError` subclass
and leave the ledger unchanged.

Balances are reported as :class:`BalanceSnapshot`::

    available = cap - reserved - settled

Every successful transition appends an :class:`AuditEntry` with a sequence
number starting at 1, so the audit log is ordered and deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Union

__all__ = [
    "ACTIONS",
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "CostLedger",
    "DuplicateReservationError",
    "InvalidAmountError",
    "InvalidTransitionError",
    "LedgerError",
    "StepHold",
    "UnknownStepError",
    "to_cents",
]

CENT = Decimal("0.01")

RESERVED = "reserved"
SETTLED = "settled"
RELEASED = "released"

#: Audit actions in the order they may occur for a step.
ACTIONS = ("reserve", "settle", "release")

AmountInput = Union[Decimal, int, str]


class LedgerError(ValueError):
    """Base class for every ledger refusal."""


class InvalidAmountError(LedgerError):
    """An amount or identifier is malformed, empty, negative or non-finite."""


class DuplicateReservationError(LedgerError):
    """A step already has a reservation (open, settled or released)."""


class UnknownStepError(LedgerError):
    """The step has never been reserved."""


class InvalidTransitionError(LedgerError):
    """The step is in a state that does not allow the requested action."""


class BudgetExceededError(LedgerError):
    """The operation would commit more than the workflow cap allows."""


@dataclass(frozen=True)
class StepHold:
    """One step's reservation.

    ``hold_usd`` is the amount reserved.  Once settled, ``settled_usd`` is the
    actual charge and ``released_usd`` the refunded remainder of the hold.
    Once released, ``released_usd`` equals ``hold_usd``.
    """

    step_id: str
    hold_usd: Decimal
    state: str
    settled_usd: Decimal | None = None
    released_usd: Decimal | None = None


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances of a workflow at one point in time, all in whole cents."""

    cap_usd: Decimal
    reserved_usd: Decimal
    settled_usd: Decimal
    available_usd: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger transition.

    ``amount_usd`` is the hold for ``reserve``, the actual charge for
    ``settle`` and the released amount for ``release``.
    ``available_after_usd`` is the available balance after the transition.
    """

    seq: int
    action: str
    step_id: str
    amount_usd: Decimal
    available_after_usd: Decimal


def to_cents(value: object, field: str = "amount") -> Decimal:
    """Return ``value`` as a non-negative Decimal rounded half-up to cents.

    Accepts :class:`Decimal`, ``int`` and ``str`` (for example ``"12.345"``).
    Raises :class:`InvalidAmountError` for floats, booleans, empty or
    unparseable strings, non-finite values and negative values.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise InvalidAmountError(f"{field} must be a Decimal, int or str, got {value!r}")
    try:
        number = Decimal(value.strip()) if isinstance(value, str) else Decimal(value)
    except InvalidOperation:
        raise InvalidAmountError(f"{field} is not a decimal number: {value!r}") from None
    if not number.is_finite():
        raise InvalidAmountError(f"{field} must be finite, got {value!r}")
    if number < 0:
        raise InvalidAmountError(f"{field} must not be negative, got {value!r}")
    try:
        return number.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise InvalidAmountError(f"{field} is too large: {value!r}") from None


def _step_id(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvalidAmountError(f"step_id must be a non-empty string, got {value!r}")
    return value.strip()


class CostLedger:
    """Budget ledger for one multi-step workflow."""

    def __init__(self, workflow_cap_usd: AmountInput) -> None:
        self._cap = to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, StepHold] = {}
        self._audit: list[AuditEntry] = []

    @property
    def cap_usd(self) -> Decimal:
        return self._cap

    def snapshot(self) -> BalanceSnapshot:
        """Return the current cap, reserved, settled and available balances."""
        reserved = sum(
            (h.hold_usd for h in self._holds.values() if h.state == RESERVED),
            Decimal("0.00"),
        )
        settled = sum(
            (h.settled_usd for h in self._holds.values() if h.state == SETTLED),
            Decimal("0.00"),
        )
        return BalanceSnapshot(
            cap_usd=self._cap,
            reserved_usd=reserved,
            settled_usd=settled,
            available_usd=self._cap - reserved - settled,
        )

    def hold(self, step_id: str) -> StepHold:
        """Return the reservation of ``step_id``; raise if it was never reserved."""
        sid = _step_id(step_id)
        if sid not in self._holds:
            raise UnknownStepError(f"step {sid!r} has no reservation")
        return self._holds[sid]

    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Return every successful transition in the order it happened."""
        return tuple(self._audit)

    def reserve(self, step_id: str, amount_usd: AmountInput) -> StepHold:
        """Place a hold of ``amount_usd`` for ``step_id``.

        Raises :class:`DuplicateReservationError` if the step already has a
        reservation in any state, and :class:`BudgetExceededError` if the hold
        is larger than the available balance.
        """
        sid = _step_id(step_id)
        amount = to_cents(amount_usd, "amount_usd")
        if sid in self._holds:
            raise DuplicateReservationError(f"step {sid!r} is already reserved")
        available = self.snapshot().available_usd
        if amount > available:
            raise BudgetExceededError(
                f"reserving {amount} for {sid!r} exceeds available {available}"
            )
        hold = StepHold(step_id=sid, hold_usd=amount, state=RESERVED)
        self._holds[sid] = hold
        self._record("reserve", sid, amount)
        return hold

    def settle(self, step_id: str, actual_usd: AmountInput) -> StepHold:
        """Charge ``actual_usd`` against an open hold and refund the remainder.

        Raises :class:`UnknownStepError` if the step was never reserved,
        :class:`InvalidTransitionError` if it is not open (already settled or
        released), and :class:`BudgetExceededError` if the actual charge is
        larger than the hold.
        """
        sid = _step_id(step_id)
        hold = self.hold(sid)
        if hold.state != RESERVED:
            raise InvalidTransitionError(f"step {sid!r} is {hold.state}, cannot settle")
        actual = to_cents(actual_usd, "actual_usd")
        if actual > hold.hold_usd:
            raise BudgetExceededError(
                f"actual {actual} for {sid!r} exceeds its reservation {hold.hold_usd}"
            )
        settled = StepHold(
            step_id=sid,
            hold_usd=hold.hold_usd,
            state=SETTLED,
            settled_usd=actual,
            released_usd=hold.hold_usd - actual,
        )
        self._holds[sid] = settled
        self._record("settle", sid, actual)
        return settled

    def release(self, step_id: str) -> StepHold:
        """Cancel an open hold in full, returning it to the available balance.

        Raises :class:`UnknownStepError` or :class:`InvalidTransitionError`
        when the step has no open reservation.
        """
        sid = _step_id(step_id)
        hold = self.hold(sid)
        if hold.state != RESERVED:
            raise InvalidTransitionError(f"step {sid!r} is {hold.state}, cannot release")
        released = StepHold(
            step_id=sid,
            hold_usd=hold.hold_usd,
            state=RELEASED,
            released_usd=hold.hold_usd,
        )
        self._holds[sid] = released
        self._record("release", sid, hold.hold_usd)
        return released

    def _record(self, action: str, step_id: str, amount: Decimal) -> None:
        self._audit.append(
            AuditEntry(
                seq=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount_usd=amount,
                available_after_usd=self.snapshot().available_usd,
            )
        )
