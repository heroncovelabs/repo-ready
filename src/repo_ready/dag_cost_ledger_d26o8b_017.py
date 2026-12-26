"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Pure standard library.  :class:`CostLedger` tracks one workflow budget:

- ``workflow_cap_usd``: the total budget cap;
- a reservation *hold* per step (``reserve``), counted against the cap at once;
- an actual *settled* charge per step (``settle``); any part of the hold that
  was not charged is refunded to the budget and reported as the return value;
- ``release`` drops a hold without any charge, refunding it in full.

All money is :class:`decimal.Decimal`, quantized to whole cents with
``ROUND_HALF_UP``.  ``float`` inputs are refused because they cannot represent
cents exactly.  Amounts may be ``Decimal``, ``int`` or decimal strings.

Invariant: ``reserved + settled <= cap`` always holds.  ``available`` is
``cap - reserved - settled``.

Each step moves ``reserved -> settled`` or ``reserved -> released`` once; any
other transition raises :class:`InvalidTransitionError`.  Every successful
operation appends an :class:`AuditEntry` with a 1-based sequence number, so the
audit log and balance snapshots are deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "CostLedger",
    "DuplicateStepError",
    "InvalidTransitionError",
    "LedgerError",
    "UnknownStepError",
    "to_cents",
]

CENT = Decimal("0.01")
ZERO = Decimal("0.00")

RESERVED = "reserved"
SETTLED = "settled"
RELEASED = "released"


class LedgerError(ValueError):
    """Base class for all ledger refusals."""


class BudgetExceededError(LedgerError):
    """An operation would commit more than the cap or charge above its hold."""


class DuplicateStepError(LedgerError):
    """A step already has a reservation hold, in any state."""


class UnknownStepError(LedgerError):
    """A step that never had a reservation was referenced."""


class InvalidTransitionError(LedgerError):
    """A settle or release was attempted on a step not in the reserved state."""


def to_cents(value: object, name: str = "amount") -> Decimal:
    """Return ``value`` as a non-negative Decimal rounded half-up to cents.

    Accepts ``Decimal``, ``int`` and decimal ``str``.  Raises :class:`TypeError`
    for other types (including ``float`` and ``bool``), and :class:`ValueError`
    for malformed, non-finite or negative values.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or decimal string, not {type(value).__name__}")
    if isinstance(value, str):
        try:
            number = Decimal(value.strip())
        except InvalidOperation:
            raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    else:
        number = Decimal(value)
    if not number.is_finite():
        raise ValueError(f"{name} must be finite, got {value!r}")
    if number < 0:
        raise ValueError(f"{name} must not be negative, got {value!r}")
    return number.quantize(CENT, rounding=ROUND_HALF_UP)


def _step_id(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"step_id must be a string, not {type(value).__name__}")
    step = value.strip()
    if not step:
        raise ValueError("step_id must be a non-empty string")
    return step


@dataclass(frozen=True)
class BalanceSnapshot:
    """Budget position at one moment; all fields are cent-quantized Decimals."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        """Return the snapshot with string values, in fixed key order."""
        return {
            "cap_usd": str(self.cap),
            "reserved_usd": str(self.reserved),
            "settled_usd": str(self.settled),
            "available_usd": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger operation.

    ``action`` is ``reserve``, ``settle``, ``refund`` or ``release``.  For
    ``refund`` the amount is the uncharged remainder of the settled hold.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal


@dataclass
class _Hold:
    amount: Decimal
    state: str
    charged: Decimal


class CostLedger:
    """Budget ledger for one multi-step workflow."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, _Hold] = {}
        self._log: list[AuditEntry] = []

    def _record(self, action: str, step_id: str, amount: Decimal) -> None:
        self._log.append(AuditEntry(len(self._log) + 1, action, step_id, amount))

    def _total(self, state: str) -> Decimal:
        if state == RESERVED:
            values = (h.amount for h in self._holds.values() if h.state == RESERVED)
        else:
            values = (h.charged for h in self._holds.values() if h.state == SETTLED)
        return sum(values, ZERO)

    def _active_hold(self, step_id: str, action: str) -> _Hold:
        hold = self._holds.get(step_id)
        if hold is None:
            raise UnknownStepError(f"cannot {action} step {step_id!r}: it was never reserved")
        if hold.state != RESERVED:
            raise InvalidTransitionError(f"cannot {action} step {step_id!r}: it is already {hold.state}")
        return hold

    def reserve(self, step_id: str, amount: object) -> None:
        """Hold ``amount`` for ``step_id``.

        Raises :class:`DuplicateStepError` if the step already has a hold, and
        :class:`BudgetExceededError` if the hold would take ``reserved + settled``
        past the cap.
        """
        step = _step_id(step_id)
        held = to_cents(amount)
        if step in self._holds:
            raise DuplicateStepError(f"step {step!r} already has a reservation")
        if self._total(RESERVED) + self._total(SETTLED) + held > self._cap:
            raise BudgetExceededError(f"reserving {held} for {step!r} exceeds the workflow cap {self._cap}")
        self._holds[step] = _Hold(amount=held, state=RESERVED, charged=ZERO)
        self._record("reserve", step, held)

    def settle(self, step_id: str, actual: object) -> Decimal:
        """Charge ``actual`` against the hold of ``step_id``.

        The uncharged remainder of the hold is refunded to the budget.  Returns
        the refunded amount.  Raises :class:`UnknownStepError` for an unreserved
        step, :class:`InvalidTransitionError` if the step is not reserved, and
        :class:`BudgetExceededError` if ``actual`` is above the hold.
        """
        step = _step_id(step_id)
        charge = to_cents(actual, "actual")
        hold = self._active_hold(step, "settle")
        if charge > hold.amount:
            raise BudgetExceededError(f"actual {charge} for {step!r} exceeds its hold {hold.amount}")
        refund = hold.amount - charge
        hold.charged = charge
        hold.state = SETTLED
        self._record("settle", step, charge)
        if refund > 0:
            self._record("refund", step, refund)
        return refund

    def release(self, step_id: str) -> Decimal:
        """Drop the hold of ``step_id`` without a charge.  Returns the released amount."""
        step = _step_id(step_id)
        hold = self._active_hold(step, "release")
        hold.state = RELEASED
        self._record("release", step, hold.amount)
        return hold.amount

    def state_of(self, step_id: str) -> str | None:
        """Return ``reserved``, ``settled``, ``released`` or ``None`` if never reserved."""
        hold = self._holds.get(_step_id(step_id))
        return None if hold is None else hold.state

    def snapshot(self) -> BalanceSnapshot:
        """Return the current cap, reserved, settled and available amounts."""
        reserved = self._total(RESERVED)
        settled = self._total(SETTLED)
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            available=self._cap - reserved - settled,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """All successful operations in the order they happened."""
        return tuple(self._log)
