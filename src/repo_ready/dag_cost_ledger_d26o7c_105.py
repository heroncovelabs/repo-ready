"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Pure standard library.  :class:`CostLedger` tracks one workflow budget:

- ``workflow_cap_usd``: the total budget the workflow may commit;
- per-step reservation holds, placed with :meth:`CostLedger.reserve`;
- settlement of a held step with its actual charge via
  :meth:`CostLedger.settle`; any part of the hold not charged is released
  back to the budget (a partial refund);
- balance snapshots ``cap``, ``reserved``, ``settled`` and ``available``
  from :meth:`CostLedger.snapshot`.

All amounts are :class:`~decimal.Decimal` values rounded to whole cents with
``ROUND_HALF_UP``.  Accepted inputs are ``Decimal``, ``int`` and ``str``;
``float`` is refused so that no binary rounding error can enter the ledger.
Negative amounts, non-finite amounts and blank step names are rejected.

A reservation is refused when it would push ``reserved + settled`` past the
cap.  Each step can be reserved once; settling requires an open reservation
and an actual charge no larger than the hold.  Every successful operation
appends an :class:`AuditEntry` with a sequence number starting at 1, so the
log is ordered and deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "CENT",
    "AuditEntry",
    "BalanceSnapshot",
    "CostLedger",
    "DuplicateStepError",
    "Hold",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "UnknownStepError",
    "to_cents",
]

CENT = Decimal("0.01")
_ZERO = Decimal("0.00")

OPEN = "reserved"
SETTLED = "settled"


class LedgerError(ValueError):
    """Base class for every error raised by the cost ledger."""


class OverBudgetError(LedgerError):
    """A reservation or charge would exceed the cap or its hold."""


class DuplicateStepError(LedgerError):
    """A step already has a reservation, open or settled."""


class UnknownStepError(LedgerError):
    """The named step has no reservation."""


class InvalidTransitionError(LedgerError):
    """The operation is not allowed in the step's current state."""


def to_cents(value: object, field: str = "amount") -> Decimal:
    """Return ``value`` as a non-negative Decimal rounded to whole cents.

    Raises :class:`TypeError` for types other than Decimal, int or str (floats
    and booleans included), and :class:`ValueError` for malformed, non-finite,
    negative or oversized values.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{field} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        amount = value if isinstance(value, Decimal) else Decimal(value)
    except (InvalidOperation, ValueError):
        raise ValueError(f"{field} is not a valid decimal amount: {value!r}") from None
    if not amount.is_finite():
        raise ValueError(f"{field} must be finite, got {value!r}")
    if amount < 0:
        raise ValueError(f"{field} must not be negative, got {value!r}")
    try:
        return amount.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise ValueError(f"{field} is too large: {value!r}") from None


def _step_name(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"step must be a str, got {type(value).__name__}")
    name = value.strip()
    if not name:
        raise ValueError("step must be a non-empty name")
    return name


@dataclass(frozen=True)
class Hold:
    """A step's reservation.

    ``settled_usd`` and ``released_usd`` stay ``None``/zero while the hold is
    open; once settled, ``released_usd`` is ``reserved_usd - settled_usd``.
    """

    step: str
    reserved_usd: Decimal
    settled_usd: Decimal | None
    released_usd: Decimal
    status: str


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger operation, numbered from 1 in order of occurrence."""

    sequence: int
    action: str
    step: str
    amount_usd: Decimal
    released_usd: Decimal


@dataclass(frozen=True)
class BalanceSnapshot:
    """Budget position: ``available = cap - reserved - settled``."""

    cap_usd: Decimal
    reserved_usd: Decimal
    settled_usd: Decimal
    available_usd: Decimal

    def as_dict(self) -> dict[str, str]:
        """Return the balances as fixed two-decimal strings, in a fixed key order."""
        return {
            "cap": f"{self.cap_usd:.2f}",
            "reserved": f"{self.reserved_usd:.2f}",
            "settled": f"{self.settled_usd:.2f}",
            "available": f"{self.available_usd:.2f}",
        }


class CostLedger:
    """Budget ledger for one workflow; see the module docstring for the rules."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, Hold] = {}
        self._log: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """All successful operations, oldest first."""
        return tuple(self._log)

    def hold(self, step: str) -> Hold:
        """Return the reservation for ``step``; raise :class:`UnknownStepError` if none."""
        name = _step_name(step)
        if name not in self._holds:
            raise UnknownStepError(f"step {name!r} has no reservation")
        return self._holds[name]

    def snapshot(self) -> BalanceSnapshot:
        """Return the current cap, reserved, settled and available balances."""
        reserved = _ZERO
        settled = _ZERO
        for hold in self._holds.values():
            if hold.status == OPEN:
                reserved += hold.reserved_usd
            else:
                settled += hold.settled_usd or _ZERO
        return BalanceSnapshot(
            cap_usd=self._cap,
            reserved_usd=reserved,
            settled_usd=settled,
            available_usd=self._cap - reserved - settled,
        )

    def reserve(self, step: str, amount: object) -> Hold:
        """Place a hold of ``amount`` for ``step``.

        Raises :class:`DuplicateStepError` if the step was ever reserved and
        :class:`OverBudgetError` if ``amount`` exceeds the available budget.
        """
        name = _step_name(step)
        value = to_cents(amount, "amount")
        if name in self._holds:
            raise DuplicateStepError(f"step {name!r} is already reserved")
        available = self.snapshot().available_usd
        if value > available:
            raise OverBudgetError(
                f"reserving {value} for {name!r} exceeds available {available}"
            )
        hold = Hold(name, value, None, _ZERO, OPEN)
        self._holds[name] = hold
        self._log.append(AuditEntry(len(self._log) + 1, "reserve", name, value, _ZERO))
        return hold

    def settle(self, step: str, actual: object) -> Hold:
        """Charge ``actual`` against the open hold of ``step``.

        The unused part of the hold is released back to the budget.  Raises
        :class:`UnknownStepError` for an unreserved step,
        :class:`InvalidTransitionError` if the step is already settled, and
        :class:`OverBudgetError` if ``actual`` exceeds the hold.
        """
        name = _step_name(step)
        current = self.hold(name)
        if current.status != OPEN:
            raise InvalidTransitionError(f"step {name!r} is already settled")
        charge = to_cents(actual, "actual")
        if charge > current.reserved_usd:
            raise OverBudgetError(
                f"actual {charge} exceeds reservation {current.reserved_usd} for {name!r}"
            )
        released = current.reserved_usd - charge
        settled = Hold(name, current.reserved_usd, charge, released, SETTLED)
        self._holds[name] = settled
        self._log.append(AuditEntry(len(self._log) + 1, "settle", name, charge, released))
        return settled
