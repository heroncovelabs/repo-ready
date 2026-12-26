"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

:class:`WorkflowCostLedger` tracks one workflow budget cap in USD.  Each step
first places a reservation *hold* for its estimated cost, then is *settled*
with its actual charge.  Settling releases the unused part of the hold back
to the available budget (a partial refund).  A hold can also be released
outright, which refunds it in full.

All money is :class:`decimal.Decimal` quantized to whole cents with
``ROUND_HALF_UP``.  ``float`` inputs are refused because they cannot represent
cents exactly.  Accepted inputs are ``Decimal``, ``int`` and decimal ``str``.

Balances are reported by :meth:`WorkflowCostLedger.snapshot` as
``cap = reserved + settled + available`` at all times, where ``reserved`` is the
sum of open holds, ``settled`` the sum of actual charges and ``released`` the
total of refunded remainders.

Every successful transition appends a :class:`LedgerEntry` to the audit log,
numbered from 1 in the order it happened.  Failed transitions change nothing
and log nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "CENT",
    "ACTIONS",
    "LedgerError",
    "InvalidAmountError",
    "DuplicateStepError",
    "UnknownStepError",
    "InvalidTransitionError",
    "BudgetExceededError",
    "LedgerEntry",
    "BalanceSnapshot",
    "WorkflowCostLedger",
    "to_cents",
]

CENT = Decimal("0.01")

#: Audit actions, in the order a step can produce them.
ACTIONS = ("reserve", "settle", "release")

_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Base class for every ledger refusal."""


class InvalidAmountError(LedgerError):
    """An amount, cap or step id is malformed, negative or non-finite."""


class DuplicateStepError(LedgerError):
    """A step already holds or has settled a reservation."""


class UnknownStepError(LedgerError):
    """A step has no open reservation to settle or release."""


class InvalidTransitionError(LedgerError):
    """A step is in a state that does not allow the requested transition."""


class BudgetExceededError(LedgerError):
    """A reservation or charge would move the workflow past its cap."""


@dataclass(frozen=True)
class LedgerEntry:
    """One ordered audit record; ``amount`` is the money moved by the action."""

    sequence: int
    action: str
    step_id: str
    amount: Decimal


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances in USD cents; ``available = cap - reserved - settled``."""

    cap_usd: Decimal
    reserved_usd: Decimal
    settled_usd: Decimal
    released_usd: Decimal
    available_usd: Decimal

    def as_dict(self) -> dict[str, str]:
        """Return the balances as fixed two-decimal strings, in a stable order."""
        return {
            "cap_usd": format(self.cap_usd, "f"),
            "reserved_usd": format(self.reserved_usd, "f"),
            "settled_usd": format(self.settled_usd, "f"),
            "released_usd": format(self.released_usd, "f"),
            "available_usd": format(self.available_usd, "f"),
        }


def to_cents(value: object, field: str) -> Decimal:
    """Return ``value`` as a non-negative Decimal rounded half-up to cents.

    Accepts ``Decimal``, ``int`` and decimal ``str``.  Raises
    :class:`InvalidAmountError` for floats, booleans, ``None``, unparseable or
    non-finite values, and negative values.
    """
    if value is None or isinstance(value, bool):
        raise InvalidAmountError(f"{field} must be a Decimal amount, got {value!r}")
    if isinstance(value, float):
        raise InvalidAmountError(f"{field} must not be a float; use Decimal, int or str")
    if isinstance(value, Decimal):
        amount = value
    elif isinstance(value, int):
        amount = Decimal(value)
    elif isinstance(value, str):
        try:
            amount = Decimal(value.strip())
        except InvalidOperation:
            raise InvalidAmountError(f"{field} is not a decimal number: {value!r}") from None
    else:
        raise InvalidAmountError(f"{field} must be a Decimal amount, got {value!r}")
    if not amount.is_finite():
        raise InvalidAmountError(f"{field} must be finite, got {value!r}")
    if amount < 0:
        raise InvalidAmountError(f"{field} must not be negative, got {value!r}")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


def _step_id(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LedgerError(f"step_id must be a non-empty string, got {value!r}")
    return value.strip()


class WorkflowCostLedger:
    """Budget ledger for one workflow with per-step reservation holds."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, Decimal] = {}
        self._settled: dict[str, Decimal] = {}
        self._released = _ZERO
        self._log: list[LedgerEntry] = []

    @property
    def workflow_cap_usd(self) -> Decimal:
        """The workflow budget cap, in cents."""
        return self._cap

    def _reserved_total(self) -> Decimal:
        return sum(self._holds.values(), _ZERO)

    def _settled_total(self) -> Decimal:
        return sum(self._settled.values(), _ZERO)

    def _append(self, action: str, step_id: str, amount: Decimal) -> None:
        self._log.append(LedgerEntry(len(self._log) + 1, action, step_id, amount))

    def reserve(self, step_id: str, amount: object) -> Decimal:
        """Place a hold of ``amount`` for ``step_id`` and return it in cents.

        Raises :class:`DuplicateStepError` if the step already holds or has
        settled, and :class:`BudgetExceededError` if the hold would take
        reserved plus settled spending past the cap.
        """
        sid = _step_id(step_id)
        hold = to_cents(amount, "amount")
        if sid in self._holds or sid in self._settled:
            raise DuplicateStepError(f"step {sid!r} already has a reservation")
        if self._reserved_total() + self._settled_total() + hold > self._cap:
            raise BudgetExceededError(
                f"reserving {hold} for {sid!r} exceeds the cap of {self._cap}"
            )
        self._holds[sid] = hold
        self._append("reserve", sid, hold)
        return hold

    def settle(self, step_id: str, actual: object) -> Decimal:
        """Charge ``actual`` against the hold of ``step_id``.

        The unused remainder of the hold is released back to the budget.
        Returns the released remainder in cents.  Raises
        :class:`UnknownStepError` for an unreserved step,
        :class:`InvalidTransitionError` for a step that already settled, and
        :class:`BudgetExceededError` if ``actual`` is larger than the hold.
        """
        sid = _step_id(step_id)
        charge = to_cents(actual, "actual")
        if sid in self._settled:
            raise InvalidTransitionError(f"step {sid!r} is already settled")
        if sid not in self._holds:
            raise UnknownStepError(f"step {sid!r} has no reservation to settle")
        hold = self._holds[sid]
        if charge > hold:
            raise BudgetExceededError(
                f"actual {charge} for {sid!r} exceeds its hold of {hold}"
            )
        remainder = hold - charge
        del self._holds[sid]
        self._settled[sid] = charge
        self._append("settle", sid, charge)
        if remainder:
            self._released += remainder
            self._append("release", sid, remainder)
        return remainder

    def release(self, step_id: str) -> Decimal:
        """Cancel the hold of ``step_id`` in full and return the refunded amount.

        Raises :class:`UnknownStepError` for an unreserved step and
        :class:`InvalidTransitionError` for a step that already settled.
        """
        sid = _step_id(step_id)
        if sid in self._settled:
            raise InvalidTransitionError(f"step {sid!r} is already settled")
        if sid not in self._holds:
            raise UnknownStepError(f"step {sid!r} has no reservation to release")
        hold = self._holds.pop(sid)
        self._released += hold
        self._append("release", sid, hold)
        return hold

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        reserved = self._reserved_total()
        settled = self._settled_total()
        return BalanceSnapshot(
            cap_usd=self._cap,
            reserved_usd=reserved,
            settled_usd=settled,
            released_usd=self._released,
            available_usd=self._cap - reserved - settled,
        )

    def audit_log(self) -> tuple[LedgerEntry, ...]:
        """Return all successful transitions in the order they happened."""
        return tuple(self._log)

    def open_steps(self) -> tuple[str, ...]:
        """Return the ids of steps with an open hold, sorted."""
        return tuple(sorted(self._holds))

