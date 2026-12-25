"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

:class:`CostLedger` tracks one workflow budget cap.  Each step first reserves
a hold, then is settled with its actual charge (any remainder of the hold is
released back to the budget) or released without a charge.

All money is :class:`decimal.Decimal` quantized to whole cents using
``ROUND_HALF_UP``; floats are rejected.  Amounts are non-negative.

Invariant at all times: ``reserved + settled + available == cap``.

Errors:

- :class:`ValueError` (and subclasses) for malformed or negative amounts, an
  empty step name, or an invalid cap;
- :class:`LedgerError` for invalid transitions (duplicate reservation,
  settling or releasing an unreserved step, settling twice);
- :class:`OverBudgetError` when a reservation or settlement would exceed the
  budget or the step's hold.  Refused operations leave the ledger unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "ACTIONS",
    "AuditEntry",
    "BalanceSnapshot",
    "CostLedger",
    "LedgerError",
    "OverBudgetError",
]

CENT = Decimal("0.01")
ZERO = Decimal("0.00")

#: Audit actions in the order they can occur for one step.
ACTIONS = ("reserve", "settle", "release")


class LedgerError(ValueError):
    """An invalid transition, such as a duplicate or unreserved step."""


class OverBudgetError(LedgerError):
    """A reservation or settlement would exceed the budget or the hold."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances in USD cents; ``available = cap - reserved - settled``."""

    cap_usd: Decimal
    reserved_usd: Decimal
    settled_usd: Decimal
    available_usd: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One ledger event.  ``amount_usd`` is the hold or charge; ``released_usd``
    is the part of the hold returned to the budget (0.00 unless released)."""

    seq: int
    action: str
    step: str
    amount_usd: Decimal
    released_usd: Decimal


def _to_cents(value: object, field: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise ValueError(f"{field} must be a Decimal, int or decimal string, got {value!r}")
    try:
        amount = value if isinstance(value, Decimal) else Decimal(value.strip() if isinstance(value, str) else value)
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


def _step_name(step: object) -> str:
    if not isinstance(step, str) or not step.strip():
        raise ValueError(f"step name must be a non-empty string, got {step!r}")
    return step.strip()


class CostLedger:
    """Budget ledger for one workflow with per-step holds and settlements."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, Decimal] = {}
        self._settled: dict[str, Decimal] = {}
        self._log: list[AuditEntry] = []

    def _reserved_total(self) -> Decimal:
        return sum(self._holds.values(), ZERO)

    def _settled_total(self) -> Decimal:
        return sum(self._settled.values(), ZERO)

    def _record(self, action: str, step: str, amount: Decimal, released: Decimal) -> None:
        self._log.append(AuditEntry(len(self._log) + 1, action, step, amount, released))

    def snapshot(self) -> BalanceSnapshot:
        """Return the current cap, reserved, settled and available cents."""
        reserved = self._reserved_total()
        settled = self._settled_total()
        return BalanceSnapshot(
            cap_usd=self._cap,
            reserved_usd=reserved,
            settled_usd=settled,
            available_usd=self._cap - reserved - settled,
        )

    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Return all ledger events in the order they happened."""
        return tuple(self._log)

    def reserve(self, step: str, amount: object) -> None:
        """Place a hold of ``amount`` for ``step``.

        Raises :class:`LedgerError` if the step already has a hold or was
        settled, and :class:`OverBudgetError` if the hold exceeds what is
        available.
        """
        name = _step_name(step)
        cents = _to_cents(amount, f"{name} reservation")
        if name in self._holds or name in self._settled:
            raise LedgerError(f"step {name!r} is already reserved")
        available = self._cap - self._reserved_total() - self._settled_total()
        if cents > available:
            raise OverBudgetError(
                f"reservation {cents} for step {name!r} exceeds available {available}"
            )
        self._holds[name] = cents
        self._record("reserve", name, cents, ZERO)

    def settle(self, step: str, actual: object) -> Decimal:
        """Charge ``actual`` against the hold of ``step``.

        The unused part of the hold is released back to the budget.  Returns
        the released remainder.  Raises :class:`LedgerError` if the step has
        no open hold, and :class:`OverBudgetError` if ``actual`` exceeds the
        hold.
        """
        name = _step_name(step)
        if name in self._settled:
            raise LedgerError(f"step {name!r} is already settled")
        if name not in self._holds:
            raise LedgerError(f"step {name!r} has no reservation to settle")
        cents = _to_cents(actual, f"{name} actual charge")
        hold = self._holds[name]
        if cents > hold:
            raise OverBudgetError(f"actual {cents} for step {name!r} exceeds hold {hold}")
        released = hold - cents
        del self._holds[name]
        self._settled[name] = cents
        self._record("settle", name, cents, released)
        return released

    def release(self, step: str) -> Decimal:
        """Cancel the open hold of ``step`` without charge; returns the amount freed."""
        name = _step_name(step)
        if name not in self._holds:
            raise LedgerError(f"step {name!r} has no open reservation to release")
        hold = self._holds.pop(name)
        self._record("release", name, ZERO, hold)
        return hold
