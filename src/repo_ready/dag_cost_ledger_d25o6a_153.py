"""Exact-Decimal cost ledger for multi-step workflows.

:class:`CostLedger` tracks a workflow budget cap, a hold (reservation) per
step, the actual settled charge per step and the remainder released when a
step settles for less than its hold.

All money is :class:`~decimal.Decimal` quantized to whole cents with
ROUND_HALF_UP.  Accepted inputs are ``Decimal``, ``int`` or ``str``; floats
are refused because their binary representation is not exact.

Rules:

- ``reserved`` is the sum of holds of steps not yet settled; ``settled`` is
  the sum of actual charges; ``available = cap - reserved - settled``.
- :meth:`CostLedger.reserve` refuses negative amounts, a step that already
  holds or settled a reservation, and any hold larger than ``available``.
- :meth:`CostLedger.settle` requires an outstanding hold, refuses negative
  charges and charges above the hold, and releases ``hold - actual`` back to
  the budget (a partial refund).
- Every accepted operation appends an :class:`AuditEntry` with a sequence
  number, so the audit log is ordered and deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "CENT",
    "AuditEntry",
    "BalanceSnapshot",
    "CostLedger",
    "DuplicateReservationError",
    "LedgerError",
    "OverBudgetError",
    "UnreservedStepError",
    "to_cents",
]

CENT = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Base class for refused ledger transitions."""


class OverBudgetError(LedgerError):
    """A hold or charge would exceed the available budget or the hold."""


class DuplicateReservationError(LedgerError):
    """A step already holds or has settled a reservation."""


class UnreservedStepError(LedgerError):
    """A step has no outstanding reservation to settle."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances, all Decimal cents."""

    cap_usd: Decimal
    reserved_usd: Decimal
    settled_usd: Decimal
    available_usd: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One accepted ledger operation.

    ``action`` is ``"reserve"`` or ``"settle"``; ``amount_usd`` is the hold
    for a reserve and the actual charge for a settle; ``released_usd`` is the
    refunded remainder for a settle and zero for a reserve.
    """

    sequence: int
    action: str
    step_id: str
    amount_usd: Decimal
    released_usd: Decimal


def to_cents(value: object, field: str) -> Decimal:
    """Convert ``value`` to a Decimal rounded half-up to whole cents.

    Raises :class:`TypeError` for unsupported types (including ``float`` and
    ``bool``) and :class:`ValueError` for malformed, non-finite or
    unrepresentable values.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{field} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        amount = value if isinstance(value, Decimal) else Decimal(value)
    except (InvalidOperation, ValueError):
        raise ValueError(f"{field} is not a valid decimal amount: {value!r}") from None
    if not amount.is_finite():
        raise ValueError(f"{field} must be a finite amount")
    try:
        return amount.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise ValueError(f"{field} is too large to represent in cents: {value!r}") from None


def _step_id(step_id: object) -> str:
    if not isinstance(step_id, str) or not step_id.strip():
        raise ValueError(f"step_id must be a non-empty string, got {step_id!r}")
    return step_id.strip()


def _non_negative(value: object, field: str) -> Decimal:
    amount = to_cents(value, field)
    if amount < 0:
        raise ValueError(f"{field} must not be negative, got {amount}")
    return amount


class CostLedger:
    """Budget ledger with per-step holds, settlements and an audit log."""

    def __init__(self, workflow_cap_usd: object) -> None:
        cap = to_cents(workflow_cap_usd, "workflow_cap_usd")
        if cap < 0:
            raise ValueError(f"workflow_cap_usd must not be negative, got {cap}")
        self._cap = cap
        self._holds: dict[str, Decimal] = {}
        self._settled: dict[str, Decimal] = {}
        self._reserved_total = _ZERO
        self._settled_total = _ZERO
        self._log: list[AuditEntry] = []

    @property
    def available_usd(self) -> Decimal:
        """Budget left after outstanding holds and settled charges."""
        return self._cap - self._reserved_total - self._settled_total

    def snapshot(self) -> BalanceSnapshot:
        """Return the current cap, reserved, settled and available balances."""
        return BalanceSnapshot(
            cap_usd=self._cap,
            reserved_usd=self._reserved_total,
            settled_usd=self._settled_total,
            available_usd=self.available_usd,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Accepted operations in the order they happened."""
        return tuple(self._log)

    def reserve(self, step_id: str, amount_usd: object) -> Decimal:
        """Place a hold of ``amount_usd`` for ``step_id`` and return it.

        Raises :class:`DuplicateReservationError` if the step already holds or
        settled a reservation, and :class:`OverBudgetError` if the hold is
        larger than the available budget.
        """
        step = _step_id(step_id)
        hold = _non_negative(amount_usd, "amount_usd")
        if step in self._holds or step in self._settled:
            raise DuplicateReservationError(f"step {step!r} already has a reservation")
        if hold > self.available_usd:
            raise OverBudgetError(
                f"hold {hold} for step {step!r} exceeds available {self.available_usd}"
            )
        self._holds[step] = hold
        self._reserved_total += hold
        self._append("reserve", step, hold, _ZERO)
        return hold

    def settle(self, step_id: str, actual_usd: object) -> Decimal:
        """Settle ``step_id`` with its actual charge and return the released remainder.

        Raises :class:`UnreservedStepError` if the step has no outstanding
        hold, and :class:`OverBudgetError` if the actual charge exceeds the
        hold.  A refused settlement leaves the ledger unchanged.
        """
        step = _step_id(step_id)
        if step not in self._holds:
            if step in self._settled:
                raise UnreservedStepError(f"step {step!r} is already settled")
            raise UnreservedStepError(f"step {step!r} has no reservation to settle")
        charge = _non_negative(actual_usd, "actual_usd")
        hold = self._holds[step]
        if charge > hold:
            raise OverBudgetError(f"charge {charge} for step {step!r} exceeds its hold {hold}")
        released = hold - charge
        del self._holds[step]
        self._reserved_total -= hold
        self._settled[step] = charge
        self._settled_total += charge
        self._append("settle", step, charge, released)
        return released

    def _append(self, action: str, step: str, amount: Decimal, released: Decimal) -> None:
        self._log.append(
            AuditEntry(
                sequence=len(self._log) + 1,
                action=action,
                step_id=step,
                amount_usd=amount,
                released_usd=released,
            )
        )
