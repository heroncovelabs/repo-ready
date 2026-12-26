"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Pure standard library.  A :class:`CostLedger` is created with a workflow budget
cap (``workflow_cap_usd``).  Each step first places a hold with
:meth:`CostLedger.reserve`; when the step finishes, :meth:`CostLedger.settle`
records the actual charge and releases the unused remainder of the hold back
to the available budget (a partial refund).

Rules:

- All money is :class:`~decimal.Decimal`, quantized to whole cents with
  ``ROUND_HALF_UP``.  ``float`` amounts are rejected because they are not exact.
- ``reserved + settled`` never exceeds the cap: a reservation larger than the
  available budget raises :class:`BudgetExceededError`, and so does a
  settlement larger than its hold.
- A step may hold at most one reservation and may be settled once.  Reserving
  an already reserved or settled step, and settling a step that has no active
  reservation, raise :class:`InvalidTransitionError`.
- Every accepted operation appends an :class:`AuditEntry`; the log is ordered
  by a 1-based sequence number.

:meth:`CostLedger.snapshot` returns a :class:`BalanceSnapshot` with ``cap``,
``reserved`` (sum of active holds), ``settled`` (sum of actual charges) and
``available`` (``cap - reserved - settled``).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "CostLedger",
    "CostLedgerError",
    "InvalidTransitionError",
    "to_cents",
]

CENT = Decimal("0.01")
ZERO = Decimal("0.00")


class CostLedgerError(ValueError):
    """Base error for malformed input to the cost ledger."""


class BudgetExceededError(CostLedgerError):
    """Raised when an amount would push spending past the workflow cap."""


class InvalidTransitionError(CostLedgerError):
    """Raised for duplicate reservations and settling a step without a hold."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Budget position at one moment; every field is a cent-quantized Decimal."""

    cap_usd: Decimal
    reserved_usd: Decimal
    settled_usd: Decimal
    available_usd: Decimal

    def as_dict(self) -> dict[str, str]:
        """Return the snapshot with each amount formatted to exactly two decimals."""
        return {
            "cap_usd": f"{self.cap_usd:.2f}",
            "reserved_usd": f"{self.reserved_usd:.2f}",
            "settled_usd": f"{self.settled_usd:.2f}",
            "available_usd": f"{self.available_usd:.2f}",
        }


@dataclass(frozen=True)
class AuditEntry:
    """One accepted ledger operation.

    ``amount_usd`` is the reserved amount for ``reserve`` and the actual charge
    for ``settle``.  ``released_usd`` is the hold remainder released by a
    settlement (zero for reservations).  ``available_usd`` is the available
    budget right after the operation.
    """

    sequence: int
    action: str
    step_id: str
    amount_usd: Decimal
    released_usd: Decimal
    available_usd: Decimal


def to_cents(value: object, field: str) -> Decimal:
    """Convert ``value`` (Decimal, int or str) to a finite Decimal in whole cents.

    Raises :class:`CostLedgerError` for other types (including ``float`` and
    ``bool``), unparsable strings, and non-finite values.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise CostLedgerError(f"{field} must be a Decimal, int or str, got {value!r}")
    try:
        amount = value if isinstance(value, Decimal) else Decimal(value.strip() if isinstance(value, str) else value)
    except InvalidOperation:
        raise CostLedgerError(f"{field} is not a valid amount: {value!r}") from None
    if not amount.is_finite():
        raise CostLedgerError(f"{field} must be finite, got {value!r}")
    try:
        return amount.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise CostLedgerError(f"{field} is out of range: {value!r}") from None


def _step_id(step_id: object) -> str:
    if not isinstance(step_id, str) or not step_id.strip():
        raise CostLedgerError(f"step_id must be a non-empty string, got {step_id!r}")
    return step_id.strip()


class CostLedger:
    """Track a workflow budget with per-step holds, settlements and an audit log."""

    def __init__(self, workflow_cap_usd: object) -> None:
        cap = to_cents(workflow_cap_usd, "workflow_cap_usd")
        if cap < ZERO:
            raise CostLedgerError("workflow_cap_usd must not be negative")
        self._cap = cap
        self._holds: dict[str, Decimal] = {}
        self._settled: dict[str, Decimal] = {}
        self._log: list[AuditEntry] = []

    @property
    def reserved_usd(self) -> Decimal:
        """Sum of all active holds."""
        return sum(self._holds.values(), ZERO)

    @property
    def settled_usd(self) -> Decimal:
        """Sum of all actual settled charges."""
        return sum(self._settled.values(), ZERO)

    @property
    def available_usd(self) -> Decimal:
        """Budget left after holds and settled charges."""
        return self._cap - self.reserved_usd - self.settled_usd

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Accepted operations in the order they happened."""
        return tuple(self._log)

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balance position."""
        return BalanceSnapshot(
            cap_usd=self._cap,
            reserved_usd=self.reserved_usd,
            settled_usd=self.settled_usd,
            available_usd=self.available_usd,
        )

    def reserve(self, step_id: str, amount_usd: object) -> Decimal:
        """Place a hold of ``amount_usd`` for ``step_id`` and return the held amount.

        Raises :class:`CostLedgerError` for a blank step id or a non-positive
        amount, :class:`InvalidTransitionError` if the step already has a hold
        or was settled, and :class:`BudgetExceededError` if the amount exceeds
        the available budget.
        """
        step = _step_id(step_id)
        amount = to_cents(amount_usd, "amount_usd")
        if amount < ZERO:
            raise CostLedgerError("reservation amount must not be negative")
        if amount == ZERO:
            raise CostLedgerError("reservation amount must be greater than zero")
        if step in self._holds or step in self._settled:
            raise InvalidTransitionError(f"step {step!r} is already reserved")
        if amount > self.available_usd:
            raise BudgetExceededError(
                f"reserving {amount} for {step!r} exceeds available {self.available_usd}"
            )
        self._holds[step] = amount
        self._log.append(
            AuditEntry(
                sequence=len(self._log) + 1,
                action="reserve",
                step_id=step,
                amount_usd=amount,
                released_usd=ZERO,
                available_usd=self.available_usd,
            )
        )
        return amount

    def settle(self, step_id: str, actual_usd: object) -> Decimal:
        """Charge ``actual_usd`` against the hold of ``step_id``.

        The hold is closed and the remainder ``hold - actual`` is released back
        to the available budget.  Returns the released remainder.

        Raises :class:`CostLedgerError` for a blank step id or a negative
        amount, :class:`InvalidTransitionError` if the step has no active hold,
        and :class:`BudgetExceededError` if the actual charge exceeds the hold.
        """
        step = _step_id(step_id)
        actual = to_cents(actual_usd, "actual_usd")
        if actual < ZERO:
            raise CostLedgerError("settled amount must not be negative")
        if step not in self._holds:
            raise InvalidTransitionError(f"step {step!r} has no active reservation")
        hold = self._holds[step]
        if actual > hold:
            raise BudgetExceededError(f"settling {actual} for {step!r} exceeds hold {hold}")
        released = hold - actual
        del self._holds[step]
        self._settled[step] = actual
        self._log.append(
            AuditEntry(
                sequence=len(self._log) + 1,
                action="settle",
                step_id=step,
                amount_usd=actual,
                released_usd=released,
                available_usd=self.available_usd,
            )
        )
        return released
