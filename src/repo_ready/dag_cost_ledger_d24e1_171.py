"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` enforces a workflow budget cap
(``workflow_cap_usd``).  Each step first *reserves* a hold against the cap,
then either *settles* with its actual charge (the unused part of the hold is
released back to the budget) or *releases* the whole hold.

All amounts are :class:`~decimal.Decimal` values rounded to whole cents with
``ROUND_HALF_UP``.  Floats are rejected so binary rounding error can never
enter the ledger.  The invariant ``reserved + settled + available == cap``
holds after every operation, and every operation appends an
:class:`AuditEntry` carrying the resulting :class:`BalanceSnapshot`.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

CENT = Decimal("0.01")

RESERVED = "reserved"
SETTLED = "settled"
RELEASED = "released"


class LedgerError(ValueError):
    """Base class for rejected ledger operations."""


class BudgetExceededError(LedgerError):
    """A reservation would commit more than the remaining budget."""


class InvalidTransitionError(LedgerError):
    """A step operation is not valid for the step's current state."""


def to_cents(amount: Decimal | int | str) -> Decimal:
    """Return ``amount`` as a non-negative Decimal rounded to whole cents.

    Raises ``TypeError`` for floats and other non-Decimal types, and
    ``LedgerError`` for unparsable, non-finite or negative amounts.
    """
    if isinstance(amount, bool) or not isinstance(amount, (Decimal, int, str)):
        raise TypeError(f"amount must be Decimal, int or str, not {type(amount).__name__}")
    try:
        value = Decimal(amount)
    except InvalidOperation:
        raise LedgerError(f"invalid amount: {amount!r}") from None
    if not value.is_finite():
        raise LedgerError(f"amount must be finite: {amount!r}")
    if value < 0:
        raise LedgerError(f"amount must not be negative: {amount!r}")
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Ledger totals at one point in time; ``released`` is informational."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    released: Decimal
    available: Decimal

    def to_dict(self) -> dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "released": str(self.released),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One applied operation; ``sequence`` starts at 1 and has no gaps."""

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    balance: BalanceSnapshot


@dataclass
class _Step:
    hold: Decimal
    state: str = RESERVED


class WorkflowCostLedger:
    """Budget ledger with per-step reservation holds and settlement."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = to_cents(workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self._cap - self._reserved - self._settled,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step_state(self, step_id: str) -> str | None:
        """Return the step's state, or ``None`` if it was never reserved."""
        step = self._steps.get(step_id)
        return step.state if step else None

    def reserve(self, step_id: str, amount_usd: Decimal | int | str) -> BalanceSnapshot:
        """Place a hold of ``amount_usd`` for ``step_id`` against the cap."""
        if not isinstance(step_id, str) or not step_id.strip():
            raise LedgerError("step_id must be a non-empty string")
        amount = to_cents(amount_usd)
        if step_id in self._steps:
            raise InvalidTransitionError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if amount > available:
            raise BudgetExceededError(
                f"step {step_id!r} reservation {amount} exceeds available {available}"
            )
        self._steps[step_id] = _Step(hold=amount)
        self._reserved += amount
        return self._record("reserve", step_id, amount)

    def settle(self, step_id: str, actual_usd: Decimal | int | str) -> BalanceSnapshot:
        """Charge ``actual_usd`` against the step's hold and release the rest.

        The actual charge may not exceed the hold.
        """
        actual = to_cents(actual_usd)
        step = self._open_step(step_id, "settle")
        if actual > step.hold:
            raise BudgetExceededError(
                f"step {step_id!r} actual {actual} exceeds reservation {step.hold}"
            )
        remainder = step.hold - actual
        step.state = SETTLED
        self._reserved -= step.hold
        self._settled += actual
        self._released += remainder
        self._record("settle", step_id, actual)
        return self._record("release", step_id, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the step's hold, returning all of it to the budget."""
        step = self._open_step(step_id, "release")
        step.state = RELEASED
        self._reserved -= step.hold
        self._released += step.hold
        return self._record("release", step_id, step.hold)

    def _open_step(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise InvalidTransitionError(f"cannot {action} unreserved step {step_id!r}")
        if step.state != RESERVED:
            raise InvalidTransitionError(f"cannot {action} step {step_id!r}: already {step.state}")
        return step

    def _record(self, action: str, step_id: str, amount: Decimal) -> BalanceSnapshot:
        balance = self.snapshot()
        self._audit.append(
            AuditEntry(len(self._audit) + 1, action, step_id, amount, balance)
        )
        return balance
