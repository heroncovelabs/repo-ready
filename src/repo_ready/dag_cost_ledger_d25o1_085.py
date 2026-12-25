"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` enforces a workflow-wide budget cap
(``workflow_cap_usd``).  Each step first *reserves* a hold against the cap,
then either *settles* it with the actual charge (the unused part of the hold
is released back to the budget) or *releases* the whole hold.

All amounts are :class:`~decimal.Decimal` values rounded to whole cents with
``ROUND_HALF_UP``; floats are refused so binary rounding never leaks in.
Every successful operation appends an :class:`AuditEntry` in order, and
:meth:`WorkflowCostLedger.snapshot` returns a deterministic
:class:`BalanceSnapshot`.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

CENT = Decimal("0.01")

RESERVED = "reserved"
SETTLED = "settled"
RELEASED = "released"


class LedgerError(ValueError):
    """Base error for rejected ledger operations."""


class OverBudgetError(LedgerError):
    """Raised when a reservation would commit more than the workflow cap."""


class InvalidTransitionError(LedgerError):
    """Raised when a step operation does not fit the step's current state."""


def to_cents(value: Decimal | int | str) -> Decimal:
    """Return ``value`` as a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, (bool, float)) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"amount must be Decimal, int or str, got {type(value).__name__}")
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise LedgerError(f"invalid amount: {value!r}") from exc
    if not amount.is_finite():
        raise LedgerError(f"amount must be finite: {value!r}")
    if amount < 0:
        raise LedgerError(f"amount must not be negative: {value!r}")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Ledger balances at a point in time; ``available = cap - reserved - settled``."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    released: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        """Return the balances as strings in a fixed key order."""
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "released": str(self.released),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger operation, numbered from 1 in commit order."""

    seq: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot


@dataclass
class _Step:
    hold: Decimal
    status: str = RESERVED
    charged: Decimal = Decimal("0.00")


class WorkflowCostLedger:
    """Track reservation holds and settled charges against a workflow cap."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = to_cents(workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self._cap - self._reserved - self._settled,
        )

    def step_status(self, step_id: str) -> str | None:
        """Return the step's state, or ``None`` if it was never reserved."""
        step = self._steps.get(step_id)
        return step.status if step else None

    def reserve(self, step_id: str, amount: Decimal | int | str) -> BalanceSnapshot:
        """Place a hold of ``amount`` for ``step_id`` against the cap."""
        hold = to_cents(amount)
        if step_id in self._steps:
            raise InvalidTransitionError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise OverBudgetError(
                f"reserving {hold} for {step_id!r} exceeds available {available}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._reserved += hold
        return self._record("reserve", step_id, hold, Decimal("0.00"))

    def settle(self, step_id: str, actual: Decimal | int | str) -> BalanceSnapshot:
        """Charge ``actual`` against the step's hold and release the remainder."""
        charge = to_cents(actual)
        step = self._require_reserved(step_id, "settle")
        if charge > step.hold:
            raise OverBudgetError(
                f"charge {charge} for {step_id!r} exceeds its hold {step.hold}"
            )
        remainder = step.hold - charge
        step.status = SETTLED
        step.charged = charge
        self._reserved -= step.hold
        self._settled += charge
        self._released += remainder
        return self._record("settle", step_id, charge, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the step's hold without charging anything."""
        step = self._require_reserved(step_id, "release")
        step.status = RELEASED
        self._reserved -= step.hold
        self._released += step.hold
        return self._record("release", step_id, Decimal("0.00"), step.hold)

    def _require_reserved(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise InvalidTransitionError(f"cannot {action} unreserved step {step_id!r}")
        if step.status != RESERVED:
            raise InvalidTransitionError(
                f"cannot {action} step {step_id!r} in state {step.status!r}"
            )
        return step

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal
    ) -> BalanceSnapshot:
        balance = self.snapshot()
        self._audit.append(
            AuditEntry(
                seq=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                balance=balance,
            )
        )
        return balance
