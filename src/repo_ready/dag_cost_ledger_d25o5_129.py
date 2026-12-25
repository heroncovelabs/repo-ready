"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` enforces a workflow budget cap
(``workflow_cap_usd``) across the steps of a workflow DAG:

* ``reserve`` places a hold for a step before it runs;
* ``settle`` records the step's actual charge and releases the unused
  remainder of its hold back to the available budget;
* ``release`` cancels a hold entirely when a step does not run.

Committed spend is ``reserved + settled`` and may never exceed the cap::

    available = cap - reserved - settled

All amounts are :class:`decimal.Decimal` rounded half-up to whole cents;
floats are rejected so results are exact and deterministic.  Every successful
operation appends an :class:`AuditEntry` with a monotonically increasing
sequence number and the resulting :class:`BalanceSnapshot`.  Only the Python
standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_RESERVED = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Raised for invalid amounts, over-budget holds and invalid transitions."""


def _money(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise LedgerError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise LedgerError(f"{name} must be finite")
    if number < 0:
        raise LedgerError(f"{name} must not be negative")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Ledger balances at one point in time, all in USD cents precision."""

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
    """One successful ledger operation.

    ``amount`` is the hold for ``reserve``, the actual charge for ``settle``
    and the cancelled hold for ``release``; ``released`` is the portion of the
    hold returned to the available budget.
    """

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot


@dataclass
class _Step:
    hold: Decimal
    state: str


class WorkflowCostLedger:
    """Track holds and settled charges for workflow steps against a budget cap."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _money("workflow_cap_usd", workflow_cap_usd)
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._steps: dict[str, _Step] = {}
        self._audit: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Audit entries in the order the operations were applied."""
        return tuple(self._audit)

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self._cap - self._reserved - self._settled,
        )

    def reserve(self, step_id: str, amount_usd: object) -> Decimal:
        """Place a hold for ``step_id``; return the hold rounded to cents."""
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        hold = _money("amount_usd", amount_usd)
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = _Step(hold=hold, state=_RESERVED)
        self._reserved += hold
        self._record("reserve", step_id, hold, Decimal("0.00"))
        return hold

    def settle(self, step_id: str, actual_usd: object) -> Decimal:
        """Charge ``actual_usd`` against the step's hold; return the released remainder."""
        step = self._open_step(step_id, "settle")
        actual = _money("actual_usd", actual_usd)
        if actual > step.hold:
            raise LedgerError(
                f"actual charge {actual} for step {step_id!r} exceeds its hold {step.hold}"
            )
        remainder = step.hold - actual
        step.state = _SETTLED
        self._reserved -= step.hold
        self._settled += actual
        self._released += remainder
        self._record("settle", step_id, actual, remainder)
        return remainder

    def release(self, step_id: str) -> Decimal:
        """Cancel the step's hold without charging it; return the released amount."""
        step = self._open_step(step_id, "release")
        step.state = _RELEASED
        self._reserved -= step.hold
        self._released += step.hold
        self._record("release", step_id, step.hold, step.hold)
        return step.hold

    def _open_step(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if step.state != _RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {step.state}")
        return step

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> None:
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                balance=self.snapshot(),
            )
        )
