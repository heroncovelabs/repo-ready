"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step runs
it places a reservation hold; when it finishes the hold is settled against
the actual charge and any unused remainder is released back to the budget.
A hold can also be released in full when a step is cancelled.

Each step moves through exactly one transition::

    reserved -> settled    (actual charge <= hold, remainder released)
    reserved -> released   (whole hold returned)

Balances always satisfy::

    available = cap - reserved - settled

All amounts are :class:`decimal.Decimal` values rounded half-up to cents;
floats are rejected so results are exact and deterministic.  Every successful
operation appends an :class:`AuditEntry` carrying a monotonically increasing
sequence number and the balance snapshot taken right after the operation.
Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "StepHold",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")

RESERVED = "reserved"
SETTLED = "settled"
RELEASED = "released"


class LedgerError(ValueError):
    """Raised when an operation would violate the ledger's invariants."""


def _to_cents(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise LedgerError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise LedgerError(f"{name} must be finite, got {value!r}")
    if number < 0:
        raise LedgerError(f"{name} must not be negative, got {value!r}")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    cap: Decimal
    reserved: Decimal
    settled: Decimal
    released: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "released": str(self.released),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class StepHold:
    step_id: str
    hold: Decimal
    status: str = RESERVED
    settled: Decimal = Decimal("0.00")
    released: Decimal = Decimal("0.00")


@dataclass(frozen=True)
class AuditEntry:
    sequence: int
    action: str
    step_id: str
    amount: Decimal
    balance: BalanceSnapshot


class WorkflowCostLedger:
    """Track a workflow budget cap, step holds, settled charges and releases."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, StepHold] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    @property
    def available(self) -> Decimal:
        return self._cap - self._reserved - self._settled

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self.available,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step(self, step_id: str) -> StepHold:
        try:
            return self._steps[step_id]
        except KeyError:
            raise LedgerError(f"step {step_id!r} has no reservation") from None

    def reserve(self, step_id: str, amount: object) -> AuditEntry:
        """Place a hold for ``step_id``; refuse duplicates and over-commitment."""
        hold = _to_cents("amount", amount)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        if hold > self.available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available {self.available}"
            )
        self._steps[step_id] = StepHold(step_id=step_id, hold=hold)
        self._reserved += hold
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: object) -> AuditEntry:
        """Charge ``actual`` against the step's hold and release the remainder.

        Returns the ``settle`` entry; a non-zero remainder is logged as a
        following ``release`` entry.
        """
        charge = _to_cents("actual", actual)
        current = self._open_hold(step_id)
        if charge > current.hold:
            raise LedgerError(
                f"actual {charge} for step {step_id!r} exceeds its hold {current.hold}"
            )
        remainder = current.hold - charge
        self._steps[step_id] = StepHold(
            step_id=step_id, hold=current.hold, status=SETTLED, settled=charge, released=remainder
        )
        self._reserved -= current.hold
        self._settled += charge
        self._released += remainder
        entry = self._record("settle", step_id, charge)
        if remainder:
            self._record("release", step_id, remainder)
        return entry

    def release(self, step_id: str) -> AuditEntry:
        """Cancel the step's hold, returning the whole amount to the budget."""
        current = self._open_hold(step_id)
        self._steps[step_id] = StepHold(
            step_id=step_id, hold=current.hold, status=RELEASED, released=current.hold
        )
        self._reserved -= current.hold
        self._released += current.hold
        return self._record("release", step_id, current.hold)

    def _open_hold(self, step_id: str) -> StepHold:
        current = self.step(step_id)
        if current.status != RESERVED:
            raise LedgerError(f"step {step_id!r} is already {current.status}")
        return current

    def _record(self, action: str, step_id: str, amount: Decimal) -> AuditEntry:
        entry = AuditEntry(
            sequence=len(self._audit) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            balance=self.snapshot(),
        )
        self._audit.append(entry)
        return entry
