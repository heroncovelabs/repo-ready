"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a fixed budget, ``workflow_cap_usd``.  Before a step runs it
places a *reservation hold* for its worst-case cost; the hold counts against
the cap so concurrent steps can never over-commit the budget.  When the step
finishes it is *settled* with its actual charge, which must not exceed the
hold; the unused remainder is released back to the available balance.  A step
that never runs can have its whole hold released instead.

Each step moves through exactly one transition::

    reserved -> settled
    reserved -> released

Balances are always reconciled as::

    available = cap - reserved - settled

All arithmetic uses :class:`decimal.Decimal`; floats are rejected and every
amount is rounded half-up to whole cents.  Every successful operation appends
an entry to an ordered audit log carrying the balance snapshot taken right
after it.  Only the Python standard library is used.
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
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Raised when an operation would violate the ledger's invariants."""


@dataclass(frozen=True)
class BalanceSnapshot:
    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot


@dataclass
class _Step:
    held: Decimal
    state: str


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


class WorkflowCostLedger:
    """Budget ledger tracking reservation holds and settled charges per step."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._log: list[AuditEntry] = []

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self._cap - self._reserved - self._settled,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold of ``amount`` for ``step_id`` against the workflow cap."""
        hold = _to_cents("amount", amount)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = _Step(held=hold, state="reserved")
        self._reserved += hold
        return self._record("reserve", step_id, hold, _ZERO)

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Charge ``actual`` to ``step_id`` and release the rest of its hold."""
        charge = _to_cents("actual", actual)
        step = self._open_step(step_id, "settle")
        if charge > step.held:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its reservation {step.held}"
            )
        remainder = step.held - charge
        step.state = "settled"
        self._reserved -= step.held
        self._settled += charge
        return self._record("settle", step_id, charge, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel ``step_id`` without charge, releasing its whole hold."""
        step = self._open_step(step_id, "release")
        step.state = "released"
        self._reserved -= step.held
        return self._record("release", step_id, _ZERO, step.held)

    def _open_step(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if step.state != "reserved":
            raise LedgerError(f"cannot {action} step {step_id!r}: already {step.state}")
        return step

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal
    ) -> BalanceSnapshot:
        balance = self.snapshot()
        self._log.append(
            AuditEntry(
                sequence=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                balance=balance,
            )
        )
        return balance
