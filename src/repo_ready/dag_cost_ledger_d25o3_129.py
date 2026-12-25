"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` enforces a workflow budget cap
(``workflow_cap_usd``).  Before a step runs it *reserves* a hold against the
cap; when the step finishes the hold is *settled* with the actual charge and
any unused remainder is released back to the available budget.  A hold may
also be *released* outright if the step never runs.

Each step moves through a strict lifecycle::

    (new) --reserve--> reserved --settle--> settled
                               \\--release--> released

Invariant: ``reserved + settled + available == cap`` and ``available >= 0``.

All money is :class:`decimal.Decimal`; floats are rejected and every amount is
rounded half-up to whole cents, so balances are exact and deterministic.
Every successful operation appends an :class:`AuditEntry` to an ordered log.
Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "WorkflowCostLedger",
    "to_cents",
]

_CENTS = Decimal("0.01")
_RESERVED = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Raised when an operation would violate the ledger's rules."""


def to_cents(name: str, value: object) -> Decimal:
    """Convert *value* to a non-negative Decimal rounded half-up to cents."""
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
    """Point-in-time ledger balances, all in cents."""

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
    """One ledger operation and the balances immediately after it.

    ``amount`` is the hold for ``reserve``, the actual charge for ``settle``
    and the released hold for ``release``; ``released`` is the amount returned
    to the available budget.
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
    charge: Decimal = Decimal("0.00")


class WorkflowCostLedger:
    """Track reservation holds and settled charges against a workflow cap."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._audit: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def snapshot(self) -> BalanceSnapshot:
        reserved = sum(
            (s.hold for s in self._steps.values() if s.state == _RESERVED), Decimal("0.00")
        )
        settled = sum(
            (s.charge for s in self._steps.values() if s.state == _SETTLED), Decimal("0.00")
        )
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            available=self._cap - reserved - settled,
        )

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold of *amount* for *step_id*; refuse if it exceeds the budget."""
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        hold = to_cents("amount", amount)
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = _Step(hold=hold, state=_RESERVED)
        return self._record("reserve", step_id, hold, Decimal("0.00"))

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Charge *actual* against the step's hold and release the remainder."""
        step = self._require_reserved(step_id, "settle")
        charge = to_cents("actual", actual)
        if charge > step.hold:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its hold {step.hold}"
            )
        step.state = _SETTLED
        step.charge = charge
        return self._record("settle", step_id, charge, step.hold - charge)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the step's hold without charging anything."""
        step = self._require_reserved(step_id, "release")
        step.state = _RELEASED
        return self._record("release", step_id, step.hold, step.hold)

    def _require_reserved(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} unreserved step {step_id!r}")
        if step.state != _RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r} in state {step.state!r}")
        return step

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal
    ) -> BalanceSnapshot:
        balance = self.snapshot()
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                balance=balance,
            )
        )
        return balance
