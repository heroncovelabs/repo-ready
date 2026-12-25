"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step runs
it places a *reservation hold* for its estimated cost; when it finishes the
hold is *settled* against the actual charge and any unused remainder is
*released* back to the workflow.  A hold may also be released outright when a
step is cancelled.  Each step moves through::

    reserved -> settled
    reserved -> released

Any other transition (reserving a step twice, settling an unreserved or
already closed step, settling above the hold) raises :class:`LedgerError`.

Accounting identity, maintained after every operation::

    available = cap - reserved - settled

All amounts are :class:`decimal.Decimal` rounded half-up to cents; floats are
rejected so results are exact and deterministic.  Every successful operation
appends an :class:`AuditEntry` with a monotonically increasing sequence number
and the resulting :class:`BalanceSnapshot`.  Only the standard library is used.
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

    def to_dict(self) -> dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    seq: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot

    def to_dict(self) -> dict[str, object]:
        return {
            "seq": self.seq,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "released": str(self.released),
            "balance": self.balance.to_dict(),
        }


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


def _check_step_id(step_id: object) -> str:
    if not isinstance(step_id, str) or not step_id:
        raise LedgerError(f"step_id must be a non-empty string, got {step_id!r}")
    return step_id


class WorkflowCostLedger:
    """Budget ledger for one workflow run."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._charges: dict[str, Decimal] = {}
        self._closed: set[str] = set()
        self._released = _ZERO
        self._audit: list[AuditEntry] = []

    @property
    def released(self) -> Decimal:
        """Total amount returned to the budget by settlements and releases."""
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def snapshot(self) -> BalanceSnapshot:
        reserved = sum(self._holds.values(), _ZERO)
        settled = sum(self._charges.values(), _ZERO)
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            available=self._cap - reserved - settled,
        )

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold of ``amount`` for ``step_id``."""
        step_id = _check_step_id(step_id)
        hold = _to_cents("amount", amount)
        if step_id in self._holds or step_id in self._closed:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = hold
        return self._record("reserve", step_id, hold, _ZERO)

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Charge ``actual`` against the hold and release the remainder."""
        step_id = _check_step_id(step_id)
        charge = _to_cents("actual", actual)
        hold = self._open_hold(step_id, "settle")
        if charge > hold:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its hold {hold}"
            )
        remainder = hold - charge
        self._close(step_id, remainder)
        self._charges[step_id] = charge
        return self._record("settle", step_id, charge, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the hold for ``step_id`` and return it to the budget."""
        step_id = _check_step_id(step_id)
        hold = self._open_hold(step_id, "release")
        self._close(step_id, hold)
        return self._record("release", step_id, _ZERO, hold)

    def _open_hold(self, step_id: str, action: str) -> Decimal:
        if step_id in self._closed:
            raise LedgerError(f"cannot {action} step {step_id!r}: it is already closed")
        if step_id not in self._holds:
            raise LedgerError(f"cannot {action} step {step_id!r}: it has no reservation")
        return self._holds[step_id]

    def _close(self, step_id: str, remainder: Decimal) -> None:
        del self._holds[step_id]
        self._closed.add(step_id)
        self._released += remainder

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
