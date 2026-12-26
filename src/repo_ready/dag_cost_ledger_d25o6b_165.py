"""Exact-Decimal cost ledger for multi-step workflows.

A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step runs
it places a reservation hold; when it finishes the hold is reconciled against
the actual charge.  Each step moves through one transition only::

    reserve(step)  ->  settle(step, actual)   # charge actual, release the rest
                   ->  release(step)          # cancel, release the whole hold

The ledger guarantees ``reserved + settled <= cap`` at all times, so a new
hold is refused when it would over-commit the budget.  Amounts are accepted
as :class:`decimal.Decimal`, ``int`` or ``str`` (floats are rejected), must
be finite and non-negative, and are rounded half-up to whole cents.

:meth:`WorkflowCostLedger.snapshot` returns the current balances and
:attr:`WorkflowCostLedger.audit_log` the ordered history of operations; both
are immutable and deterministic for a given sequence of calls.  Only the
Python standard library is used.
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


@dataclass(frozen=True)
class AuditEntry:
    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot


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
    """Track reservation holds and settled charges against a workflow cap."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._closed: set[str] = set()
        self._settled = _ZERO
        self._log: list[AuditEntry] = []

    def reserve(self, step_id: str, amount: Decimal | int | str) -> Decimal:
        """Place a hold for ``step_id``; return the rounded amount held."""
        hold = _to_cents("amount", amount)
        if step_id in self._holds or step_id in self._closed:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = hold
        self._record("reserve", step_id, hold, _ZERO)
        return hold

    def settle(self, step_id: str, actual_usd: Decimal | int | str) -> Decimal:
        """Charge the actual cost of ``step_id``; return the released remainder."""
        actual = _to_cents("actual_usd", actual_usd)
        hold = self._open_hold(step_id)
        if actual > hold:
            raise LedgerError(
                f"actual charge {actual} for step {step_id!r} exceeds its reservation {hold}"
            )
        released = hold - actual
        self._close(step_id)
        self._settled += actual
        self._record("settle", step_id, actual, released)
        return released

    def release(self, step_id: str) -> Decimal:
        """Cancel the hold for ``step_id`` without charging; return the amount released."""
        hold = self._open_hold(step_id)
        self._close(step_id)
        self._record("release", step_id, _ZERO, hold)
        return hold

    def snapshot(self) -> BalanceSnapshot:
        reserved = sum(self._holds.values(), _ZERO)
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=self._settled,
            available=self._cap - reserved - self._settled,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def _open_hold(self, step_id: str) -> Decimal:
        if step_id in self._closed:
            raise LedgerError(f"step {step_id!r} is already reconciled")
        if step_id not in self._holds:
            raise LedgerError(f"step {step_id!r} has no reservation")
        return self._holds[step_id]

    def _close(self, step_id: str) -> None:
        del self._holds[step_id]
        self._closed.add(step_id)

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> None:
        self._log.append(
            AuditEntry(
                sequence=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                balance=self.snapshot(),
            )
        )
