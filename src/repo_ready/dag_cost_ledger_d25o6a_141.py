"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step runs,
the ledger places a *reservation hold* for its estimated cost.  When the step
finishes, the hold is *settled* against the actual charge and any unused
remainder is *released* back to the available balance.  A hold can also be
released in full without a charge (for example when a step is skipped).

Each step moves through exactly one of these transitions::

    reserve -> settle
    reserve -> release

Invariants enforced on every operation:

* ``reserved + settled <= cap`` -- the workflow is never over-committed;
* amounts are non-negative and quantized half-up to whole cents;
* a step can be reserved only once, and only a step with an open hold can be
  settled or released;
* a settlement may not exceed its hold (the hold is the committed ceiling).

All money is :class:`decimal.Decimal`; floats are rejected so results are
exact and deterministic.  Every successful operation appends an
:class:`AuditEntry` with a monotonically increasing sequence number and the
resulting :class:`BalanceSnapshot`.  Only the Python standard library is used.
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
    """Raised when an operation would violate a ledger invariant."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances of a workflow ledger."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    released: Decimal
    available: Decimal

    def to_dict(self) -> dict[str, str]:
        """Return the balances as fixed-point strings in a stable key order."""
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "released": str(self.released),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger operation and the balances after it."""

    seq: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    snapshot: BalanceSnapshot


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
    """Track reservation holds and settled charges against a workflow cap."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._closed: set[str] = set()
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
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

    def reserve(self, step_id: str, amount_usd: object) -> BalanceSnapshot:
        """Place a hold of ``amount_usd`` for a step that has not been reserved."""
        step_id = _check_step_id(step_id)
        amount = _to_cents("amount_usd", amount_usd)
        if step_id in self._holds or step_id in self._closed:
            raise LedgerError(f"step {step_id!r} has already been reserved")
        available = self.snapshot().available
        if amount > available:
            raise LedgerError(
                f"reserving {amount} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = amount
        self._reserved += amount
        return self._record("reserve", step_id, amount, _ZERO)

    def settle(self, step_id: str, actual_usd: object) -> BalanceSnapshot:
        """Charge ``actual_usd`` against a step's hold and release the remainder."""
        step_id = _check_step_id(step_id)
        actual = _to_cents("actual_usd", actual_usd)
        hold = self._open_hold(step_id, "settle")
        if actual > hold:
            raise LedgerError(
                f"settlement {actual} for step {step_id!r} exceeds its hold of {hold}"
            )
        remainder = hold - actual
        self._close(step_id, hold)
        self._settled += actual
        self._released += remainder
        return self._record("settle", step_id, actual, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Release a step's entire hold without charging it."""
        step_id = _check_step_id(step_id)
        hold = self._open_hold(step_id, "release")
        self._close(step_id, hold)
        self._released += hold
        return self._record("release", step_id, _ZERO, hold)

    def _open_hold(self, step_id: str, action: str) -> Decimal:
        if step_id not in self._holds:
            state = "already closed" if step_id in self._closed else "not reserved"
            raise LedgerError(f"cannot {action} step {step_id!r}: {state}")
        return self._holds[step_id]

    def _close(self, step_id: str, hold: Decimal) -> None:
        del self._holds[step_id]
        self._closed.add(step_id)
        self._reserved -= hold

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal
    ) -> BalanceSnapshot:
        snapshot = self.snapshot()
        self._audit.append(
            AuditEntry(
                seq=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                snapshot=snapshot,
            )
        )
        return snapshot
