"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step runs
it places a *reservation hold* against the cap; when it finishes the hold is
*settled* at the actual charge and any unused remainder is *released* back to
the available budget.  A step that never runs can be cancelled, releasing its
whole hold.

Each step moves through ``reserved -> settled`` or ``reserved -> released``;
any other transition raises :class:`LedgerError`.  Balances always satisfy::

    available = cap - reserved - settled

All amounts are :class:`decimal.Decimal`, quantized half-up to whole cents.
Floats and booleans are rejected so every result is exact and deterministic.
Every successful operation appends an :class:`AuditEntry` carrying the
post-operation :class:`BalanceSnapshot`.  Only the Python standard library is
used.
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
    """Raised for invalid amounts, over-budget holds, or invalid transitions."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time ledger balances, all in whole cents."""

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
    """One ledger operation, numbered in the order it was applied."""

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot


def _to_cents(value: object, name: str) -> Decimal:
    if isinstance(value, (bool, float)) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"{name} must be a Decimal, int, or str, got {type(value).__name__}")
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise LedgerError(f"{name} is not a valid amount: {value!r}") from exc
    if not amount.is_finite():
        raise LedgerError(f"{name} must be finite: {value!r}")
    if amount < 0:
        raise LedgerError(f"{name} must not be negative: {value!r}")
    return amount.quantize(_CENTS, rounding=ROUND_HALF_UP)


class WorkflowCostLedger:
    """Track holds, settled charges, and released remainders against a cap."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, Decimal] = {}
        self._charges: dict[str, Decimal] = {}
        self._states: dict[str, str] = {}
        self._audit: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def snapshot(self) -> BalanceSnapshot:
        reserved = sum(
            (self._holds[step] for step, state in self._states.items() if state == _RESERVED),
            Decimal("0.00"),
        )
        settled = sum(self._charges.values(), Decimal("0.00"))
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            available=self._cap - reserved - settled,
        )

    def reserve(self, step_id: str, amount_usd: object) -> BalanceSnapshot:
        """Place a hold for ``step_id``; refuse duplicates and over-commitment."""
        amount = _to_cents(amount_usd, "amount_usd")
        if step_id in self._states:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if amount > available:
            raise LedgerError(
                f"reserving {amount} for step {step_id!r} exceeds available budget {available}"
            )
        self._holds[step_id] = amount
        self._states[step_id] = _RESERVED
        return self._record("reserve", step_id, amount, Decimal("0.00"))

    def settle(self, step_id: str, actual_usd: object) -> BalanceSnapshot:
        """Charge ``actual_usd`` against the hold and release the remainder."""
        actual = _to_cents(actual_usd, "actual_usd")
        hold = self._require_reserved(step_id, "settle")
        if actual > hold:
            raise LedgerError(
                f"actual charge {actual} for step {step_id!r} exceeds its hold {hold}"
            )
        self._charges[step_id] = actual
        self._states[step_id] = _SETTLED
        return self._record("settle", step_id, actual, hold - actual)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel ``step_id`` without charge, releasing its whole hold."""
        hold = self._require_reserved(step_id, "release")
        self._states[step_id] = _RELEASED
        return self._record("release", step_id, Decimal("0.00"), hold)

    def _require_reserved(self, step_id: str, action: str) -> Decimal:
        state = self._states.get(step_id)
        if state is None:
            raise LedgerError(f"cannot {action} unreserved step {step_id!r}")
        if state != _RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {state}")
        return self._holds[step_id]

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
