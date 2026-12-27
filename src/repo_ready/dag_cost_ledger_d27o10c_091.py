"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` owns one workflow budget cap.  Each step first
reserves a hold, then is either settled with its actual charge or released.

Rules
-----
* Amounts are :class:`decimal.Decimal` (``int`` and ``str`` are accepted and
  converted exactly; ``float`` and non-finite values are rejected).
* The sign is checked on the value as given, *before* rounding.  Anything
  below zero is refused even if it would round to ``0.00``.
* Accepted amounts are rounded half-up to cents.
* ``reserve`` refuses a hold that would push open holds plus settled charges
  past ``workflow_cap_usd``.
* ``settle`` with a charge at or below the hold releases the remainder
  (partial refund).  A charge above the hold is accepted only when the free
  budget (cap minus other open holds minus settled charges) covers the excess;
  otherwise it is refused.  The excess is counted separately so that::

      holds + excess == settled + released + still_on_hold

  holds exactly for every sequence of accepted operations.
* Invalid transitions (duplicate reservation, settling or releasing an unknown
  or already-closed step, negative amounts) raise :class:`LedgerError`.

Snapshots and audit entries carry no timestamps, so identical operation
sequences produce identical output.  Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation, localcontext
from typing import Union

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "Reconciliation",
    "WorkflowCostLedger",
]

CENT = Decimal("0.01")
_CTX_PREC = 80

AmountLike = Union[Decimal, int, str]


class LedgerError(ValueError):
    """Raised for invalid amounts, over-budget operations and invalid transitions."""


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
    seq: int
    action: str
    step_id: str
    amount: Decimal
    reserved_after: Decimal
    settled_after: Decimal
    available_after: Decimal


@dataclass(frozen=True)
class Reconciliation:
    holds: Decimal
    excess: Decimal
    settled: Decimal
    released: Decimal
    still_on_hold: Decimal

    @property
    def ok(self) -> bool:
        return self.holds + self.excess == self.settled + self.released + self.still_on_hold


def _to_cents(value: AmountLike, field: str) -> Decimal:
    """Validate sign on the raw value, then round half-up to cents."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"{field} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        raw = value if isinstance(value, Decimal) else Decimal(value)
    except (InvalidOperation, ValueError) as exc:
        raise LedgerError(f"{field} is not a valid decimal: {value!r}") from exc
    if not raw.is_finite():
        raise LedgerError(f"{field} must be finite")
    if raw < 0:  # sign of the unrounded value
        raise LedgerError(f"{field} must not be negative: {value!r}")
    with localcontext() as ctx:
        ctx.prec = _CTX_PREC
        return raw.quantize(CENT, rounding=ROUND_HALF_UP)


def _step_id(step_id: object) -> str:
    if not isinstance(step_id, str) or not step_id.strip():
        raise LedgerError("step_id must be a non-empty string")
    return step_id


class WorkflowCostLedger:
    """Budget ledger with per-step holds, settlements and releases."""

    def __init__(self, workflow_cap_usd: AmountLike) -> None:
        self._cap = _to_cents(workflow_cap_usd, "workflow_cap_usd")
        # step_id -> state ("reserved" | "settled" | "released")
        self._state: dict[str, str] = {}
        self._hold: dict[str, Decimal] = {}
        self._excess_total = Decimal("0.00")
        self._released_total = Decimal("0.00")
        self._settled_total = Decimal("0.00")
        self._holds_total = Decimal("0.00")
        self._reserved_total = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    # ----------------------------------------------------------------- state
    @property
    def workflow_cap_usd(self) -> Decimal:
        return self._cap

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved_total,
            settled=self._settled_total,
            available=self._cap - self._reserved_total - self._settled_total,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def state_of(self, step_id: str) -> str | None:
        return self._state.get(step_id)

    def reconcile(self) -> Reconciliation:
        return Reconciliation(
            holds=self._holds_total,
            excess=self._excess_total,
            settled=self._settled_total,
            released=self._released_total,
            still_on_hold=self._reserved_total,
        )

    # ------------------------------------------------------------ operations
    def reserve(self, step_id: str, hold: AmountLike) -> BalanceSnapshot:
        step_id = _step_id(step_id)
        amount = _to_cents(hold, "hold")
        if step_id in self._state:
            raise LedgerError(f"step {step_id!r} already reserved ({self._state[step_id]})")
        free = self._cap - self._reserved_total - self._settled_total
        if amount > free:
            raise LedgerError(
                f"hold {amount} for step {step_id!r} exceeds available {free}"
            )
        self._state[step_id] = "reserved"
        self._hold[step_id] = amount
        self._holds_total += amount
        self._reserved_total += amount
        return self._record("reserve", step_id, amount)

    def settle(self, step_id: str, charge: AmountLike) -> BalanceSnapshot:
        step_id = _step_id(step_id)
        actual = _to_cents(charge, "charge")
        self._require_state(step_id, "settle", "reserved")
        hold = self._hold[step_id]
        excess = Decimal("0.00")
        released = Decimal("0.00")
        if actual > hold:
            excess = actual - hold
            free = self._cap - self._reserved_total - self._settled_total
            if excess > free:
                raise LedgerError(
                    f"charge {actual} for step {step_id!r} exceeds hold {hold} by {excess}, "
                    f"but only {free} is free"
                )
        else:
            released = hold - actual
        self._reserved_total -= hold
        self._settled_total += actual
        self._released_total += released
        self._excess_total += excess
        self._state[step_id] = "settled"
        return self._record("settle", step_id, actual)

    def release(self, step_id: str) -> BalanceSnapshot:
        step_id = _step_id(step_id)
        self._require_state(step_id, "release", "reserved")
        hold = self._hold[step_id]
        self._reserved_total -= hold
        self._released_total += hold
        self._state[step_id] = "released"
        return self._record("release", step_id, hold)

    # --------------------------------------------------------------- helpers
    def _require_state(self, step_id: str, action: str, expected: str) -> None:
        state = self._state.get(step_id)
        if state is None:
            raise LedgerError(f"cannot {action} unknown step {step_id!r}")
        if state != expected:
            raise LedgerError(f"cannot {action} step {step_id!r}: it is {state}")

    def _record(self, action: str, step_id: str, amount: Decimal) -> BalanceSnapshot:
        snap = self.snapshot()
        self._audit.append(
            AuditEntry(
                seq=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                reserved_after=snap.reserved,
                settled_after=snap.settled,
                available_after=snap.available,
            )
        )
        return snap
