"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Pure standard library.  :class:`WorkflowCostLedger` tracks a workflow budget
cap (``workflow_cap_usd``) and, per step, a reservation hold.  Lifecycle of a
step::

    reserve(step, amount) -> "reserved"
    settle(step, actual)  -> "settled"   (hold released: hold - actual returned)
    release(step)         -> "released"  (whole hold returned)

Rules:

- All money is :class:`decimal.Decimal` quantized to whole cents with
  ``ROUND_HALF_UP``.  ``float`` inputs are refused because they are inexact.
  Accepted inputs are ``Decimal``, ``int`` and numeric ``str``.
- Amounts must be finite and non-negative; the cap may be zero.
- Holds plus settled charges may never exceed the cap.
- A step can be reserved once only; settling or releasing requires an open
  reservation; the settled charge may not exceed the hold.

:meth:`WorkflowCostLedger.snapshot` returns ``cap``, ``reserved`` (open holds),
``settled`` (actual charges) and ``available`` (cap - reserved - settled).
:meth:`WorkflowCostLedger.audit_log` returns the ordered audit entries.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "LedgerError",
    "WorkflowCostLedger",
]

CENT = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Raised for malformed inputs and invalid state transitions."""


class BudgetExceededError(LedgerError):
    """Raised when an operation would take committed spend past the cap."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Ledger balances in USD, each quantized to cents."""

    cap_usd: Decimal
    reserved_usd: Decimal
    settled_usd: Decimal
    available_usd: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One ledger event; ``sequence`` starts at 1 and increases by 1."""

    sequence: int
    action: str
    step_id: str
    amount_usd: Decimal


def _money(value: object, field: str) -> Decimal:
    if isinstance(value, (bool, float)) or value is None:
        raise LedgerError(f"{field} must be a Decimal, int or str, got {value!r}")
    if isinstance(value, Decimal):
        raw = value
    elif isinstance(value, int):
        raw = Decimal(value)
    elif isinstance(value, str):
        try:
            raw = Decimal(value.strip())
        except InvalidOperation:
            raise LedgerError(f"{field} is not a valid amount: {value!r}") from None
    else:
        raise LedgerError(f"{field} must be a Decimal, int or str, got {value!r}")
    if not raw.is_finite():
        raise LedgerError(f"{field} must be finite, got {value!r}")
    if raw < 0:
        raise LedgerError(f"{field} must not be negative, got {value!r}")
    try:
        return raw.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation:
        raise LedgerError(f"{field} is too large: {value!r}") from None


def _step_id(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LedgerError(f"step_id must be a non-empty string, got {value!r}")
    return value.strip()


class WorkflowCostLedger:
    """Budget ledger with per-step reservation holds for one workflow."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _money(workflow_cap_usd, "workflow_cap_usd")
        self._holds: dict[str, Decimal] = {}
        self._status: dict[str, str] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._log: list[AuditEntry] = []

    def _record(self, action: str, step_id: str, amount: Decimal) -> None:
        self._log.append(AuditEntry(len(self._log) + 1, action, step_id, amount))

    def reserve(self, step_id: object, amount_usd: object) -> Decimal:
        """Place a hold of ``amount_usd`` for a new step and return it."""
        sid = _step_id(step_id)
        amount = _money(amount_usd, "amount_usd")
        if sid in self._status:
            raise LedgerError(f"duplicate reservation for step {sid!r}")
        if self._reserved + self._settled + amount > self._cap:
            raise BudgetExceededError(
                f"reserving {amount} for {sid!r} exceeds cap {self._cap}"
            )
        self._holds[sid] = amount
        self._status[sid] = "reserved"
        self._reserved += amount
        self._record("reserve", sid, amount)
        return amount

    def settle(self, step_id: object, actual_usd: object) -> Decimal:
        """Charge ``actual_usd`` against an open hold; return the refunded remainder."""
        sid = _step_id(step_id)
        actual = _money(actual_usd, "actual_usd")
        if self._status.get(sid) != "reserved":
            raise LedgerError(f"step {sid!r} has no open reservation to settle")
        hold = self._holds[sid]
        if actual > hold:
            raise BudgetExceededError(
                f"actual {actual} for {sid!r} exceeds its reservation {hold}"
            )
        remainder = hold - actual
        del self._holds[sid]
        self._status[sid] = "settled"
        self._reserved -= hold
        self._settled += actual
        self._record("settle", sid, actual)
        if remainder > 0:
            self._record("refund", sid, remainder)
        return remainder

    def release(self, step_id: object) -> Decimal:
        """Cancel an open hold without charging; return the released amount."""
        sid = _step_id(step_id)
        if self._status.get(sid) != "reserved":
            raise LedgerError(f"step {sid!r} has no open reservation to release")
        hold = self._holds.pop(sid)
        self._status[sid] = "released"
        self._reserved -= hold
        self._record("release", sid, hold)
        return hold

    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        available = self._cap - self._reserved - self._settled
        return BalanceSnapshot(
            cap_usd=self._cap,
            reserved_usd=self._reserved,
            settled_usd=self._settled,
            available_usd=available,
        )

    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Return all audit entries in the order they happened."""
        return tuple(self._log)
