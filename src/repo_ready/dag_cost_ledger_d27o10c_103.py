"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a budget cap (``workflow_cap_usd``).  Each step reserves a hold
before it runs, and is later settled with its actual charge or released.

Model
-----
    available = cap - open_holds - settled

``reserve(step, hold)``
    Requires ``hold <= available``; opens a hold for the step.
``settle(step, charge)``
    Closes the step's hold.  If ``charge <= hold`` the remainder
    ``hold - charge`` is refunded (released).  If ``charge > hold`` the excess
    is accepted only when ``charge - hold <= available``; the excess is counted
    in the ledger's ``excess_total``.
``release(step)``
    Closes the step's hold without a charge; the whole hold is released.

Reconciliation invariant (checked by :meth:`DagCostLedger.reconcile`)::

    holds_total + excess_total == settled + released + open_holds

where ``holds_total`` is the sum of every hold ever reserved.

Rules
-----
* All amounts are :class:`decimal.Decimal` (``int`` and ``str`` are converted
  exactly; ``float`` is rejected).  Non-finite values are rejected.
* The sign of every amount is checked on the value as given, *before*
  rounding, so ``-0.004`` is refused rather than becoming ``-0.00``.
* Accepted amounts are rounded half-up to cents.
* Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, Dict, List, Optional, Tuple

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "DagCostLedger",
    "LedgerError",
    "to_cents",
]

CENT = Decimal("0.01")


class LedgerError(ValueError):
    """Raised for invalid amounts, over-budget requests and invalid transitions."""


def to_cents(value: Any, name: str = "amount") -> Decimal:
    """Convert ``value`` to an exact, non-negative cent amount.

    The sign is checked on the raw value before rounding.  ``bool`` and
    ``float`` inputs are refused.
    """
    if isinstance(value, bool) or isinstance(value, float):
        raise LedgerError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    if isinstance(value, Decimal):
        raw = value
    elif isinstance(value, (int, str)):
        try:
            raw = Decimal(value)
        except (InvalidOperation, ValueError) as exc:
            raise LedgerError(f"{name} is not a valid decimal: {value!r}") from exc
    else:
        raise LedgerError(f"{name} must be Decimal, int or str, not {type(value).__name__}")
    if not raw.is_finite():
        raise LedgerError(f"{name} must be finite: {value!r}")
    if raw < 0:
        raise LedgerError(f"{name} must not be negative: {value!r}")
    return raw.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balance state at one point in time (all values are cent-exact Decimals)."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One ordered ledger event."""

    seq: int
    action: str
    step_id: str
    amount: Decimal
    detail: Optional[str] = None


@dataclass
class _Hold:
    amount: Decimal
    state: str  # "open", "settled" or "released"


class DagCostLedger:
    """Budget ledger for one workflow."""

    def __init__(self, workflow_id: str, workflow_cap_usd: Any) -> None:
        if not isinstance(workflow_id, str) or not workflow_id:
            raise LedgerError("workflow_id must be a non-empty string")
        self.workflow_id = workflow_id
        self.workflow_cap_usd = to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._holds: Dict[str, _Hold] = {}
        self._order: List[str] = []
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._holds_total = Decimal("0.00")
        self._excess_total = Decimal("0.00")
        self._audit: List[AuditEntry] = []

    # ------------------------------------------------------------------ helpers
    def _open_holds(self) -> Decimal:
        total = Decimal("0.00")
        for step_id in self._order:
            hold = self._holds[step_id]
            if hold.state == "open":
                total += hold.amount
        return total

    def _available(self) -> Decimal:
        return self.workflow_cap_usd - self._open_holds() - self._settled

    def _log(self, action: str, step_id: str, amount: Decimal, detail: Optional[str] = None) -> None:
        self._audit.append(AuditEntry(len(self._audit) + 1, action, step_id, amount, detail))

    @staticmethod
    def _check_step_id(step_id: Any) -> str:
        if not isinstance(step_id, str) or not step_id:
            raise LedgerError("step_id must be a non-empty string")
        return step_id

    def _open_hold(self, step_id: str, action: str) -> _Hold:
        hold = self._holds.get(step_id)
        if hold is None:
            raise LedgerError(f"{action}: step {step_id!r} has no reservation")
        if hold.state != "open":
            raise LedgerError(f"{action}: step {step_id!r} already {hold.state}")
        return hold

    # ---------------------------------------------------------------- mutators
    def reserve(self, step_id: Any, hold_usd: Any) -> BalanceSnapshot:
        """Open a hold for ``step_id``; refused if it exceeds the free budget."""
        step_id = self._check_step_id(step_id)
        amount = to_cents(hold_usd, "hold_usd")
        if step_id in self._holds:
            raise LedgerError(f"reserve: duplicate reservation for step {step_id!r}")
        available = self._available()
        if amount > available:
            raise LedgerError(
                f"reserve: hold {amount} for step {step_id!r} exceeds available {available}"
            )
        self._holds[step_id] = _Hold(amount, "open")
        self._order.append(step_id)
        self._holds_total += amount
        self._log("reserve", step_id, amount)
        return self.snapshot()

    def settle(self, step_id: Any, charge_usd: Any) -> BalanceSnapshot:
        """Close ``step_id``'s hold with its actual charge.

        A charge above the hold is accepted only if the excess fits in the
        available budget; otherwise it is refused and nothing changes.
        """
        step_id = self._check_step_id(step_id)
        charge = to_cents(charge_usd, "charge_usd")
        hold = self._open_hold(step_id, "settle")
        if charge <= hold.amount:
            refund = hold.amount - charge
            self._released += refund
            self._log("settle", step_id, charge, f"refund={refund}")
        else:
            excess = charge - hold.amount
            available = self._available()
            if excess > available:
                raise LedgerError(
                    f"settle: excess {excess} for step {step_id!r} exceeds available {available}"
                )
            self._excess_total += excess
            self._log("settle", step_id, charge, f"excess={excess}")
        self._settled += charge
        hold.state = "settled"
        return self.snapshot()

    def release(self, step_id: Any) -> BalanceSnapshot:
        """Cancel ``step_id``'s hold, releasing the whole amount."""
        step_id = self._check_step_id(step_id)
        hold = self._open_hold(step_id, "release")
        self._released += hold.amount
        hold.state = "released"
        self._log("release", step_id, hold.amount)
        return self.snapshot()

    # ------------------------------------------------------------------ queries
    def snapshot(self) -> BalanceSnapshot:
        reserved = self._open_holds()
        return BalanceSnapshot(
            cap=self.workflow_cap_usd,
            reserved=reserved,
            settled=self._settled,
            available=self.workflow_cap_usd - reserved - self._settled,
        )

    def audit_log(self) -> Tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step_state(self, step_id: str) -> Optional[str]:
        hold = self._holds.get(step_id)
        return None if hold is None else hold.state

    def reconcile(self) -> bool:
        """Return True when holds + excess == settled + released + open holds."""
        left = self._holds_total + self._excess_total
        right = self._settled + self._released + self._open_holds()
        return left == right
