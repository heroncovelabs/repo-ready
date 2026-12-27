"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Model
-----
A :class:`CostLedger` tracks one workflow budget cap.  Each step first takes a
reservation *hold* for its estimated cost, then is either *settled* with its
actual charge or *released* (its hold is returned in full).

Balances::

    reserved  = sum of open holds
    settled   = sum of actual charges
    available = cap - reserved - settled

Settlement rules
----------------
* ``actual < hold``: the remainder ``hold - actual`` is released (partial refund).
* ``actual == hold``: nothing is released.
* ``actual > hold``: the excess ``actual - hold`` is accepted only when the free
  budget covers it (``excess <= available``); otherwise the settlement is
  refused with :class:`OverBudgetError` and the ledger is left unchanged.

Reconciliation invariant (checked by :meth:`CostLedger.reconcile`)::

    total_holds + total_excess == total_settled + total_released + reserved

Amounts
-------
Amounts may be given as ``str``, ``int`` or :class:`decimal.Decimal`; floats
and booleans are rejected.  The sign is checked on the value as given, before
any rounding, so ``-0.004`` is refused rather than rounded to ``-0.00``.  Valid
amounts are then rounded half-up to whole cents.  Only the standard library is
used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Dict, List, Optional, Tuple, Union

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "CostLedger",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "to_cents",
]

CENT = Decimal("0.01")

AmountLike = Union[str, int, Decimal]


class LedgerError(ValueError):
    """Base class for ledger refusals."""


class OverBudgetError(LedgerError):
    """An operation would commit more than the workflow cap allows."""


class InvalidTransitionError(LedgerError):
    """An operation is not valid for the step's current state."""


def to_cents(value: AmountLike, field_name: str = "amount") -> Decimal:
    """Validate a money amount and round it half-up to whole cents.

    The sign is checked on the raw value before rounding.  Raises
    :class:`TypeError` for unsupported types (including ``float`` and ``bool``)
    and :class:`ValueError` for malformed, non-finite or negative values.
    """
    if isinstance(value, bool) or not isinstance(value, (str, int, Decimal)):
        raise TypeError(
            f"{field_name} must be str, int or Decimal, not {type(value).__name__}"
        )
    try:
        amount = value if isinstance(value, Decimal) else Decimal(value)
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{field_name} is not a valid decimal: {value!r}") from exc
    if not amount.is_finite():
        raise ValueError(f"{field_name} must be finite: {value!r}")
    if amount < 0:
        raise ValueError(f"{field_name} must not be negative: {value!r}")
    try:
        return amount.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation as exc:
        raise ValueError(f"{field_name} is too large: {value!r}") from exc


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances of a ledger."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> Dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger transition, in the order it happened."""

    seq: int
    action: str  # "reserve", "settle" or "release"
    step_id: str
    amount: Decimal
    excess: Decimal
    released: Decimal
    balance: BalanceSnapshot


class CostLedger:
    """Workflow budget ledger with per-step reservation holds."""

    def __init__(self, workflow_cap_usd: AmountLike) -> None:
        self._cap = to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._holds: Dict[str, Decimal] = {}
        self._status: Dict[str, str] = {}  # step_id -> reserved/settled/released
        self._total_holds = Decimal("0.00")
        self._total_excess = Decimal("0.00")
        self._total_settled = Decimal("0.00")
        self._total_released = Decimal("0.00")
        self._log: List[AuditEntry] = []

    # ------------------------------------------------------------------
    # Balances
    # ------------------------------------------------------------------
    @property
    def cap(self) -> Decimal:
        return self._cap

    @property
    def reserved(self) -> Decimal:
        return sum(self._holds.values(), Decimal("0.00"))

    @property
    def settled(self) -> Decimal:
        return self._total_settled

    @property
    def available(self) -> Decimal:
        return self._cap - self.reserved - self._total_settled

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self.reserved,
            settled=self._total_settled,
            available=self.available,
        )

    def step_status(self, step_id: str) -> Optional[str]:
        """Return ``reserved``, ``settled``, ``released`` or ``None`` if unknown."""
        return self._status.get(step_id)

    @property
    def audit_log(self) -> Tuple[AuditEntry, ...]:
        return tuple(self._log)

    # ------------------------------------------------------------------
    # Transitions
    # ------------------------------------------------------------------
    def reserve(self, step_id: str, amount: AmountLike) -> Decimal:
        """Place a hold for ``step_id``. Returns the rounded hold amount."""
        step_id = self._check_step_id(step_id)
        if step_id in self._status:
            raise InvalidTransitionError(
                f"step {step_id!r} already has a reservation ({self._status[step_id]})"
            )
        hold = to_cents(amount, "amount")
        if hold > self.available:
            raise OverBudgetError(
                f"hold {hold} for step {step_id!r} exceeds available {self.available}"
            )
        self._holds[step_id] = hold
        self._status[step_id] = "reserved"
        self._total_holds += hold
        self._record("reserve", step_id, hold, Decimal("0.00"), Decimal("0.00"))
        return hold

    def settle(self, step_id: str, actual: AmountLike) -> Decimal:
        """Settle an open hold with its actual charge.

        Returns the amount released back to the budget (zero when the charge
        equals or exceeds the hold).
        """
        step_id = self._open_step(step_id, "settle")
        charge = to_cents(actual, "actual")
        hold = self._holds[step_id]
        excess = max(charge - hold, Decimal("0.00"))
        released = max(hold - charge, Decimal("0.00"))
        # After settlement: reserved drops by hold, settled rises by charge, so
        # the new available equals the current available + hold - charge.
        if self.available + hold - charge < 0:
            raise OverBudgetError(
                f"charge {charge} for step {step_id!r} exceeds hold {hold} "
                f"by {excess}, more than the free budget {self.available}"
            )
        del self._holds[step_id]
        self._status[step_id] = "settled"
        self._total_settled += charge
        self._total_excess += excess
        self._total_released += released
        self._record("settle", step_id, charge, excess, released)
        return released

    def release(self, step_id: str) -> Decimal:
        """Release an open hold in full. Returns the released amount."""
        step_id = self._open_step(step_id, "release")
        hold = self._holds.pop(step_id)
        self._status[step_id] = "released"
        self._total_released += hold
        self._record("release", step_id, hold, Decimal("0.00"), hold)
        return hold

    # ------------------------------------------------------------------
    # Reconciliation
    # ------------------------------------------------------------------
    def reconcile(self) -> Dict[str, str]:
        """Check ``holds + excess == settled + released + reserved``.

        Returns the totals as strings. Raises :class:`LedgerError` on mismatch.
        """
        reserved = self.reserved
        left = self._total_holds + self._total_excess
        right = self._total_settled + self._total_released + reserved
        totals = {
            "holds": str(self._total_holds),
            "excess": str(self._total_excess),
            "settled": str(self._total_settled),
            "released": str(self._total_released),
            "reserved": str(reserved),
        }
        if left != right:
            raise LedgerError(f"ledger does not reconcile: {totals}")
        return totals

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _check_step_id(step_id: str) -> str:
        if not isinstance(step_id, str) or not step_id.strip():
            raise ValueError("step_id must be a non-empty string")
        return step_id

    def _open_step(self, step_id: str, action: str) -> str:
        step_id = self._check_step_id(step_id)
        if self._status.get(step_id) != "reserved":
            state = self._status.get(step_id, "unreserved")
            raise InvalidTransitionError(
                f"cannot {action} step {step_id!r}: it is {state}"
            )
        return step_id

    def _record(
        self,
        action: str,
        step_id: str,
        amount: Decimal,
        excess: Decimal,
        released: Decimal,
    ) -> None:
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                excess=excess,
                released=released,
                balance=self.snapshot(),
            )
        )
