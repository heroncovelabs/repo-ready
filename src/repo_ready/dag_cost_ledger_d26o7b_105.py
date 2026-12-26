"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a budget cap. Each step reserves (holds) an amount before it
runs, then is settled with its actual charge or released.

Model
-----
Let ``holds`` be the sum of every reservation ever made, ``excess`` the sum of
charges above their hold, ``settled`` the sum of all charges, ``released`` the
sum of unused hold remainders (including fully released holds), and ``open``
the sum of holds that are still unsettled.  The reconciliation invariant is::

    holds + excess = settled + released + open

Rules
-----
* ``reserved + settled <= cap`` at all times; a reservation that would exceed
  the cap is refused.
* Settling a step with a charge at or below its hold consumes the charge and
  releases the remainder.
* Settling a step with a charge above its hold is accepted only when the
  excess fits in the free budget (``cap - reserved - settled``, measured before
  the settlement).  The excess is recorded in ``excess`` so the invariant holds.
* Amounts are :class:`decimal.Decimal` (``int`` and ``str`` are converted);
  floats are rejected.  Every amount is rounded half-up to whole cents.
* Negative amounts, duplicate step reservations, and transitions on steps that
  are not open (settle/release of an unknown, settled or released step) are
  refused with :class:`LedgerError`.  Refused operations leave no trace in the
  balances or the audit log.

Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Dict, List, Tuple, Union

__all__ = [
    "CENT",
    "LedgerError",
    "OverBudgetError",
    "BalanceSnapshot",
    "AuditEntry",
    "Reconciliation",
    "WorkflowCostLedger",
    "to_cents",
]

CENT = Decimal("0.01")
_ZERO = Decimal("0.00")

AmountInput = Union[Decimal, int, str]


class LedgerError(ValueError):
    """Raised for invalid amounts and invalid state transitions."""


class OverBudgetError(LedgerError):
    """Raised when a reservation or settlement would exceed the workflow cap."""


def to_cents(value: AmountInput, *, field: str = "amount") -> Decimal:
    """Convert ``value`` to a Decimal rounded half-up to whole cents.

    ``bool`` and ``float`` are rejected, as are non-finite values.
    """
    if isinstance(value, bool) or isinstance(value, float):
        raise LedgerError(f"{field} must be Decimal, int or str, not {type(value).__name__}")
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, (int, str)):
        try:
            dec = Decimal(value)
        except (InvalidOperation, ValueError) as exc:
            raise LedgerError(f"{field} is not a valid decimal: {value!r}") from exc
    else:
        raise LedgerError(f"{field} must be Decimal, int or str, not {type(value).__name__}")
    if not dec.is_finite():
        raise LedgerError(f"{field} must be finite")
    return dec.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances. ``available`` = cap - reserved - settled."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal
    released: Decimal
    excess: Decimal

    def as_dict(self) -> Dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
            "released": str(self.released),
            "excess": str(self.excess),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger transition, in order of ``seq`` (starting at 1)."""

    seq: int
    action: str  # "reserve" | "settle" | "release"
    step_id: str
    amount: Decimal  # hold amount for reserve, charge for settle, released amount for release
    released: Decimal  # amount returned to the budget by this entry
    excess: Decimal  # charge above hold accepted by this entry (settle only)
    snapshot: BalanceSnapshot


@dataclass(frozen=True)
class Reconciliation:
    """Result of checking ``holds + excess == settled + released + open``."""

    holds: Decimal
    excess: Decimal
    settled: Decimal
    released: Decimal
    open: Decimal

    @property
    def difference(self) -> Decimal:
        return (self.holds + self.excess) - (self.settled + self.released + self.open)

    @property
    def balanced(self) -> bool:
        return self.difference == _ZERO


class WorkflowCostLedger:
    """Tracks a workflow budget cap, per-step holds, settlements and releases."""

    def __init__(self, workflow_cap_usd: AmountInput) -> None:
        cap = to_cents(workflow_cap_usd, field="workflow_cap_usd")
        if cap < _ZERO:
            raise LedgerError("workflow_cap_usd must not be negative")
        self._cap = cap
        self._holds: Dict[str, Decimal] = {}  # every step ever reserved -> hold
        self._open: Dict[str, Decimal] = {}  # unsettled holds only
        self._settled_steps: Dict[str, Decimal] = {}
        self._released_steps: Dict[str, Decimal] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._excess = _ZERO
        self._total_holds = _ZERO
        self._log: List[AuditEntry] = []

    # ----- queries -------------------------------------------------------

    @property
    def cap(self) -> Decimal:
        return self._cap

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self._cap - self._reserved - self._settled,
            released=self._released,
            excess=self._excess,
        )

    @property
    def audit_log(self) -> Tuple[AuditEntry, ...]:
        return tuple(self._log)

    def open_steps(self) -> Tuple[str, ...]:
        return tuple(sorted(self._open))

    def reconcile(self) -> Reconciliation:
        """Return the reconciliation; check ``.balanced`` on the result."""
        return Reconciliation(
            holds=self._total_holds,
            excess=self._excess,
            settled=self._settled,
            released=self._released,
            open=self._reserved,
        )

    # ----- transitions ---------------------------------------------------

    @staticmethod
    def _check_step_id(step_id: str) -> str:
        if not isinstance(step_id, str) or not step_id:
            raise LedgerError("step_id must be a non-empty string")
        return step_id

    def _record(
        self,
        action: str,
        step_id: str,
        amount: Decimal,
        released: Decimal,
        excess: Decimal,
    ) -> AuditEntry:
        entry = AuditEntry(
            seq=len(self._log) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            released=released,
            excess=excess,
            snapshot=self.snapshot(),
        )
        self._log.append(entry)
        return entry

    def reserve(self, step_id: str, amount: AmountInput) -> AuditEntry:
        """Place a hold of ``amount`` for ``step_id``."""
        self._check_step_id(step_id)
        hold = to_cents(amount, field="amount")
        if hold < _ZERO:
            raise LedgerError("reservation amount must not be negative")
        if step_id in self._holds:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        if self._reserved + self._settled + hold > self._cap:
            raise OverBudgetError(
                f"reserving {hold} for {step_id!r} exceeds cap {self._cap} "
                f"(available {self.snapshot().available})"
            )
        self._holds[step_id] = hold
        self._open[step_id] = hold
        self._reserved += hold
        self._total_holds += hold
        return self._record("reserve", step_id, hold, _ZERO, _ZERO)

    def settle(self, step_id: str, charge: AmountInput) -> AuditEntry:
        """Settle an open step with its actual ``charge``.

        A charge below the hold releases the remainder.  A charge above the
        hold is accepted only if the excess fits in the free budget.
        """
        self._check_step_id(step_id)
        actual = to_cents(charge, field="charge")
        if actual < _ZERO:
            raise LedgerError("charge must not be negative")
        hold = self._require_open(step_id, "settle")
        excess = _ZERO
        if actual > hold:
            excess = actual - hold
            free = self._cap - self._reserved - self._settled
            if excess > free:
                raise OverBudgetError(
                    f"charge {actual} for {step_id!r} exceeds hold {hold} by {excess}, "
                    f"free budget is {free}"
                )
        released = hold - actual if actual < hold else _ZERO
        del self._open[step_id]
        self._settled_steps[step_id] = actual
        self._reserved -= hold
        self._settled += actual
        self._released += released
        self._excess += excess
        return self._record("settle", step_id, actual, released, excess)

    def release(self, step_id: str) -> AuditEntry:
        """Cancel an open step's hold entirely, returning it to the budget."""
        self._check_step_id(step_id)
        hold = self._require_open(step_id, "release")
        del self._open[step_id]
        self._released_steps[step_id] = hold
        self._reserved -= hold
        self._released += hold
        return self._record("release", step_id, hold, hold, _ZERO)

    def _require_open(self, step_id: str, action: str) -> Decimal:
        if step_id in self._open:
            return self._open[step_id]
        if step_id in self._settled_steps:
            raise LedgerError(f"cannot {action} step {step_id!r}: already settled")
        if step_id in self._released_steps:
            raise LedgerError(f"cannot {action} step {step_id!r}: already released")
        raise LedgerError(f"cannot {action} step {step_id!r}: never reserved")
