"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` enforces a workflow budget cap (``workflow_cap_usd``).
Each step first places a *reservation hold* for its estimated cost, then is
either *settled* with its actual charge or *released* without a charge.

Model
-----
For every step the hold ``h`` is either open, settled with charge ``c``, or
released.  Settling with ``c <= h`` refunds the remainder ``h - c`` as a
*released* amount.  Settling with ``c > h`` is accepted only when the free
budget covers the excess ``c - h``; the excess is tracked separately.

Balances::

    reserved  = sum of open holds
    settled   = sum of actual charges
    available = cap - reserved - settled          (always >= 0)

Reconciliation invariant (checked by :meth:`WorkflowCostLedger.reconcile`)::

    total_held + total_excess == total_settled + total_released + reserved

Rules
-----
* Amounts are :class:`decimal.Decimal` (ints are accepted; floats, strings,
  bools and non-finite values are rejected) rounded half-up to cents.
* Reservations are refused when they exceed ``available``.
* Negative amounts, duplicate step reservations, settling or releasing an
  unreserved step, and settling/releasing an already finished step are refused
  with :class:`LedgerError`.  Refused operations leave the ledger unchanged.
* Every successful operation appends one entry to the ordered audit log.

Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Dict, List, Optional, Union

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "BudgetExceededError",
    "LedgerError",
    "Reconciliation",
    "WorkflowCostLedger",
]

CENT = Decimal("0.01")
ZERO = Decimal("0.00")

AmountInput = Union[Decimal, int]


class LedgerError(ValueError):
    """Raised for invalid input or an invalid state transition."""


class BudgetExceededError(LedgerError):
    """Raised when an operation would commit more than the workflow cap."""


def _to_cents(value: object, name: str) -> Decimal:
    """Convert ``value`` to a Decimal rounded half-up to cents."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int)):
        raise LedgerError(f"{name} must be a Decimal or int, got {type(value).__name__}")
    try:
        dec = Decimal(value)
    except (InvalidOperation, ValueError) as exc:  # pragma: no cover - defensive
        raise LedgerError(f"{name} is not a valid decimal") from exc
    if not dec.is_finite():
        raise LedgerError(f"{name} must be finite")
    return dec.quantize(CENT, rounding=ROUND_HALF_UP)


def _non_negative_cents(value: object, name: str) -> Decimal:
    dec = _to_cents(value, name)
    if dec < ZERO:
        raise LedgerError(f"{name} must not be negative")
    return dec


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances, all rounded to cents."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal
    excess: Decimal
    released: Decimal

    def as_dict(self) -> Dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
            "excess": str(self.excess),
            "released": str(self.released),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger operation, in the order it happened."""

    sequence: int
    action: str  # "reserve" | "settle" | "release"
    step_id: str
    amount: Decimal  # hold for reserve, charge for settle, hold freed for release
    released: Decimal  # refund returned to the budget by this operation
    excess: Decimal  # overage beyond the hold accepted by this operation
    balances: BalanceSnapshot


@dataclass(frozen=True)
class Reconciliation:
    """Both sides of the reconciliation invariant."""

    total_held: Decimal
    total_excess: Decimal
    total_settled: Decimal
    total_released: Decimal
    reserved: Decimal

    @property
    def left(self) -> Decimal:
        return self.total_held + self.total_excess

    @property
    def right(self) -> Decimal:
        return self.total_settled + self.total_released + self.reserved

    @property
    def balanced(self) -> bool:
        return self.left == self.right


@dataclass
class _Step:
    hold: Decimal
    state: str = "open"  # "open" | "settled" | "released"
    charge: Decimal = ZERO
    excess: Decimal = ZERO


@dataclass
class WorkflowCostLedger:
    """Budget ledger for a multi-step workflow.

    ``workflow_cap_usd`` is the maximum total committed spend (open holds plus
    settled charges).
    """

    workflow_cap_usd: Decimal
    _steps: Dict[str, _Step] = field(default_factory=dict, init=False, repr=False)
    _log: List[AuditEntry] = field(default_factory=list, init=False, repr=False)
    _total_held: Decimal = field(default=ZERO, init=False, repr=False)
    _total_settled: Decimal = field(default=ZERO, init=False, repr=False)
    _total_released: Decimal = field(default=ZERO, init=False, repr=False)
    _total_excess: Decimal = field(default=ZERO, init=False, repr=False)

    def __post_init__(self) -> None:
        self.workflow_cap_usd = _non_negative_cents(self.workflow_cap_usd, "workflow_cap_usd")

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _check_step_id(step_id: object) -> str:
        if not isinstance(step_id, str) or not step_id.strip():
            raise LedgerError("step_id must be a non-empty string")
        return step_id

    def _reserved(self) -> Decimal:
        return sum(
            (s.hold for s in self._steps.values() if s.state == "open"), ZERO
        ).quantize(CENT)

    def _settled(self) -> Decimal:
        return self._total_settled

    def _available(self) -> Decimal:
        return self.workflow_cap_usd - self._reserved() - self._settled()

    def _snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self.workflow_cap_usd,
            reserved=self._reserved(),
            settled=self._settled(),
            available=self._available(),
            excess=self._total_excess,
            released=self._total_released,
        )

    def _record(
        self,
        action: str,
        step_id: str,
        amount: Decimal,
        released: Decimal,
        excess: Decimal,
    ) -> AuditEntry:
        entry = AuditEntry(
            sequence=len(self._log) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            released=released,
            excess=excess,
            balances=self._snapshot(),
        )
        self._log.append(entry)
        return entry

    def _open_step(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} unreserved step {step_id!r}")
        if step.state != "open":
            raise LedgerError(
                f"cannot {action} step {step_id!r}: already {step.state}"
            )
        return step

    # --------------------------------------------------------------- operations
    def reserve(self, step_id: str, amount: AmountInput) -> AuditEntry:
        """Place a reservation hold for ``step_id``.

        Refuses duplicates and holds larger than the available budget.
        """
        step_id = self._check_step_id(step_id)
        hold = _non_negative_cents(amount, "amount")
        if step_id in self._steps:
            raise LedgerError(f"duplicate reservation for step {step_id!r}")
        if hold > self._available():
            raise BudgetExceededError(
                f"hold {hold} for step {step_id!r} exceeds available "
                f"{self._available()}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._total_held += hold
        return self._record("reserve", step_id, hold, ZERO, ZERO)

    def settle(self, step_id: str, charge: AmountInput) -> AuditEntry:
        """Settle an open step with its actual ``charge``.

        ``charge < hold`` refunds the remainder as released budget.
        ``charge > hold`` is accepted only if the free budget covers the excess;
        the excess is counted in reconciliation.
        """
        step_id = self._check_step_id(step_id)
        actual = _non_negative_cents(charge, "charge")
        step = self._open_step(step_id, "settle")

        # Budget check with the hold freed: new available = old available + hold - charge.
        if actual - step.hold > self._available():
            raise BudgetExceededError(
                f"charge {actual} for step {step_id!r} exceeds hold {step.hold} "
                f"by more than available {self._available()}"
            )

        refund = max(step.hold - actual, ZERO)
        excess = max(actual - step.hold, ZERO)
        step.state = "settled"
        step.charge = actual
        step.excess = excess
        self._total_settled += actual
        self._total_released += refund
        self._total_excess += excess
        return self._record("settle", step_id, actual, refund, excess)

    def release(self, step_id: str) -> AuditEntry:
        """Release the whole hold of an open step without charging it."""
        step_id = self._check_step_id(step_id)
        step = self._open_step(step_id, "release")
        step.state = "released"
        self._total_released += step.hold
        return self._record("release", step_id, step.hold, step.hold, ZERO)

    # ------------------------------------------------------------------ queries
    def snapshot(self) -> BalanceSnapshot:
        """Return the current balances."""
        return self._snapshot()

    @property
    def audit_log(self) -> List[AuditEntry]:
        """Ordered copy of the audit log."""
        return list(self._log)

    def step_state(self, step_id: str) -> Optional[str]:
        """Return ``open``, ``settled``, ``released`` or ``None`` if unknown."""
        step = self._steps.get(step_id)
        return None if step is None else step.state

    def reconcile(self) -> Reconciliation:
        """Check ``holds + excess == settled + released + still on hold``.

        Raises :class:`LedgerError` when the invariant does not hold.
        """
        result = Reconciliation(
            total_held=self._total_held,
            total_excess=self._total_excess,
            total_settled=self._total_settled,
            total_released=self._total_released,
            reserved=self._reserved(),
        )
        if not result.balanced:
            raise LedgerError(
                f"reconciliation mismatch: {result.left} != {result.right}"
            )
        return result
