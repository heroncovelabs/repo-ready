"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Each workflow has a budget cap. Before a step runs it places a *hold* (a
reservation) for its expected cost. When the step finishes it is either
*settled* with the actual charge or *released* without a charge.

Rules
-----
* All money is :class:`decimal.Decimal`. Floats are rejected. Amounts are
  rounded half-up to whole cents on entry; negative amounts are rejected.
* A hold may only be placed if it fits in the free budget, so committed
  spend never passes ``workflow_cap_usd``. A step id can be reserved only
  once, ever.
* Settling charges the actual amount. If the charge is at or below the hold,
  the remainder is released back to the budget. If the charge is above the
  hold, the excess is accepted only when the free budget covers it; otherwise
  the settlement is refused and the step stays reserved.
* Only a reserved step can be settled or released, and only once.

Balances
--------
::

    reserved  = sum of holds that are still open
    settled   = sum of actual charges
    available = cap - reserved - settled

Reconciliation (exact, always):

    holds + excess = settled + released + reserved

where ``holds`` is the sum of every hold ever placed, ``excess`` is the sum of
charges above their holds, and ``released`` is the sum of released remainders
(full holds for released steps, plus refunds on settlement).

Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, Dict, List, Optional, Tuple

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "CostLedger",
    "LedgerError",
    "Reconciliation",
    "to_cents",
]

CENT = Decimal("0.01")
ZERO = Decimal("0.00")

STATE_RESERVED = "reserved"
STATE_SETTLED = "settled"
STATE_RELEASED = "released"


class LedgerError(ValueError):
    """Raised for invalid amounts, invalid transitions and budget refusals."""


def to_cents(value: Any, name: str = "amount") -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents.

    ``int`` and ``str`` are accepted and converted exactly; ``float`` and other
    types are rejected so that no binary rounding error enters the ledger.
    """
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"{name} must be a Decimal, int or str, not {type(value).__name__}")
    try:
        dec = value if isinstance(value, Decimal) else Decimal(value)
    except (InvalidOperation, ValueError) as exc:
        raise LedgerError(f"{name} is not a valid decimal: {value!r}") from exc
    if not dec.is_finite():
        raise LedgerError(f"{name} must be finite")
    if dec < 0:
        raise LedgerError(f"{name} must not be negative: {dec}")
    return dec.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Balances of the ledger at one point in time."""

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
    """One ordered ledger event."""

    seq: int
    action: str  # "reserve", "settle", "release"
    step_id: str
    amount: Decimal  # hold for reserve, actual charge for settle, released amount for release
    refund: Decimal = ZERO  # settle: remainder released back to budget
    excess: Decimal = ZERO  # settle: charge above the hold
    available: Decimal = ZERO  # available budget after the event


@dataclass(frozen=True)
class Reconciliation:
    """Result of :meth:`CostLedger.reconcile`."""

    holds: Decimal
    excess: Decimal
    settled: Decimal
    released: Decimal
    reserved: Decimal
    balanced: bool


@dataclass
class _Step:
    hold: Decimal
    state: str = STATE_RESERVED
    charge: Decimal = ZERO
    released: Decimal = ZERO
    excess: Decimal = ZERO


@dataclass
class CostLedger:
    """Workflow cost ledger with per-step reservation holds."""

    workflow_cap_usd: Any
    _cap: Decimal = field(init=False)
    _steps: Dict[str, _Step] = field(default_factory=dict, init=False)
    _log: List[AuditEntry] = field(default_factory=list, init=False)
    _reserved: Decimal = field(default=ZERO, init=False)
    _settled: Decimal = field(default=ZERO, init=False)
    _holds: Decimal = field(default=ZERO, init=False)
    _released: Decimal = field(default=ZERO, init=False)
    _excess: Decimal = field(default=ZERO, init=False)

    def __post_init__(self) -> None:
        self._cap = to_cents(self.workflow_cap_usd, "workflow_cap_usd")

    # ------------------------------------------------------------------
    # Derived balances
    # ------------------------------------------------------------------
    @property
    def cap(self) -> Decimal:
        return self._cap

    def available(self) -> Decimal:
        return self._cap - self._reserved - self._settled

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self.available(),
        )

    @property
    def audit_log(self) -> Tuple[AuditEntry, ...]:
        return tuple(self._log)

    def step_state(self, step_id: str) -> Optional[str]:
        step = self._steps.get(step_id)
        return None if step is None else step.state

    # ------------------------------------------------------------------
    # Transitions
    # ------------------------------------------------------------------
    @staticmethod
    def _check_step_id(step_id: Any) -> str:
        if not isinstance(step_id, str) or not step_id.strip():
            raise LedgerError("step_id must be a non-empty string")
        return step_id

    def _append(self, action: str, step_id: str, amount: Decimal, **extra: Decimal) -> None:
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                available=self.available(),
                **extra,
            )
        )

    def reserve(self, step_id: str, amount: Any) -> BalanceSnapshot:
        """Place a hold of ``amount`` for ``step_id``.

        Refused if the step already has a hold (open or closed) or if the hold
        does not fit in the free budget.
        """
        step_id = self._check_step_id(step_id)
        hold = to_cents(amount, "amount")
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} is already reserved")
        if hold > self.available():
            raise LedgerError(
                f"reserving {hold} for {step_id!r} exceeds available budget {self.available()}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._reserved += hold
        self._holds += hold
        self._append("reserve", step_id, hold)
        return self.snapshot()

    def _open_step(self, step_id: str, verb: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {verb} unreserved step {step_id!r}")
        if step.state != STATE_RESERVED:
            raise LedgerError(f"cannot {verb} step {step_id!r}: it is already {step.state}")
        return step

    def settle(self, step_id: str, actual: Any) -> BalanceSnapshot:
        """Settle a reserved step with its actual charge.

        A charge below the hold refunds the remainder. A charge above the hold
        is accepted only if the free budget covers the excess; otherwise it is
        refused and the step stays reserved.
        """
        step_id = self._check_step_id(step_id)
        charge = to_cents(actual, "actual")
        step = self._open_step(step_id, "settle")

        refund = ZERO
        excess = ZERO
        if charge <= step.hold:
            refund = step.hold - charge
        else:
            excess = charge - step.hold
            # The hold is already counted as reserved, so the free budget now
            # is what the excess must fit into.
            free = self.available()
            if excess > free:
                raise LedgerError(
                    f"charge {charge} for {step_id!r} exceeds hold {step.hold} by {excess}, "
                    f"which is more than the free budget {free}"
                )

        self._reserved -= step.hold
        self._settled += charge
        self._released += refund
        self._excess += excess
        step.state = STATE_SETTLED
        step.charge = charge
        step.released = refund
        step.excess = excess
        self._append("settle", step_id, charge, refund=refund, excess=excess)
        return self.snapshot()

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel a reserved step without a charge, releasing its whole hold."""
        step_id = self._check_step_id(step_id)
        step = self._open_step(step_id, "release")
        self._reserved -= step.hold
        self._released += step.hold
        step.state = STATE_RELEASED
        step.released = step.hold
        self._append("release", step_id, step.hold)
        return self.snapshot()

    # ------------------------------------------------------------------
    # Reconciliation
    # ------------------------------------------------------------------
    def reconcile(self) -> Reconciliation:
        """Check ``holds + excess == settled + released + reserved`` exactly."""
        left = self._holds + self._excess
        right = self._settled + self._released + self._reserved
        return Reconciliation(
            holds=self._holds,
            excess=self._excess,
            settled=self._settled,
            released=self._released,
            reserved=self._reserved,
            balanced=left == right,
        )
