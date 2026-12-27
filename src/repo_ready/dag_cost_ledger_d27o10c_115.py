"""Exact-Decimal workflow cost ledger with per-step reservation holds.

All money amounts are ``decimal.Decimal`` values quantized to whole cents
(ROUND_HALF_UP). Signs are checked on the amount as given, *before* rounding,
so a negative value such as ``-0.004`` is refused rather than rounded to
``-0.00``. Floats are refused outright because they cannot be exact.

Rules:
* A step may be reserved at most once; its hold must fit in the free budget.
* Settling a step charges an amount that must not exceed its hold (a charge
  above its hold is refused). The unused remainder of the hold is released.
* Releasing a step returns its whole hold without a charge.
* Reconciliation: granted holds == settled + released + still on hold.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Dict, List, Tuple, Union

__all__ = [
    "CENT",
    "AmountError",
    "BudgetExceededError",
    "DagCostLedger",
    "LedgerError",
    "ReconciliationError",
    "TransitionError",
    "quantize_cents",
]

CENT = Decimal("0.01")

AmountLike = Union[Decimal, int, str]


class LedgerError(Exception):
    """Base class for ledger errors."""


class AmountError(LedgerError, ValueError):
    """An amount is not a finite, non-negative, exactly representable value."""


class BudgetExceededError(LedgerError):
    """An operation would commit more than the workflow cap."""


class TransitionError(LedgerError):
    """A step operation is invalid in the step's current state."""


class ReconciliationError(LedgerError):
    """Ledger totals do not balance."""


def _to_decimal(value: AmountLike, field_name: str) -> Decimal:
    if isinstance(value, bool) or isinstance(value, float):
        raise AmountError(f"{field_name} must be Decimal, int or str, not {type(value).__name__}")
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, int):
        dec = Decimal(value)
    elif isinstance(value, str):
        try:
            dec = Decimal(value.strip())
        except (InvalidOperation, ValueError) as exc:
            raise AmountError(f"{field_name} is not a valid decimal: {value!r}") from exc
    else:
        raise AmountError(f"{field_name} has unsupported type {type(value).__name__}")
    if not dec.is_finite():
        raise AmountError(f"{field_name} must be finite")
    return dec


def quantize_cents(value: AmountLike, field_name: str = "amount") -> Decimal:
    """Return ``value`` as a non-negative Decimal rounded to whole cents.

    The sign is checked on the raw value before rounding, so tiny negative
    values such as ``-0.004`` are rejected instead of becoming ``-0.00``.
    """
    dec = _to_decimal(value, field_name)
    if dec < 0:
        raise AmountError(f"{field_name} must not be negative: {value!r}")
    try:
        q = dec.quantize(CENT, rounding=ROUND_HALF_UP)
    except InvalidOperation as exc:
        raise AmountError(f"{field_name} is too large: {value!r}") from exc
    # Normalise -0 to +0 (only reachable from a zero input, never from a negative one).
    return q + Decimal("0.00")


@dataclass(frozen=True)
class BalanceSnapshot:
    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal
    seq: int

    def as_dict(self) -> Dict[str, str]:
        return {
            "seq": str(self.seq),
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
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> Dict[str, str]:
        return {
            "seq": str(self.seq),
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }


@dataclass
class _Step:
    hold: Decimal
    state: str  # "reserved" | "settled" | "released"
    charged: Decimal = Decimal("0.00")


@dataclass
class DagCostLedger:
    """Tracks a workflow budget cap, per-step holds, settlements and releases."""

    workflow_cap_usd: AmountLike
    _cap: Decimal = field(init=False)
    _steps: Dict[str, _Step] = field(default_factory=dict, init=False)
    _log: List[AuditEntry] = field(default_factory=list, init=False)
    _granted: Decimal = field(default=Decimal("0.00"), init=False)
    _settled: Decimal = field(default=Decimal("0.00"), init=False)
    _released: Decimal = field(default=Decimal("0.00"), init=False)

    def __post_init__(self) -> None:
        self._cap = quantize_cents(self.workflow_cap_usd, "workflow_cap_usd")

    # ----- derived balances -------------------------------------------------
    @property
    def cap(self) -> Decimal:
        return self._cap

    @property
    def reserved(self) -> Decimal:
        """Sum of holds that are still open (not yet settled or released)."""
        total = Decimal("0.00")
        for step in self._steps.values():
            if step.state == "reserved":
                total += step.hold
        return total

    @property
    def settled(self) -> Decimal:
        return self._settled

    @property
    def available(self) -> Decimal:
        return self._cap - self.reserved - self._settled

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self.reserved,
            settled=self._settled,
            available=self.available,
            seq=len(self._log),
        )

    @property
    def audit_log(self) -> Tuple[AuditEntry, ...]:
        return tuple(self._log)

    # ----- operations -------------------------------------------------------
    def reserve(self, step_id: str, amount: AmountLike) -> BalanceSnapshot:
        self._check_step_id(step_id)
        hold = quantize_cents(amount, "amount")
        if step_id in self._steps:
            raise TransitionError(f"step {step_id!r} already has a reservation")
        if hold > self.available:
            raise BudgetExceededError(
                f"hold {hold} for step {step_id!r} exceeds available {self.available}"
            )
        self._steps[step_id] = _Step(hold=hold, state="reserved")
        self._granted += hold
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, charge: AmountLike) -> BalanceSnapshot:
        """Charge a reserved step. ``charge`` above its hold is refused; the
        unused part of the hold is released back to the budget."""
        step = self._open_step(step_id, "settle")
        actual = quantize_cents(charge, "charge")
        if actual > step.hold:
            raise BudgetExceededError(
                f"charge {actual} for step {step_id!r} exceeds its hold {step.hold}"
            )
        remainder = step.hold - actual
        step.state = "settled"
        step.charged = actual
        self._settled += actual
        self._released += remainder
        return self._record("settle", step_id, actual)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Return an open hold to the budget without any charge."""
        step = self._open_step(step_id, "release")
        step.state = "released"
        self._released += step.hold
        return self._record("release", step_id, step.hold)

    def reconcile(self) -> Dict[str, str]:
        """Check granted == settled + released + still on hold.

        Returns the totals on success; raises ReconciliationError otherwise.
        """
        open_holds = self.reserved
        if self._granted != self._settled + self._released + open_holds:
            raise ReconciliationError(
                f"granted {self._granted} != settled {self._settled} + "
                f"released {self._released} + on hold {open_holds}"
            )
        return {
            "granted": str(self._granted),
            "settled": str(self._settled),
            "released": str(self._released),
            "on_hold": str(open_holds),
        }

    # ----- helpers ----------------------------------------------------------
    @staticmethod
    def _check_step_id(step_id: str) -> None:
        if not isinstance(step_id, str) or not step_id:
            raise TransitionError("step_id must be a non-empty string")

    def _open_step(self, step_id: str, action: str) -> _Step:
        self._check_step_id(step_id)
        step = self._steps.get(step_id)
        if step is None or step.state != "reserved":
            raise TransitionError(f"cannot {action} step {step_id!r}: no open reservation")
        return step

    def _record(self, action: str, step_id: str, amount: Decimal) -> BalanceSnapshot:
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                reserved=self.reserved,
                settled=self._settled,
                available=self.available,
            )
        )
        return self.snapshot()
