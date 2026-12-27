"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` enforces a workflow budget cap.  Each step first
places a *hold* (reservation) for its expected cost, then *settles* with the
actual charge.  Settling refunds the unused part of the hold as *released*.

Rules
-----
* All money is :class:`decimal.Decimal`, quantized to cents with
  ``ROUND_HALF_UP``.  Floats and non-finite values are rejected.
* ``reserve`` refuses a hold larger than the available budget.
* ``settle`` with an actual charge **at or below** the hold releases the
  remainder.
* ``settle`` with an actual charge **above** the hold is accepted only when the
  free budget covers the excess, where free budget is
  ``cap - settled - (open holds of other steps)``.  Otherwise it is refused.
  Accepted excess is counted separately in the reconciliation.
* Invalid transitions (duplicate reservation, settling an unreserved or already
  settled step, negative amounts) are refused with :class:`LedgerError`.
  Refused operations change nothing and write no audit entry.

Reconciliation identity (always holds)::

    holds_total + excess_total == settled_total + released_total + open_holds

Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "Reconciliation",
    "WorkflowCostLedger",
]

_CENT = Decimal("0.01")
_ZERO = Decimal("0")


class LedgerError(ValueError):
    """Raised for refused operations (over budget, invalid input or transition)."""


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time balances, all quantized to cents."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger transition, in sequence order."""

    seq: int
    action: str  # "reserve" or "settle"
    step_id: str
    amount: Decimal  # hold amount for "reserve"; actual charge for "settle"
    excess: Decimal  # accepted over-hold amount (settle only, else 0.00)
    released: Decimal  # hold remainder refunded (settle only, else 0.00)
    reserved_after: Decimal
    settled_after: Decimal
    available_after: Decimal


@dataclass(frozen=True)
class Reconciliation:
    """Both sides of the reconciliation identity and whether they agree."""

    holds_total: Decimal
    excess_total: Decimal
    settled_total: Decimal
    released_total: Decimal
    open_holds: Decimal
    balanced: bool


@dataclass
class _Step:
    hold: Decimal
    settled: Decimal | None = None
    released: Decimal = _ZERO
    excess: Decimal = _ZERO


def _to_cents(value: object, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int)):
        raise LedgerError(f"{name} must be a Decimal or int, not {type(value).__name__}")
    try:
        dec = Decimal(value)
    except (InvalidOperation, ValueError) as exc:  # pragma: no cover - defensive
        raise LedgerError(f"{name} is not a valid decimal") from exc
    if not dec.is_finite():
        raise LedgerError(f"{name} must be finite")
    return dec.quantize(_CENT, rounding=ROUND_HALF_UP)


def _non_negative_cents(value: object, name: str) -> Decimal:
    dec = _to_cents(value, name)
    if dec < _ZERO:
        raise LedgerError(f"{name} must not be negative")
    return dec


@dataclass
class WorkflowCostLedger:
    """Budget ledger for one workflow.  Create with the workflow cap in USD."""

    workflow_cap_usd: Decimal | int
    _cap: Decimal = field(init=False)
    _steps: dict[str, _Step] = field(init=False, default_factory=dict)
    _log: list[AuditEntry] = field(init=False, default_factory=list)
    _holds_total: Decimal = field(init=False, default=_ZERO)
    _excess_total: Decimal = field(init=False, default=_ZERO)
    _settled_total: Decimal = field(init=False, default=_ZERO)
    _released_total: Decimal = field(init=False, default=_ZERO)
    _open_holds: Decimal = field(init=False, default=_ZERO)

    def __post_init__(self) -> None:
        self._cap = _non_negative_cents(self.workflow_cap_usd, "workflow_cap_usd")

    # -- queries -----------------------------------------------------------

    def snapshot(self) -> BalanceSnapshot:
        """Return cap, reserved (open holds), settled, and available budget."""
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._open_holds,
            settled=self._settled_total,
            available=self._cap - self._open_holds - self._settled_total,
        )

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        """Successful transitions in the order they happened."""
        return tuple(self._log)

    def step_status(self, step_id: str) -> str:
        """Return ``"unreserved"``, ``"reserved"`` or ``"settled"`` for a step."""
        step = self._steps.get(step_id)
        if step is None:
            return "unreserved"
        return "settled" if step.settled is not None else "reserved"

    def reconcile(self) -> Reconciliation:
        """Check ``holds + excess == settled + released + still on hold``."""
        lhs = self._holds_total + self._excess_total
        rhs = self._settled_total + self._released_total + self._open_holds
        return Reconciliation(
            holds_total=self._holds_total,
            excess_total=self._excess_total,
            settled_total=self._settled_total,
            released_total=self._released_total,
            open_holds=self._open_holds,
            balanced=lhs == rhs,
        )

    # -- transitions -------------------------------------------------------

    def reserve(self, step_id: str, amount_usd: Decimal | int) -> BalanceSnapshot:
        """Place a hold for ``step_id``.  Refused if it exceeds available budget."""
        self._check_step_id(step_id)
        hold = _non_negative_cents(amount_usd, "amount_usd")
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reservation {hold} for step {step_id!r} exceeds available {available}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._holds_total += hold
        self._open_holds += hold
        self._append("reserve", step_id, hold, _ZERO, _ZERO)
        return self.snapshot()

    def settle(self, step_id: str, actual_usd: Decimal | int) -> BalanceSnapshot:
        """Settle a reserved step with its actual charge and release the remainder."""
        self._check_step_id(step_id)
        actual = _non_negative_cents(actual_usd, "actual_usd")
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"step {step_id!r} has no reservation to settle")
        if step.settled is not None:
            raise LedgerError(f"step {step_id!r} is already settled")

        if actual <= step.hold:
            excess = _ZERO
            released = step.hold - actual
        else:
            excess = actual - step.hold
            released = _ZERO
            free_budget = self.snapshot().available  # includes this step's hold
            if excess > free_budget:
                raise LedgerError(
                    f"charge {actual} for step {step_id!r} exceeds hold {step.hold} "
                    f"by {excess}, free budget is {free_budget}"
                )

        step.settled = actual
        step.released = released
        step.excess = excess
        self._open_holds -= step.hold
        self._settled_total += actual
        self._released_total += released
        self._excess_total += excess
        self._append("settle", step_id, actual, excess, released)
        return self.snapshot()

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _check_step_id(step_id: object) -> None:
        if not isinstance(step_id, str) or not step_id.strip():
            raise LedgerError("step_id must be a non-empty string")

    def _append(
        self,
        action: str,
        step_id: str,
        amount: Decimal,
        excess: Decimal,
        released: Decimal,
    ) -> None:
        snap = self.snapshot()
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                excess=excess,
                released=released,
                reserved_after=snap.reserved,
                settled_after=snap.settled,
                available_after=snap.available,
            )
        )
