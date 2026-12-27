"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a budget cap in USD.  Each step reserves a hold before it runs.
When the step finishes it is settled with its actual charge; the unused part of
the hold is released back to the budget.  A step may also be released without
being charged at all.

Rules
-----
* All money is :class:`decimal.Decimal`, quantized to cents with
  ``ROUND_HALF_UP``.  ``float`` inputs are rejected.  Non-finite values and
  negative amounts are rejected.
* Holds may not over-commit the cap: ``reserved + amount <= cap`` must hold
  after every reservation (open holds plus settled charges count as committed).
* A charge above its hold is **refused**.  The ledger never accepts an excess,
  so reconciliation is exactly ``holds = settled + released + still_on_hold``.
* Invalid transitions (duplicate reservation, settling or releasing an unknown
  or already closed step) are refused.
* Only successful operations are written to the audit log, in order.
* Refused operations raise :class:`LedgerError` and change no state.

Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from enum import Enum

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "Reconciliation",
    "StepState",
    "WorkflowCostLedger",
]

CENT = Decimal("0.01")
ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Raised when an operation is refused."""


class StepState(str, Enum):
    RESERVED = "reserved"
    SETTLED = "settled"
    RELEASED = "released"


@dataclass(frozen=True)
class BalanceSnapshot:
    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def to_dict(self) -> dict[str, str]:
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
    released: Decimal


@dataclass(frozen=True)
class Reconciliation:
    holds_total: Decimal
    settled: Decimal
    released: Decimal
    still_on_hold: Decimal
    balanced: bool


@dataclass
class _Step:
    hold: Decimal
    state: StepState
    settled: Decimal = ZERO
    released: Decimal = ZERO


def _to_cents(value: object, field: str) -> Decimal:
    if isinstance(value, bool) or isinstance(value, float):
        raise LedgerError(f"{field} must be str, int or Decimal, not {type(value).__name__}")
    if isinstance(value, Decimal):
        amount = value
    elif isinstance(value, (int, str)):
        try:
            amount = Decimal(value)
        except InvalidOperation as exc:
            raise LedgerError(f"{field} is not a valid decimal: {value!r}") from exc
    else:
        raise LedgerError(f"{field} must be str, int or Decimal, not {type(value).__name__}")
    if not amount.is_finite():
        raise LedgerError(f"{field} must be finite")
    if amount < 0:
        raise LedgerError(f"{field} must not be negative")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


def _check_step_id(step_id: object) -> str:
    if not isinstance(step_id, str) or not step_id.strip():
        raise LedgerError("step_id must be a non-empty string")
    return step_id


class WorkflowCostLedger:
    """Tracks holds, settlements and releases against a workflow budget cap."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents(workflow_cap_usd, "workflow_cap_usd")
        self._steps: dict[str, _Step] = {}
        self._log: list[AuditEntry] = []

    # ----- transitions -------------------------------------------------

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        step_id = _check_step_id(step_id)
        hold = _to_cents(amount, "amount")
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        snap = self.snapshot()
        if snap.reserved + snap.settled + hold > self._cap:
            raise LedgerError(
                f"reservation of {hold} for {step_id!r} exceeds available {snap.available}"
            )
        self._steps[step_id] = _Step(hold=hold, state=StepState.RESERVED)
        self._record("reserve", step_id, hold, ZERO)
        return self.snapshot()

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        step = self._open_step(step_id, "settle")
        charge = _to_cents(actual, "actual")
        if charge > step.hold:
            raise LedgerError(
                f"charge {charge} for {step_id!r} exceeds its hold {step.hold}"
            )
        refund = step.hold - charge
        step.state = StepState.SETTLED
        step.settled = charge
        step.released = refund
        self._record("settle", step_id, charge, refund)
        return self.snapshot()

    def release(self, step_id: str) -> BalanceSnapshot:
        step = self._open_step(step_id, "release")
        step.state = StepState.RELEASED
        step.released = step.hold
        self._record("release", step_id, ZERO, step.hold)
        return self.snapshot()

    # ----- queries -----------------------------------------------------

    def snapshot(self) -> BalanceSnapshot:
        reserved = ZERO
        settled = ZERO
        for step in self._steps.values():
            if step.state is StepState.RESERVED:
                reserved += step.hold
            elif step.state is StepState.SETTLED:
                settled += step.settled
        available = self._cap - reserved - settled
        return BalanceSnapshot(self._cap, reserved, settled, available)

    def state_of(self, step_id: str) -> StepState | None:
        step = self._steps.get(step_id)
        return None if step is None else step.state

    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def reconcile(self) -> Reconciliation:
        """Check holds = settled + released + still on hold."""
        holds = settled = released = open_ = ZERO
        for step in self._steps.values():
            holds += step.hold
            settled += step.settled
            released += step.released
            if step.state is StepState.RESERVED:
                open_ += step.hold
        balanced = holds == settled + released + open_
        return Reconciliation(holds, settled, released, open_, balanced)

    # ----- internals ---------------------------------------------------

    def _open_step(self, step_id: str, action: str) -> _Step:
        step_id = _check_step_id(step_id)
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} unreserved step {step_id!r}")
        if step.state is not StepState.RESERVED:
            raise LedgerError(
                f"cannot {action} step {step_id!r}: already {step.state.value}"
            )
        return step

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> None:
        self._log.append(
            AuditEntry(len(self._log) + 1, action, step_id, amount, released)
        )
