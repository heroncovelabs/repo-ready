"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` is created with a ``workflow_cap_usd`` budget.
Each workflow step moves through a small state machine::

    reserve(step, hold)   -> RESERVED   (hold is committed against the cap)
    settle(step, actual)  -> SETTLED    (actual is charged, hold - actual released)
    release(step)         -> RELEASED   (whole hold is returned, nothing charged)

The committed total ``reserved + settled`` may never exceed the cap.  A
settlement above its hold is accepted only when the overrun fits in the
remaining available budget.

All amounts are :class:`decimal.Decimal` values rounded half-up to cents;
floats are rejected so every balance is exact and deterministic.  Every
successful operation appends an :class:`AuditEntry` carrying a sequence
number and the resulting :class:`BalanceSnapshot`.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "InvalidTransitionError",
    "LedgerError",
    "OverBudgetError",
    "StepState",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Base error for rejected ledger operations."""


class OverBudgetError(LedgerError):
    """Raised when an operation would commit more than the workflow cap."""


class InvalidTransitionError(LedgerError):
    """Raised when a step operation is not allowed in the step's current state."""


class StepState:
    RESERVED = "reserved"
    SETTLED = "settled"
    RELEASED = "released"


@dataclass(frozen=True)
class BalanceSnapshot:
    cap: Decimal
    reserved: Decimal
    settled: Decimal
    released: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "released": str(self.released),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    seq: int
    action: str
    step_id: str
    amount: Decimal
    balance: BalanceSnapshot


@dataclass
class _Step:
    hold: Decimal
    state: str


def _to_cents(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise LedgerError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise LedgerError(f"{name} must be finite, got {value!r}")
    if number < 0:
        raise LedgerError(f"{name} must not be negative, got {value!r}")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


class WorkflowCostLedger:
    """Budget ledger tracking reservation holds and settled charges per step."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._audit: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step_state(self, step_id: str) -> str | None:
        step = self._steps.get(step_id)
        return step.state if step else None

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self._available(),
        )

    def reserve(self, step_id: str, amount_usd: Decimal | int | str) -> BalanceSnapshot:
        hold = _to_cents("amount_usd", amount_usd)
        if step_id in self._steps:
            raise InvalidTransitionError(f"step {step_id!r} already has a reservation")
        if hold > self._available():
            raise OverBudgetError(
                f"reserving {hold} for step {step_id!r} exceeds available {self._available()}"
            )
        self._steps[step_id] = _Step(hold=hold, state=StepState.RESERVED)
        self._reserved += hold
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual_usd: Decimal | int | str) -> BalanceSnapshot:
        actual = _to_cents("actual_usd", actual_usd)
        step = self._require_reserved(step_id, "settle")
        overrun = actual - step.hold
        if overrun > self._available():
            raise OverBudgetError(
                f"settling {actual} for step {step_id!r} overruns its hold {step.hold} "
                f"beyond available {self._available()}"
            )
        refund = max(step.hold - actual, _ZERO)
        self._reserved -= step.hold
        self._settled += actual
        self._released += refund
        step.state = StepState.SETTLED
        self._record("settle", step_id, actual)
        if refund:
            self._record("release_remainder", step_id, refund)
        return self.snapshot()

    def release(self, step_id: str) -> BalanceSnapshot:
        step = self._require_reserved(step_id, "release")
        self._reserved -= step.hold
        self._released += step.hold
        step.state = StepState.RELEASED
        return self._record("release", step_id, step.hold)

    def _available(self) -> Decimal:
        return self._cap - self._reserved - self._settled

    def _require_reserved(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise InvalidTransitionError(f"cannot {action} unreserved step {step_id!r}")
        if step.state != StepState.RESERVED:
            raise InvalidTransitionError(
                f"cannot {action} step {step_id!r} in state {step.state!r}"
            )
        return step

    def _record(self, action: str, step_id: str, amount: Decimal) -> BalanceSnapshot:
        balance = self.snapshot()
        self._audit.append(
            AuditEntry(
                seq=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                balance=balance,
            )
        )
        return balance
