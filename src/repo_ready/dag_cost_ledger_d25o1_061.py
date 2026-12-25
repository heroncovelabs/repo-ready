"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

Model
-----
A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step runs
it places a reservation hold; when it finishes the hold is reconciled against
the actual charge::

    reserve(step, hold)    reserved += hold
    settle(step, actual)   reserved -= hold; settled += actual
                           released  = hold - actual   (returned to available)
    release(step)          reserved -= hold            (whole hold returned)

    available = cap - reserved - settled

A step moves ``reserved -> settled`` or ``reserved -> released`` exactly once;
any other transition raises :class:`LedgerError`.  Reservations that would
push ``reserved + settled`` past the cap are refused, as are negative amounts
and settlements larger than the hold.

All arithmetic uses :class:`decimal.Decimal`; floats are rejected and amounts
are rounded half-up to cents on entry so balances are exact and deterministic.
Every successful operation appends an :class:`AuditEntry` with a sequence
number and the balance snapshot after the operation.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Raised for invalid amounts, over-budget reservations and bad transitions."""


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


@dataclass(frozen=True)
class BalanceSnapshot:
    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot


@dataclass
class _Step:
    hold: Decimal
    state: str = "reserved"


class WorkflowCostLedger:
    """Track one workflow's cap, step holds, settled charges and released remainders."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._steps: dict[str, _Step] = {}
        self._audit: list[AuditEntry] = []

    @property
    def released_total(self) -> Decimal:
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self._cap - self._reserved - self._settled,
        )

    def reserve(self, step_id: str, amount: Decimal | int | str) -> BalanceSnapshot:
        hold = _to_cents("amount", amount)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._reserved += hold
        return self._record("reserve", step_id, hold, _ZERO)

    def settle(self, step_id: str, actual: Decimal | int | str) -> BalanceSnapshot:
        charge = _to_cents("actual", actual)
        step = self._open_step(step_id, "settle")
        if charge > step.hold:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its hold {step.hold}"
            )
        remainder = step.hold - charge
        step.state = "settled"
        self._reserved -= step.hold
        self._settled += charge
        self._released += remainder
        return self._record("settle", step_id, charge, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        step = self._open_step(step_id, "release")
        step.state = "released"
        self._reserved -= step.hold
        self._released += step.hold
        return self._record("release", step_id, _ZERO, step.hold)

    def _open_step(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if step.state != "reserved":
            raise LedgerError(f"cannot {action} step {step_id!r}: already {step.state}")
        return step

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal
    ) -> BalanceSnapshot:
        balance = self.snapshot()
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                balance=balance,
            )
        )
        return balance
