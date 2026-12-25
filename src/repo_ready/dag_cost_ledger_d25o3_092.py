"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` is created with a ``workflow_cap_usd`` budget.
Each workflow step follows a strict lifecycle::

    reserve(step, hold)  ->  settle(step, actual)   # charge actual, refund rest
                         ->  release(step)          # cancel, refund whole hold

Balances obey ``available = cap - reserved - settled`` and a reservation is
refused if it would push ``reserved + settled`` past the cap.  Every amount is
a :class:`decimal.Decimal` rounded half-up to whole cents; floats are rejected
so results are exact and deterministic.  Each successful operation appends an
:class:`AuditEntry` (with a monotonically increasing sequence number and the
resulting :class:`BalanceSnapshot`) to the audit log.  Only the Python
standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "StepCharge",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")

RESERVED = "reserved"
SETTLED = "settled"
RELEASED = "released"


class LedgerError(ValueError):
    """Raised when an operation would violate the ledger's invariants."""


def _to_cents(name: str, value: object) -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"{name} must be finite, got {value!r}")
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
    balance: BalanceSnapshot


@dataclass(frozen=True)
class StepCharge:
    step_id: str
    state: str
    hold: Decimal
    settled: Decimal = _ZERO
    released: Decimal = _ZERO


class WorkflowCostLedger:
    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, StepCharge] = {}
        self._audit: list[AuditEntry] = []

    @property
    def released(self) -> Decimal:
        """Total of hold remainders returned to the budget."""
        return sum((step.released for step in self._steps.values()), _ZERO)

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step(self, step_id: str) -> StepCharge:
        try:
            return self._steps[step_id]
        except KeyError:
            raise LedgerError(f"step {step_id!r} has no reservation") from None

    def snapshot(self) -> BalanceSnapshot:
        reserved = sum(
            (s.hold for s in self._steps.values() if s.state == RESERVED), _ZERO
        )
        settled = sum((s.settled for s in self._steps.values()), _ZERO)
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            available=self._cap - reserved - settled,
        )

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold of ``amount`` for ``step_id`` against the budget."""
        hold = _to_cents("amount", amount)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = StepCharge(step_id=step_id, state=RESERVED, hold=hold)
        return self._record("reserve", step_id, hold)

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Charge ``actual`` against the step's hold and release the remainder."""
        charge = _to_cents("actual", actual)
        step = self._open_step(step_id, "settle")
        if charge > step.hold:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its hold {step.hold}"
            )
        self._steps[step_id] = StepCharge(
            step_id=step_id,
            state=SETTLED,
            hold=step.hold,
            settled=charge,
            released=step.hold - charge,
        )
        return self._record("settle", step_id, charge)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the step's hold and return all of it to the budget."""
        step = self._open_step(step_id, "release")
        self._steps[step_id] = StepCharge(
            step_id=step_id, state=RELEASED, hold=step.hold, released=step.hold
        )
        return self._record("release", step_id, step.hold)

    def _open_step(self, step_id: str, action: str) -> StepCharge:
        step = self.step(step_id)
        if step.state != RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {step.state}")
        return step

    def _record(self, action: str, step_id: str, amount: Decimal) -> BalanceSnapshot:
        balance = self.snapshot()
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                balance=balance,
            )
        )
        return balance
