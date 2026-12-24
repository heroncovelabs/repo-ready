"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` enforces a fixed ``workflow_cap_usd`` across the
steps of one workflow.  Each step follows a strict lifecycle::

    reserve(step, hold)   -> RESERVED   (hold counts against the cap)
    settle(step, actual)  -> SETTLED    (actual charged, hold - actual released)
    release(step)         -> RELEASED   (whole hold released, nothing charged)

At all times ``reserved + settled + available == cap``.  Amounts are accepted
as :class:`decimal.Decimal`, ``int`` or ``str`` (floats are rejected) and are
rounded half-up to whole cents before use, so every balance is exact and
deterministic.  Every successful operation appends an :class:`AuditEntry`
carrying the balance snapshot taken immediately after it.  Only the Python
standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from enum import Enum

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "StepRecord",
    "StepStatus",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")


class LedgerError(ValueError):
    """Raised when an operation would violate the ledger's invariants."""


class StepStatus(str, Enum):
    RESERVED = "reserved"
    SETTLED = "settled"
    RELEASED = "released"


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
class StepRecord:
    step_id: str
    status: StepStatus
    hold: Decimal
    settled: Decimal = _ZERO
    released: Decimal = _ZERO


def _to_cents(name: str, value: object) -> Decimal:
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


class WorkflowCostLedger:
    """Track reservations, settlements and releases against a workflow cap."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, StepRecord] = {}
        self._audit: list[AuditEntry] = []

    @property
    def released_total(self) -> Decimal:
        return sum((step.released for step in self._steps.values()), _ZERO)

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step(self, step_id: str) -> StepRecord:
        try:
            return self._steps[step_id]
        except KeyError:
            raise LedgerError(f"step {step_id!r} has no reservation") from None

    def snapshot(self) -> BalanceSnapshot:
        reserved = sum(
            (s.hold for s in self._steps.values() if s.status is StepStatus.RESERVED), _ZERO
        )
        settled = sum((s.settled for s in self._steps.values()), _ZERO)
        return BalanceSnapshot(
            cap=self._cap,
            reserved=reserved,
            settled=settled,
            available=self._cap - reserved - settled,
        )

    def reserve(self, step_id: str, amount: object) -> StepRecord:
        hold = _to_cents("amount", amount)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        record = StepRecord(step_id=step_id, status=StepStatus.RESERVED, hold=hold)
        self._steps[step_id] = record
        self._log("reserve", step_id, hold)
        return record

    def settle(self, step_id: str, actual: object) -> StepRecord:
        charge = _to_cents("actual", actual)
        record = self._require_reserved(step_id, "settle")
        if charge > record.hold:
            raise LedgerError(
                f"settling {charge} for step {step_id!r} exceeds its hold {record.hold}"
            )
        remainder = record.hold - charge
        settled = StepRecord(
            step_id=step_id,
            status=StepStatus.SETTLED,
            hold=record.hold,
            settled=charge,
            released=remainder,
        )
        self._steps[step_id] = settled
        self._log("settle", step_id, charge)
        if remainder:
            self._log("release", step_id, remainder)
        return settled

    def release(self, step_id: str) -> StepRecord:
        record = self._require_reserved(step_id, "release")
        released = StepRecord(
            step_id=step_id,
            status=StepStatus.RELEASED,
            hold=record.hold,
            released=record.hold,
        )
        self._steps[step_id] = released
        self._log("release", step_id, record.hold)
        return released

    def _require_reserved(self, step_id: str, action: str) -> StepRecord:
        record = self.step(step_id)
        if record.status is not StepStatus.RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: it is {record.status.value}")
        return record

    def _log(self, action: str, step_id: str, amount: Decimal) -> None:
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                balance=self.snapshot(),
            )
        )
