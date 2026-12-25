"""Exact-Decimal cost ledger for multi-step workflows.

A workflow has a fixed budget cap. Each step first places a reservation hold
against that cap, then settles with its actual charge; whatever part of the
hold was not charged is released back to the available balance. A hold may
also be released outright if the step never runs. All amounts are Decimal
values quantized to whole cents, and every mutation appends an audit entry
carrying the balance snapshot taken right after it.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

CENT = Decimal("0.01")
ZERO = Decimal("0.00")

RESERVED = "reserved"
SETTLED = "settled"
RELEASED = "released"


class LedgerError(ValueError):
    """Raised when a ledger operation is invalid or would exceed the cap."""


def to_cents(value: Decimal | int | str) -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents.

    Floats are rejected so binary rounding error can never enter the ledger.
    """
    if isinstance(value, (bool, float)) or not isinstance(value, (Decimal, int, str)):
        raise LedgerError(f"amount must be Decimal, int or str, got {type(value).__name__}")
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise LedgerError(f"invalid amount: {value!r}") from exc
    if not amount.is_finite():
        raise LedgerError(f"amount must be finite: {value!r}")
    if amount < 0:
        raise LedgerError(f"amount must not be negative: {value!r}")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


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
    snapshot: BalanceSnapshot


@dataclass
class _StepRecord:
    hold: Decimal
    state: str = RESERVED
    charged: Decimal = ZERO
    released: Decimal = ZERO


class WorkflowCostLedger:
    """Budget ledger tracking holds, settled charges and released remainders."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = to_cents(workflow_cap_usd)
        self._steps: dict[str, _StepRecord] = {}
        self._reserved = ZERO
        self._settled = ZERO
        self._released = ZERO
        self._audit: list[AuditEntry] = []

    @property
    def released(self) -> Decimal:
        """Total of hold remainders returned to the available balance."""
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step_state(self, step_id: str) -> str | None:
        record = self._steps.get(step_id)
        return record.state if record else None

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self._cap - self._reserved - self._settled,
        )

    def reserve(self, step_id: str, amount: Decimal | int | str) -> BalanceSnapshot:
        """Place a hold for ``step_id``; each step may be reserved only once."""
        _require_step_id(step_id)
        hold = to_cents(amount)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = _StepRecord(hold=hold)
        self._reserved += hold
        return self._record("reserve", step_id, hold, ZERO)

    def settle(self, step_id: str, actual: Decimal | int | str) -> BalanceSnapshot:
        """Charge ``actual`` against the step's hold and release the remainder."""
        record = self._held_step(step_id, "settle")
        charge = to_cents(actual)
        if charge > record.hold:
            raise LedgerError(
                f"settlement {charge} for step {step_id!r} exceeds its hold {record.hold}"
            )
        remainder = record.hold - charge
        record.state = SETTLED
        record.charged = charge
        record.released = remainder
        self._reserved -= record.hold
        self._settled += charge
        self._released += remainder
        return self._record("settle", step_id, charge, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the step's hold without any charge."""
        record = self._held_step(step_id, "release")
        record.state = RELEASED
        record.released = record.hold
        self._reserved -= record.hold
        self._released += record.hold
        return self._record("release", step_id, ZERO, record.hold)

    def _held_step(self, step_id: str, action: str) -> _StepRecord:
        record = self._steps.get(step_id)
        if record is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if record.state != RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {record.state}")
        return record

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal
    ) -> BalanceSnapshot:
        snapshot = self.snapshot()
        self._audit.append(
            AuditEntry(
                sequence=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                snapshot=snapshot,
            )
        )
        return snapshot


def _require_step_id(step_id: str) -> None:
    if not isinstance(step_id, str) or not step_id.strip():
        raise LedgerError("step_id must be a non-empty string")
