"""Exact-Decimal cost ledger for multi-step workflows.

A workflow has a budget cap (``workflow_cap_usd``).  Before a step runs it
places a reservation hold; when it finishes the hold is settled against the
actual charge and any unused remainder is released back to the budget.  A
hold can also be released in full without settling (for example when a step
is skipped).

Step lifecycle::

    reserve -> RESERVED -> settle  -> SETTLED
                        -> release -> RELEASED

Every amount is converted to :class:`decimal.Decimal` and rounded half-up to
whole cents; floats are rejected so results are exact and deterministic.
Each successful operation appends an :class:`AuditEntry` carrying a
:class:`BalanceSnapshot` taken right after the operation.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "StepRecord",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")
_ZERO = Decimal("0.00")

RESERVED = "reserved"
SETTLED = "settled"
RELEASED = "released"


class LedgerError(ValueError):
    """Raised when an operation would violate the ledger's invariants."""


def to_cents(name: str, value: object) -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents."""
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
class StepRecord:
    step_id: str
    state: str
    hold: Decimal
    charged: Decimal = _ZERO
    released: Decimal = _ZERO


@dataclass(frozen=True)
class AuditEntry:
    seq: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    snapshot: BalanceSnapshot


class WorkflowCostLedger:
    """Tracks reservation holds and settled charges against a workflow cap."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, StepRecord] = {}
        self._audit: list[AuditEntry] = []

    @property
    def cap(self) -> Decimal:
        return self._cap

    @property
    def reserved(self) -> Decimal:
        return sum((s.hold for s in self._steps.values() if s.state == RESERVED), _ZERO)

    @property
    def settled(self) -> Decimal:
        return sum((s.charged for s in self._steps.values()), _ZERO)

    @property
    def released(self) -> Decimal:
        return sum((s.released for s in self._steps.values()), _ZERO)

    @property
    def available(self) -> Decimal:
        return self._cap - self.reserved - self.settled

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step(self, step_id: str) -> StepRecord:
        try:
            return self._steps[step_id]
        except KeyError:
            raise LedgerError(f"step {step_id!r} has no reservation") from None

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self.reserved,
            settled=self.settled,
            available=self.available,
        )

    def reserve(self, step_id: str, amount: Decimal | int | str) -> BalanceSnapshot:
        """Place a hold for ``step_id``; refuses duplicates and over-commitment."""
        hold = to_cents("amount", amount)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        if hold > self.available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {self.available}"
            )
        self._steps[step_id] = StepRecord(step_id=step_id, state=RESERVED, hold=hold)
        return self._record("reserve", step_id, hold, _ZERO)

    def settle(self, step_id: str, actual: Decimal | int | str) -> BalanceSnapshot:
        """Charge ``actual`` against the step's hold and release the remainder."""
        charge = to_cents("actual", actual)
        record = self._require_reserved(step_id, "settle")
        if charge > record.hold:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its hold {record.hold}"
            )
        remainder = record.hold - charge
        self._steps[step_id] = StepRecord(
            step_id=step_id, state=SETTLED, hold=record.hold, charged=charge, released=remainder
        )
        return self._record("settle", step_id, charge, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the step's hold without charging, returning it to the budget."""
        record = self._require_reserved(step_id, "release")
        self._steps[step_id] = StepRecord(
            step_id=step_id, state=RELEASED, hold=record.hold, released=record.hold
        )
        return self._record("release", step_id, _ZERO, record.hold)

    def _require_reserved(self, step_id: str, action: str) -> StepRecord:
        record = self.step(step_id)
        if record.state != RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: it is already {record.state}")
        return record

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal
    ) -> BalanceSnapshot:
        snapshot = self.snapshot()
        self._audit.append(
            AuditEntry(
                seq=len(self._audit) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                snapshot=snapshot,
            )
        )
        return snapshot
