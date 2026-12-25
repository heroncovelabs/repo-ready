"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` tracks a workflow budget cap and, per step, a
reservation hold that is later either settled at its actual charge or
released in full.  Settling for less than the hold releases the remainder
back to the available budget (a partial refund)::

    committed = reserved + settled
    available = cap - committed

A step moves ``reserved -> settled`` or ``reserved -> released``; every other
transition is refused with :class:`LedgerError`.  Reservations that would push
``committed`` past ``workflow_cap_usd`` are refused, as are negative amounts,
duplicate step reservations and settling a step that holds no reservation.

All arithmetic uses :class:`decimal.Decimal`; floats are rejected and every
amount is rounded half-up to whole cents on entry, so balances are exact and
deterministic.  Each accepted operation appends an :class:`AuditEntry` with a
sequence number and the resulting :class:`BalanceSnapshot`.  Only the Python
standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "StepHold",
    "WorkflowCostLedger",
    "to_cents",
]

_CENTS = Decimal("0.01")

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
class StepHold:
    step_id: str
    hold: Decimal
    state: str = RESERVED
    settled: Decimal = Decimal("0.00")
    released: Decimal = Decimal("0.00")


@dataclass(frozen=True)
class AuditEntry:
    seq: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot


class WorkflowCostLedger:
    """Budget ledger enforcing ``reserved + settled <= workflow_cap_usd``."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, StepHold] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._log: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def step(self, step_id: str) -> StepHold:
        try:
            return self._steps[step_id]
        except KeyError:
            raise LedgerError(f"step {step_id!r} has no reservation") from None

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self._cap - self._reserved - self._settled,
        )

    def reserve(self, step_id: str, amount: object) -> StepHold:
        """Place a hold of ``amount`` for ``step_id`` against the cap."""
        if not isinstance(step_id, str) or not step_id:
            raise LedgerError("step_id must be a non-empty string")
        hold = to_cents("amount", amount)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reserving {hold} for step {step_id!r} exceeds available budget {available}"
            )
        entry = StepHold(step_id=step_id, hold=hold)
        self._steps[step_id] = entry
        self._reserved += hold
        self._record("reserve", step_id, hold, Decimal("0.00"))
        return entry

    def settle(self, step_id: str, actual: object) -> StepHold:
        """Charge ``actual`` against the step's hold and release the remainder."""
        charge = to_cents("actual", actual)
        current = self._require_reserved(step_id, "settle")
        if charge > current.hold:
            raise LedgerError(
                f"actual charge {charge} for step {step_id!r} exceeds its hold {current.hold}"
            )
        remainder = current.hold - charge
        entry = StepHold(step_id, current.hold, SETTLED, settled=charge, released=remainder)
        self._steps[step_id] = entry
        self._reserved -= current.hold
        self._settled += charge
        self._released += remainder
        self._record("settle", step_id, charge, remainder)
        return entry

    def release(self, step_id: str) -> StepHold:
        """Cancel the step's reservation and release its whole hold."""
        current = self._require_reserved(step_id, "release")
        entry = StepHold(step_id, current.hold, RELEASED, released=current.hold)
        self._steps[step_id] = entry
        self._reserved -= current.hold
        self._released += current.hold
        self._record("release", step_id, Decimal("0.00"), current.hold)
        return entry

    def _require_reserved(self, step_id: str, action: str) -> StepHold:
        current = self.step(step_id)
        if current.state != RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: it is already {current.state}")
        return current

    def _record(self, action: str, step_id: str, amount: Decimal, released: Decimal) -> None:
        self._log.append(
            AuditEntry(
                seq=len(self._log) + 1,
                action=action,
                step_id=step_id,
                amount=amount,
                released=released,
                balance=self.snapshot(),
            )
        )
