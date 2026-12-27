"""Exact-Decimal cost ledger for a multi-step workflow.

A workflow has a fixed budget cap (``workflow_cap_usd``).  Each step first
places a reservation hold against the cap, then reconciles it by settling the
actual charge.  Any part of the hold not charged is released back to the
available balance; a hold can also be released in full without a charge::

    available = cap - reserved - settled

Every step moves through ``reserved -> settled`` or ``reserved -> released``
exactly once.  Reserving past the available balance, negative amounts,
duplicate step reservations, settling more than the hold, and settling or
releasing a step that has no open hold are all rejected with
:class:`LedgerError` and leave the ledger unchanged.

All arithmetic uses :class:`decimal.Decimal`; floats are rejected.  Amounts
are rounded half-up to whole cents on entry.  Each accepted operation appends
an :class:`AuditEntry` with a sequence number and the resulting
:class:`BalanceSnapshot`, so the log is ordered and deterministic.  Only the
Python standard library is used.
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
_RESERVED = "reserved"
_SETTLED = "settled"
_RELEASED = "released"


class LedgerError(ValueError):
    """Raised when an operation would violate the ledger's rules."""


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
    """Point-in-time balances of a workflow ledger."""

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
    """One accepted ledger operation and the balances it produced.

    ``amount`` is the hold for ``reserve``, the actual charge for ``settle``
    and zero for ``release``; ``released`` is the part of the hold returned
    to the available balance.
    """

    seq: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    snapshot: BalanceSnapshot


class WorkflowCostLedger:
    """Budget ledger tracking reservation holds and settled charges per step."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._holds: dict[str, Decimal] = {}
        self._states: dict[str, str] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._log: list[AuditEntry] = []

    @property
    def released(self) -> Decimal:
        """Total of hold remainders returned to the available balance."""
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self._cap - self._reserved - self._settled,
        )

    def step_state(self, step_id: str) -> str | None:
        """Return ``reserved``, ``settled``, ``released`` or ``None`` if unknown."""
        return self._states.get(step_id)

    def reserve(self, step_id: str, amount_usd: Decimal | int | str) -> AuditEntry:
        """Place a hold of ``amount_usd`` for ``step_id`` against the cap."""
        amount = _to_cents("amount_usd", amount_usd)
        if step_id in self._states:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if amount > available:
            raise LedgerError(
                f"reserving {amount} for step {step_id!r} exceeds available {available}"
            )
        self._holds[step_id] = amount
        self._states[step_id] = _RESERVED
        self._reserved += amount
        return self._record("reserve", step_id, amount, Decimal("0.00"))

    def settle(self, step_id: str, actual_usd: Decimal | int | str) -> AuditEntry:
        """Charge ``actual_usd`` against the step's hold and release the remainder."""
        actual = _to_cents("actual_usd", actual_usd)
        hold = self._open_hold(step_id, "settle")
        if actual > hold:
            raise LedgerError(
                f"actual charge {actual} for step {step_id!r} exceeds its hold {hold}"
            )
        remainder = hold - actual
        self._states[step_id] = _SETTLED
        self._reserved -= hold
        self._settled += actual
        self._released += remainder
        return self._record("settle", step_id, actual, remainder)

    def release(self, step_id: str) -> AuditEntry:
        """Cancel the step's hold without a charge."""
        hold = self._open_hold(step_id, "release")
        self._states[step_id] = _RELEASED
        self._reserved -= hold
        self._released += hold
        return self._record("release", step_id, Decimal("0.00"), hold)

    def _open_hold(self, step_id: str, action: str) -> Decimal:
        state = self._states.get(step_id)
        if state is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: it was never reserved")
        if state != _RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: it is already {state}")
        return self._holds[step_id]

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal
    ) -> AuditEntry:
        entry = AuditEntry(
            seq=len(self._log) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            released=released,
            snapshot=self.snapshot(),
        )
        self._log.append(entry)
        return entry
