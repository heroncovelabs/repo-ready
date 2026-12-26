"""Exact-Decimal cost ledger for multi-step workflows.

A :class:`WorkflowCostLedger` holds a fixed ``workflow_cap_usd`` budget.  Each
step first *reserves* a hold against the cap; when the step finishes it is
*settled* with its actual charge and any unused part of the hold is released
back to the available balance.  A step that never runs can be *released* in
full.  Every step moves strictly ``reserved -> settled`` or
``reserved -> released``; any other transition raises :class:`LedgerError`.

All amounts are :class:`~decimal.Decimal` values quantized to whole cents with
``ROUND_HALF_UP``.  Floats are refused so binary rounding error can never enter
the ledger.  After every operation the invariant
``reserved + settled + available == cap`` holds exactly, and an
:class:`AuditEntry` carrying the resulting :class:`BalanceSnapshot` is appended
to an ordered audit log.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

CENT = Decimal("0.01")

RESERVED = "reserved"
SETTLED = "settled"
RELEASED = "released"


class LedgerError(ValueError):
    """Raised for invalid amounts, over-budget holds or invalid transitions."""


def to_cents(value: Decimal | int | str) -> Decimal:
    """Return ``value`` as a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, (float, bool)) or not isinstance(value, (Decimal, int, str)):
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
    """Ledger balances at a point in time; ``reserved + settled + available == cap``."""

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
    """One ledger operation, numbered from 1 in the order it was applied.

    ``amount`` is the hold for ``reserve``, the actual charge for ``settle`` and
    the returned hold for ``release``; ``released`` is the part of the hold
    given back to the available balance by the operation.
    """

    seq: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot

    def to_dict(self) -> dict[str, object]:
        return {
            "seq": self.seq,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "released": str(self.released),
            "balance": self.balance.to_dict(),
        }


@dataclass
class _Step:
    hold: Decimal
    state: str = RESERVED


class WorkflowCostLedger:
    """Budget ledger tracking per-step holds, settled charges and releases."""

    def __init__(self, workflow_cap_usd: Decimal | int | str) -> None:
        self._cap = to_cents(workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    @property
    def released_usd(self) -> Decimal:
        """Total of hold remainders returned to the available balance."""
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

    def reserve(self, step_id: str, amount_usd: Decimal | int | str) -> AuditEntry:
        """Place a hold for ``step_id``; refuse duplicates and over-commitment."""
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        hold = to_cents(amount_usd)
        if hold == 0:
            raise LedgerError("reservation must be greater than zero")
        available = self.snapshot().available
        if hold > available:
            raise LedgerError(
                f"reservation {hold} for step {step_id!r} exceeds available {available}"
            )
        self._steps[step_id] = _Step(hold=hold)
        self._reserved += hold
        return self._record("reserve", step_id, hold, Decimal("0.00"))

    def settle(self, step_id: str, actual_usd: Decimal | int | str) -> AuditEntry:
        """Charge ``actual_usd`` against the hold and release the remainder."""
        step = self._open_step(step_id, "settle")
        charge = to_cents(actual_usd)
        if charge > step.hold:
            raise LedgerError(
                f"charge {charge} for step {step_id!r} exceeds its hold {step.hold}"
            )
        remainder = step.hold - charge
        step.state = SETTLED
        self._reserved -= step.hold
        self._settled += charge
        self._released += remainder
        return self._record("settle", step_id, charge, remainder)

    def release(self, step_id: str) -> AuditEntry:
        """Cancel an unsettled reservation, returning the whole hold."""
        step = self._open_step(step_id, "release")
        step.state = RELEASED
        self._reserved -= step.hold
        self._released += step.hold
        return self._record("release", step_id, step.hold, step.hold)

    def _open_step(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} unreserved step {step_id!r}")
        if step.state != RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {step.state}")
        return step

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal
    ) -> AuditEntry:
        entry = AuditEntry(
            seq=len(self._audit) + 1,
            action=action,
            step_id=step_id,
            amount=amount,
            released=released,
            balance=self.snapshot(),
        )
        self._audit.append(entry)
        return entry
