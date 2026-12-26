"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A workflow has a fixed budget cap (``workflow_cap_usd``).  Before a step runs
it places a reservation hold against the cap; once it finishes the hold is
settled with the actual charge and any unused remainder is released back to
the available balance.  A hold can also be released in full when the step is
cancelled.

Each step moves through ``reserved -> settled`` or ``reserved -> released``
exactly once::

    available = cap - reserved - settled

Every amount is converted to :class:`decimal.Decimal` and rounded half-up to
whole cents; floats are rejected so arithmetic stays exact.  Every successful
operation appends an :class:`AuditEntry` carrying the balance snapshot taken
right after it, so the log is ordered and deterministic.  Only the Python
standard library is used.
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
    """Raised when an operation would violate the ledger's invariants."""


def _to_cents(name: str, value: object) -> Decimal:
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
class AuditEntry:
    seq: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot


@dataclass
class _Step:
    held: Decimal
    state: str = "reserved"


class WorkflowCostLedger:
    """Budget ledger tracking reservation holds and settled charges per step."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._reserved = _ZERO
        self._settled = _ZERO
        self._released = _ZERO
        self._log: list[AuditEntry] = []

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._log)

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            released=self._released,
            available=self._cap - self._reserved - self._settled,
        )

    def step_state(self, step_id: str) -> str | None:
        step = self._steps.get(step_id)
        return step.state if step else None

    def reserve(self, step_id: str, amount: object) -> BalanceSnapshot:
        """Place a hold of ``amount`` for ``step_id`` against the cap."""
        if not step_id:
            raise LedgerError("step_id must be a non-empty string")
        held = _to_cents("amount", amount)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if held > available:
            raise LedgerError(
                f"reserving {held} for step {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = _Step(held=held)
        self._reserved += held
        return self._record("reserve", step_id, held)

    def settle(self, step_id: str, actual: object) -> BalanceSnapshot:
        """Charge ``actual`` against the step's hold and release the remainder."""
        step = self._open_step(step_id, "settle")
        charged = _to_cents("actual", actual)
        if charged > step.held:
            raise LedgerError(
                f"actual charge {charged} for step {step_id!r} exceeds its hold {step.held}"
            )
        remainder = step.held - charged
        step.state = "settled"
        self._reserved -= step.held
        self._settled += charged
        self._released += remainder
        return self._record("settle", step_id, charged, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the step's hold and return it to the available balance."""
        step = self._open_step(step_id, "release")
        step.state = "released"
        self._reserved -= step.held
        self._released += step.held
        return self._record("release", step_id, _ZERO, step.held)

    def _open_step(self, step_id: str, action: str) -> _Step:
        step = self._steps.get(step_id)
        if step is None:
            raise LedgerError(f"cannot {action} step {step_id!r}: no reservation")
        if step.state != "reserved":
            raise LedgerError(f"cannot {action} step {step_id!r}: already {step.state}")
        return step

    def _record(
        self, action: str, step_id: str, amount: Decimal, released: Decimal = _ZERO
    ) -> BalanceSnapshot:
        balance = self.snapshot()
        self._log.append(
            AuditEntry(len(self._log) + 1, action, step_id, amount, released, balance)
        )
        return balance
