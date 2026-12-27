"""Exact-Decimal cost ledger for multi-step workflows with reservation holds.

A :class:`WorkflowCostLedger` enforces a workflow budget cap
(``workflow_cap_usd``).  Each step first *reserves* a hold against the cap,
then is *settled* with its actual charge; the unused part of the hold is
released back to the available budget.  A hold may also be *released* in full
when a step is cancelled.  Step lifecycle::

    reserved -> settled
    reserved -> released

Invariant::

    available = cap - reserved - settled >= 0

All money is :class:`decimal.Decimal`, rounded half-up to cents; floats are
rejected so results are exact and deterministic.  Every successful operation
appends an :class:`AuditEntry` carrying a :class:`BalanceSnapshot` taken right
after the operation.  Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "LedgerError",
    "StepStatus",
    "WorkflowCostLedger",
]

_CENTS = Decimal("0.01")


class LedgerError(ValueError):
    """Raised when an operation would violate the ledger rules."""


class StepStatus:
    RESERVED = "reserved"
    SETTLED = "settled"
    RELEASED = "released"


@dataclass(frozen=True)
class BalanceSnapshot:
    cap_usd: Decimal
    reserved_usd: Decimal
    settled_usd: Decimal
    available_usd: Decimal

    def as_dict(self) -> dict[str, str]:
        return {
            "cap_usd": str(self.cap_usd),
            "reserved_usd": str(self.reserved_usd),
            "settled_usd": str(self.settled_usd),
            "available_usd": str(self.available_usd),
        }


@dataclass(frozen=True)
class AuditEntry:
    sequence: int
    action: str
    step_id: str
    amount_usd: Decimal
    released_usd: Decimal
    balance: BalanceSnapshot


@dataclass
class _Step:
    reserved_usd: Decimal
    status: str
    settled_usd: Decimal = Decimal("0.00")
    released_usd: Decimal = Decimal("0.00")


def _to_cents(name: str, value: object) -> Decimal:
    """Convert *value* to a non-negative Decimal rounded half-up to cents."""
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
    """Budget ledger tracking holds, settled charges and released remainders."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = _to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._audit: list[AuditEntry] = []

    @property
    def cap_usd(self) -> Decimal:
        return self._cap

    @property
    def reserved_usd(self) -> Decimal:
        return sum(
            (s.reserved_usd for s in self._steps.values() if s.status == StepStatus.RESERVED),
            Decimal("0.00"),
        )

    @property
    def settled_usd(self) -> Decimal:
        return sum((s.settled_usd for s in self._steps.values()), Decimal("0.00"))

    @property
    def released_usd(self) -> Decimal:
        return sum((s.released_usd for s in self._steps.values()), Decimal("0.00"))

    @property
    def available_usd(self) -> Decimal:
        return self._cap - self.reserved_usd - self.settled_usd

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step_status(self, step_id: str) -> str:
        return self._require_step(step_id).status

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap_usd=self._cap,
            reserved_usd=self.reserved_usd,
            settled_usd=self.settled_usd,
            available_usd=self.available_usd,
        )

    def reserve(self, step_id: str, amount_usd: object) -> BalanceSnapshot:
        """Place a hold of *amount_usd* for *step_id* against the cap."""
        if not isinstance(step_id, str) or not step_id:
            raise LedgerError("step_id must be a non-empty string")
        amount = _to_cents("amount_usd", amount_usd)
        if step_id in self._steps:
            raise LedgerError(f"step {step_id!r} already has a reservation")
        if amount > self.available_usd:
            raise LedgerError(
                f"reserving {amount} for step {step_id!r} exceeds available "
                f"budget {self.available_usd} (cap {self._cap})"
            )
        self._steps[step_id] = _Step(reserved_usd=amount, status=StepStatus.RESERVED)
        return self._record("reserve", step_id, amount, Decimal("0.00"))

    def settle(self, step_id: str, actual_usd: object) -> BalanceSnapshot:
        """Charge *actual_usd* against the step's hold and release the remainder."""
        actual = _to_cents("actual_usd", actual_usd)
        step = self._require_open_step(step_id, "settle")
        if actual > step.reserved_usd:
            raise LedgerError(
                f"actual charge {actual} for step {step_id!r} exceeds its "
                f"reservation {step.reserved_usd}"
            )
        step.status = StepStatus.SETTLED
        step.settled_usd = actual
        step.released_usd = step.reserved_usd - actual
        return self._record("settle", step_id, actual, step.released_usd)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the step and return its whole hold to the available budget."""
        step = self._require_open_step(step_id, "release")
        step.status = StepStatus.RELEASED
        step.released_usd = step.reserved_usd
        return self._record("release", step_id, Decimal("0.00"), step.released_usd)

    def _require_step(self, step_id: str) -> _Step:
        try:
            return self._steps[step_id]
        except KeyError:
            raise LedgerError(f"step {step_id!r} has no reservation") from None

    def _require_open_step(self, step_id: str, action: str) -> _Step:
        step = self._require_step(step_id)
        if step.status != StepStatus.RESERVED:
            raise LedgerError(f"cannot {action} step {step_id!r}: already {step.status}")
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
                amount_usd=amount,
                released_usd=released,
                balance=balance,
            )
        )
        return balance
