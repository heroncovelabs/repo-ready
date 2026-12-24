"""Exact-Decimal cost ledger for multi-step (DAG) workflows.

A :class:`WorkflowCostLedger` enforces a single budget cap
(``workflow_cap_usd``) across every step of a workflow:

* :meth:`~WorkflowCostLedger.reserve` places a hold for a step before it runs.
  Holds plus settled charges may never exceed the cap.
* :meth:`~WorkflowCostLedger.settle` converts a hold into the actual charge;
  any unused part of the hold is released back to the available balance.
* :meth:`~WorkflowCostLedger.release` cancels a hold entirely.

Each step moves through ``reserved -> settled`` or ``reserved -> released``
exactly once; any other transition raises :class:`CostLedgerError`.

All amounts are :class:`decimal.Decimal` values rounded half-up to whole
cents.  Floats are rejected so results are exact and deterministic.  Every
successful operation appends an :class:`AuditEntry` carrying a
:class:`BalanceSnapshot` taken immediately after the operation.  Only the
Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "AuditEntry",
    "BalanceSnapshot",
    "CostLedgerError",
    "StepState",
    "WorkflowCostLedger",
    "to_cents",
]

_CENTS = Decimal("0.01")


class CostLedgerError(ValueError):
    """Raised when a ledger operation is invalid or would exceed the cap."""


class StepState:
    """Lifecycle states of a step hold."""

    RESERVED = "reserved"
    SETTLED = "settled"
    RELEASED = "released"


def to_cents(name: str, value: object) -> Decimal:
    """Convert ``value`` to a non-negative Decimal rounded half-up to cents."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise CostLedgerError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise CostLedgerError(f"{name} must be finite, got {value!r}")
    if number < 0:
        raise CostLedgerError(f"{name} must not be negative, got {value!r}")
    return number.quantize(_CENTS, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class BalanceSnapshot:
    """Point-in-time ledger balances, all in USD cents."""

    cap: Decimal
    reserved: Decimal
    settled: Decimal
    available: Decimal

    def as_dict(self) -> dict[str, str]:
        """Return the balances as strings in a fixed key order."""
        return {
            "cap": str(self.cap),
            "reserved": str(self.reserved),
            "settled": str(self.settled),
            "available": str(self.available),
        }


@dataclass(frozen=True)
class AuditEntry:
    """One successful ledger operation, in the order it was applied."""

    sequence: int
    action: str
    step_id: str
    amount: Decimal
    released: Decimal
    balance: BalanceSnapshot

    def as_dict(self) -> dict[str, object]:
        return {
            "sequence": self.sequence,
            "action": self.action,
            "step_id": self.step_id,
            "amount": str(self.amount),
            "released": str(self.released),
            "balance": self.balance.as_dict(),
        }


@dataclass
class _Step:
    hold: Decimal
    state: str


class WorkflowCostLedger:
    """Budget ledger with per-step reservation holds and settlement."""

    def __init__(self, workflow_cap_usd: object) -> None:
        self._cap = to_cents("workflow_cap_usd", workflow_cap_usd)
        self._steps: dict[str, _Step] = {}
        self._reserved = Decimal("0.00")
        self._settled = Decimal("0.00")
        self._released = Decimal("0.00")
        self._audit: list[AuditEntry] = []

    @property
    def released_usd(self) -> Decimal:
        """Total of hold remainders returned to the budget so far."""
        return self._released

    @property
    def audit_log(self) -> tuple[AuditEntry, ...]:
        return tuple(self._audit)

    def step_state(self, step_id: str) -> str:
        return self._get_step(step_id).state

    def snapshot(self) -> BalanceSnapshot:
        return BalanceSnapshot(
            cap=self._cap,
            reserved=self._reserved,
            settled=self._settled,
            available=self._cap - self._reserved - self._settled,
        )

    def reserve(self, step_id: str, amount_usd: object) -> BalanceSnapshot:
        """Place a hold of ``amount_usd`` for ``step_id``."""
        self._check_step_id(step_id)
        amount = to_cents("amount_usd", amount_usd)
        if step_id in self._steps:
            raise CostLedgerError(f"step {step_id!r} already has a reservation")
        available = self.snapshot().available
        if amount > available:
            raise CostLedgerError(
                f"reserving {amount} for step {step_id!r} exceeds available budget {available}"
            )
        self._steps[step_id] = _Step(hold=amount, state=StepState.RESERVED)
        self._reserved += amount
        return self._record("reserve", step_id, amount, Decimal("0.00"))

    def settle(self, step_id: str, actual_usd: object) -> BalanceSnapshot:
        """Charge ``actual_usd`` against the step's hold and release the remainder."""
        step = self._require_reserved(step_id, "settle")
        actual = to_cents("actual_usd", actual_usd)
        if actual > step.hold:
            raise CostLedgerError(
                f"actual charge {actual} for step {step_id!r} exceeds its hold {step.hold}"
            )
        remainder = step.hold - actual
        step.state = StepState.SETTLED
        self._reserved -= step.hold
        self._settled += actual
        self._released += remainder
        return self._record("settle", step_id, actual, remainder)

    def release(self, step_id: str) -> BalanceSnapshot:
        """Cancel the step's hold and return it to the available budget."""
        step = self._require_reserved(step_id, "release")
        step.state = StepState.RELEASED
        self._reserved -= step.hold
        self._released += step.hold
        return self._record("release", step_id, Decimal("0.00"), step.hold)

    @staticmethod
    def _check_step_id(step_id: str) -> None:
        if not isinstance(step_id, str) or not step_id:
            raise CostLedgerError("step_id must be a non-empty string")

    def _get_step(self, step_id: str) -> _Step:
        self._check_step_id(step_id)
        try:
            return self._steps[step_id]
        except KeyError:
            raise CostLedgerError(f"step {step_id!r} has no reservation") from None

    def _require_reserved(self, step_id: str, action: str) -> _Step:
        step = self._get_step(step_id)
        if step.state != StepState.RESERVED:
            raise CostLedgerError(f"cannot {action} step {step_id!r}: already {step.state}")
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
